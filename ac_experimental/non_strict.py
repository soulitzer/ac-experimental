import contextlib
from collections import defaultdict
from typing import Any, Dict, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only
from torch.utils.checkpoint import CheckpointPolicy
from torch.utils.weak import WeakTensorKeyDictionary


_current_tracking: Optional["_TrackingMode"] = None


def _is_tracing():
    return (
        torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY) is not None
    )


def _set_policy_for_partitioner(t, policy):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode
    from torch._subclasses.functional_tensor import mb_unwrap_functional_tensor

    mode = get_proxy_mode()
    if mode is None:
        return
    unwrapped = mb_unwrap_functional_tensor(t)
    proxy_tensor = mode.tracer.tensor_tracker.get(unwrapped)
    if proxy_tensor is None:
        return
    node = proxy_tensor.proxy.node
    node.meta["recompute"] = policy
    node.meta["ac_graph_id"] = 0


_IGNORED_OPS = {
    torch.ops.aten.detach.default,
    torch.ops.prim.device.default,
}


class SaveMode(TorchDispatchMode):
    def __init__(self, policy_fn):
        self.policy_fn = policy_fn

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _IGNORED_OPS:
            return func(*args, **kwargs)
        policy = self.policy_fn(func, *args, **kwargs)
        out = func(*args, **kwargs)
        if policy in (CheckpointPolicy.MUST_SAVE, CheckpointPolicy.PREFER_SAVE):
            tree_map_only(torch.Tensor, save, out)
        return out


def save(tensor):
    if _is_tracing():
        _set_policy_for_partitioner(tensor, CheckpointPolicy.MUST_SAVE)
    elif _current_tracking is not None:
        info = _current_tracking.tensor_tracker.get(tensor)
        if info is not None:
            func, idx = info
            _current_tracking.saved_cache[func][idx] = tensor.detach()


def label(tensor, name):
    if _current_tracking is not None:
        _current_tracking.tensor_names[tensor] = name


def get_label(tensor):
    if _current_tracking is not None:
        return _current_tracking.tensor_names.get(tensor)
    return None


def checkpoint(fn, *args, policy_fn=None):
    if _is_tracing():
        return _checkpoint_tracing(fn, *args, policy_fn=policy_fn)
    else:
        return _checkpoint_eager(fn, *args, policy_fn=policy_fn)


def _checkpoint_tracing(fn, *args, policy_fn=None):
    saving_ctx = SaveMode(policy_fn) if policy_fn is not None else contextlib.nullcontext()

    class _AnnotationMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func in _IGNORED_OPS:
                return func(*args, **kwargs)
            out = func(*args, **kwargs)
            tree_map_only(torch.Tensor, lambda t: _set_policy_for_partitioner(t, CheckpointPolicy.PREFER_RECOMPUTE), out)
            return out

    with _AnnotationMode(), saving_ctx:
        tree_map_only(torch.Tensor, save, args)
        return fn(*args)


def _checkpoint_eager(fn, *args, policy_fn=None):
    global _current_tracking

    class _TrackingMode(TorchDispatchMode):
        def __init__(self):
            self.tensor_tracker: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
            self.func_counter: Dict[Any, int] = defaultdict(int)
            self.saved_cache: Dict[Any, Dict[int, Any]] = defaultdict(dict)
            self.tensor_names: WeakTensorKeyDictionary = WeakTensorKeyDictionary()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func in _IGNORED_OPS:
                return func(*args, **kwargs)
            out = func(*args, **kwargs)
            idx = self.func_counter[func]
            self.func_counter[func] += 1
            tree_map_only(torch.Tensor, lambda t: self.tensor_tracker.__setitem__(t, (func, idx)), out)
            return out

    class _CachedMode(TorchDispatchMode):
        def __init__(self, saved_cache):
            self.saved_cache = saved_cache
            self.func_counter: Dict[Any, int] = defaultdict(int)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func in _IGNORED_OPS:
                return func(*args, **kwargs)
            idx = self.func_counter[func]
            self.func_counter[func] += 1
            cached = self.saved_cache.get(func, {}).get(idx)
            if cached is not None:
                return cached
            return func(*args, **kwargs)

    tracking = _TrackingMode()
    saving_ctx = SaveMode(policy_fn) if policy_fn is not None else contextlib.nullcontext()

    @contextlib.contextmanager
    def forward_ctx():
        global _current_tracking
        _current_tracking = tracking
        try:
            with tracking, saving_ctx:
                yield
        finally:
            _current_tracking = None

    def context_fn():
        return forward_ctx(), _CachedMode(tracking.saved_cache)

    return torch.utils.checkpoint.checkpoint(
        fn, *args,
        use_reentrant=False,
        context_fn=context_fn,
    )
