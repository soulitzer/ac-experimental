import contextlib

import torch
from torch.autograd.graph import saved_tensors_hooks
from torch._C._autograd import _make_saved_tensor, SavedTensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only
from torch.utils.checkpoint import (
    CheckpointPolicy,
    _infer_device_type,
    _get_device_module,
    get_device_states,
    set_device_states,
)


MUST_POLICIES = (CheckpointPolicy.MUST_SAVE, CheckpointPolicy.MUST_RECOMPUTE)
PREFER_POLICIES = (CheckpointPolicy.PREFER_SAVE, CheckpointPolicy.PREFER_RECOMPUTE)
SAVE_POLICIES = (CheckpointPolicy.MUST_SAVE, CheckpointPolicy.PREFER_SAVE)
RECOMPUTE_POLICIES = (CheckpointPolicy.MUST_RECOMPUTE, CheckpointPolicy.PREFER_RECOMPUTE)
POLICY_KEY = "ac_policy"
STASHED_TENSOR_KEY = "ac_stashed_tensor"


def get_proxy_mode():
    from torch.fx.experimental.proxy_tensor import get_proxy_mode as get_proxy_mode_
    return get_proxy_mode_()


def mutated_args(node):
    func = node.target
    if not isinstance(node.target, torch._ops.OpOverload):
        return ()
    ret = []
    for idx, arg in enumerate(func._schema.arguments):
        if arg.alias_info is not None and arg.alias_info.is_write:
            ret.append(node.args[idx])
    return ret


def tag_with_policy(x, policy):
    if policy not in (*RECOMPUTE_POLICIES, *SAVE_POLICIES):
        raise RuntimeError(f"tag_with_policy: Invalid policy {policy}")
    mode = get_proxy_mode()
    if mode is None:
        return
    if x in mode.tracer.tensor_tracker:
        proxy_tensor = mode.tracer.tensor_tracker[x]
        node = proxy_tensor.proxy.node
        node.meta[POLICY_KEY] = policy
        if policy in SAVE_POLICIES:
            node.meta[STASHED_TENSOR_KEY] = x.detach()
        else:
            if STASHED_TENSOR_KEY in node.meta:
                del node.meta[STASHED_TENSOR_KEY]
    return x


def get_policy(x):
    mode = get_proxy_mode()
    if mode is None:
        return None
    if x in mode.tracer.tensor_tracker:
        proxy_tensor = mode.tracer.tensor_tracker[x]
        node = proxy_tensor.proxy.node
        return node.meta.get(POLICY_KEY, None)
    return None


def prioritize(existing, new):
    if new is None or existing is None:
        return new if existing is None else existing
    if existing in PREFER_POLICIES:
        return new
    elif existing in MUST_POLICIES:
        if new in MUST_POLICIES:
            raise RuntimeError("Cannot override existing must policy")
        return existing
    else:
        raise AssertionError("Invalid existing policy")


class ApplyPolicy(TorchDispatchMode):
    def __init__(self, policy_fn):
        self.policy_fn = policy_fn

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        outer = get_policy(out)
        inner = self.policy_fn(func, out, *args, **kwargs)
        policy = prioritize(existing=outer, new=inner)
        tag_with_policy(out, policy)
        return out


def recompute_all(*args, **kwargs):
    return CheckpointPolicy.PREFER_RECOMPUTE


def apply_ac_policy(fn, *args, policy_fn=None, **kwargs):
    if policy_fn is None:
        policy_fn = recompute_all
    mode = get_proxy_mode()
    if mode is not None:
        with ApplyPolicy(policy_fn):
            return fn(*args, **kwargs)
    else:
        return checkpoint_with_fx(fn, *args, **kwargs, policy_fn=policy_fn)


class RNGStateManager:
    def __init__(self, *args):
        self.device_type = _infer_device_type(*args)
        self.device_module = _get_device_module(self.device_type)
        self.fwd_cpu_state = torch.get_rng_state()
        if getattr(self.device_module, "_initialized", False):
            self.fwd_devices, self.fwd_device_states = get_device_states(*args)
        else:
            self.fwd_devices, self.fwd_device_states = [], []

    @contextlib.contextmanager
    def fork_and_restore(self):
        with torch.random.fork_rng(
            devices=self.fwd_devices,
            enabled=True,
            device_type=self.device_type
        ):
            torch.set_rng_state(self.fwd_cpu_state)
            if len(self.fwd_devices) > 0:
                set_device_states(
                    self.fwd_devices,
                    self.fwd_device_states,
                    device_type=self.device_type
                )
            yield


def checkpoint_with_fx(fn, *args, policy_fn=None, **kwargs):
    if policy_fn is None:
        policy_fn = recompute_all
    mode = get_proxy_mode()
    if mode is not None:
        raise RuntimeError("Nesting checkpoint_with_fx is not supported")
    captured_output = [None]
    to_remat = []
    remat_ids = []

    rng_manager = RNGStateManager(*args)

    def pack_hook(t):
        to_remat.append(t)
        return len(to_remat) - 1

    def unpack_hook(idx):
        if len(remat_ids) == 0:
            with rng_manager.fork_and_restore():
                args_ = [a.unpack() if isinstance(a, SavedTensor) else a for a in saved_inputs]
                remat_ids.extend([*traced_gm(*args_, **kwargs)])
        return remat_ids[idx]

    def forward_to_trace(*args, **kwargs):
        with saved_tensors_hooks(pack_hook, unpack_hook), ApplyPolicy(policy_fn):
            out = fn(*args, **kwargs)
            captured_output[0] = out
            return tuple(to_remat)

    traced_gm = make_fx(forward_to_trace)(*args, **kwargs)
    to_remat.clear()
    traced_gm.graph.eliminate_dead_code()

    # Handle SAC and mutation
    graph = torch.fx.Graph()
    val_map = dict()
    sac_to_save = []

    for node in traced_gm.graph.nodes:
        if (saved_t := node.meta.get(STASHED_TENSOR_KEY)) is not None:
            sac_to_save.append(saved_t)
            del node.meta[STASHED_TENSOR_KEY]
            val_map[node] = graph.placeholder(node.name)

    for node in traced_gm.graph.nodes:
        if node in val_map:
            continue
        if any(x.name.startswith("_tensor_constant") for x in mutated_args(node)):
            val_map[node] = val_map[[x for x in mutated_args(node) if x.name.startswith("_tensor_constant")][0]]
            continue
        val_map[node] = graph.node_copy(node, lambda n: val_map[n])

    traced_gm = torch.fx.GraphModule(traced_gm, graph)
    for node in traced_gm.graph.nodes:
        if any(x.op == "placeholder" for x in mutated_args(node)):
            raise RuntimeError("Trying to mutate a tensor being saved for backward")

    traced_gm.graph.eliminate_dead_code()
    saved_inputs = [
        _make_saved_tensor(t, is_output=False) if isinstance(t, torch.Tensor) else t
        for t in (*sac_to_save, *args)
    ]
    return captured_output[0], traced_gm
