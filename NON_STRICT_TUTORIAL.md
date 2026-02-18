# AC for Non-Strict Tracing

A checkpoint implementation that works with both eager execution and non-strict tracing (e.g., `make_fx`). In eager mode it delegates to `torch.utils.checkpoint.checkpoint(use_reentrant=False)` via a `context_fn`; in tracing mode it annotates FX nodes for the partitioner.

## Basic usage

```python
from ac_experimental.non_strict import checkpoint

def fn(x, w1, w2):
    return torch.relu(x @ w1) @ w2

# All intermediates are freed after forward; recomputed during backward.
out = checkpoint(fn, x, w1, w2)
out.sum().backward()
```

## Selectively saving tensors with `save()`

Call `save(tensor)` inside the checkpointed function to pin a specific
intermediate — it will be kept in memory and not recomputed.

```python
from ac_experimental.non_strict import checkpoint, save

def fn(x, w1, w2):
    h = x @ w1      # expensive matmul
    save(h)          # keep h; don't recompute it
    return torch.relu(h) @ w2

out = checkpoint(fn, x, w1, w2)
out.sum().backward()  # h is reused, only relu + second matmul recompute
```

## Policy functions

A `policy_fn` receives the op and its arguments and returns a
`CheckpointPolicy` for every op in the region.

```python
from torch.utils.checkpoint import CheckpointPolicy
from ac_experimental.non_strict import checkpoint

def policy_fn(func, *args, **kwargs):
    if func == torch.ops.aten.mm.default:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE

out = checkpoint(fn, x, w1, w2, policy_fn=policy_fn)
```

## Naming tensors with `label()` / `get_label()`

`label` associates a string name with a tensor during the forward pass.
`get_label` retrieves it. This lets `policy_fn` make decisions based on
semantic names rather than op types.

```python
from ac_experimental.non_strict import checkpoint, label, get_label

def policy_fn(func, *args, **kwargs):
    for arg in args:
        if isinstance(arg, torch.Tensor) and get_label(arg) == "keep":
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE

def fn(x, w1, w2):
    h = x @ w1
    label(h, "keep")          # name it
    return torch.relu(h) @ w2  # policy sees "keep" on relu's input → saves relu's output

out = checkpoint(fn, x, w1, w2, policy_fn=policy_fn)
```

## Nested `SaveMode` for per-region policies

`SaveMode` is a context manager that applies a policy to all ops within
its scope. It composes with the outer `policy_fn`.

```python
from ac_experimental.non_strict import checkpoint, SaveMode

def fn(x):
    y = expensive_op(x)                    # governed by outer policy
    with SaveMode(lambda func, *a, **kw: CheckpointPolicy.MUST_SAVE):
        y = another_op(y)                  # always saved
    return final_op(y)

out = checkpoint(fn, x, policy_fn=outer_policy)
```

## Tracing path

Under `make_fx` or AOTAutograd, `checkpoint` annotates FX graph nodes
with `recompute` metadata (`PREFER_RECOMPUTE` / `MUST_SAVE`) and
`ac_graph_id` so the downstream partitioner can make min-cut decisions.

```python
from torch.fx.experimental.proxy_tensor import make_fx
from ac_experimental.non_strict import checkpoint, save

def fn(x):
    def inner(x):
        y = torch.cos(x)
        save(y)               # becomes MUST_SAVE in the graph
        return torch.sin(y)   # becomes PREFER_RECOMPUTE
    return checkpoint(inner, x)

gm = make_fx(fn)(torch.randn(4, 4))

for node in gm.graph.nodes:
    if "recompute" in node.meta:
        print(node.target, node.meta["recompute"])
# aten.cos.default  CheckpointPolicy.MUST_SAVE
# aten.sin.default  CheckpointPolicy.PREFER_RECOMPUTE
```
