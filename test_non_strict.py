import functools

import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils.checkpoint import CheckpointPolicy

from ac_experimental.non_strict import checkpoint, save, label, get_label, SaveMode


def _mlp_block(x, w1, w2):
    return torch.relu(x @ w1) @ w2


def _expand_block(x, w_up, w_down):
    """MLP with large hidden expansion — makes intermediates dominate memory."""
    return torch.relu(x @ w_up) @ w_down


class TestNonStrictCorrectness(TestCase):
    def test_basic_correctness(self):
        """Forward+backward of checkpointed fn matches non-checkpointed."""
        torch.manual_seed(42)
        x = torch.randn(8, 16, requires_grad=True)
        w1 = torch.randn(16, 32, requires_grad=True)
        w2 = torch.randn(32, 16, requires_grad=True)

        # Non-checkpointed
        x1 = x.clone().detach().requires_grad_(True)
        w1a = w1.clone().detach().requires_grad_(True)
        w2a = w2.clone().detach().requires_grad_(True)
        out_ref = _mlp_block(x1, w1a, w2a)
        out_ref.sum().backward()

        # Checkpointed
        x2 = x.clone().detach().requires_grad_(True)
        w1b = w1.clone().detach().requires_grad_(True)
        w2b = w2.clone().detach().requires_grad_(True)
        out_ckpt = checkpoint(_mlp_block, x2, w1b, w2b)
        out_ckpt.sum().backward()

        self.assertEqual(out_ref, out_ckpt)
        self.assertEqual(x1.grad, x2.grad)
        self.assertEqual(w1a.grad, w1b.grad)
        self.assertEqual(w2a.grad, w2b.grad)

    def test_correctness_with_policy_fn(self):
        """Correctness with a policy_fn that saves matmul outputs."""
        def policy_fn(func, *args, **kwargs):
            if func == torch.ops.aten.mm.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        torch.manual_seed(42)
        x = torch.randn(8, 16, requires_grad=True)
        w1 = torch.randn(16, 32, requires_grad=True)
        w2 = torch.randn(32, 16, requires_grad=True)

        # Reference
        x1 = x.clone().detach().requires_grad_(True)
        w1a = w1.clone().detach().requires_grad_(True)
        w2a = w2.clone().detach().requires_grad_(True)
        out_ref = _mlp_block(x1, w1a, w2a)
        out_ref.sum().backward()

        # Checkpointed with policy
        x2 = x.clone().detach().requires_grad_(True)
        w1b = w1.clone().detach().requires_grad_(True)
        w2b = w2.clone().detach().requires_grad_(True)
        out_ckpt = checkpoint(_mlp_block, x2, w1b, w2b, policy_fn=policy_fn)
        out_ckpt.sum().backward()

        self.assertEqual(out_ref, out_ckpt)
        self.assertEqual(x1.grad, x2.grad)

    def test_correctness_with_save(self):
        """Correctness when using save() to pin specific tensors."""
        def fn_with_save(x, w1, w2):
            h = x @ w1
            save(h)
            return torch.relu(h) @ w2

        torch.manual_seed(42)
        x = torch.randn(8, 16, requires_grad=True)
        w1 = torch.randn(16, 32, requires_grad=True)
        w2 = torch.randn(32, 16, requires_grad=True)

        # Reference (no checkpoint)
        x1 = x.clone().detach().requires_grad_(True)
        w1a = w1.clone().detach().requires_grad_(True)
        w2a = w2.clone().detach().requires_grad_(True)
        out_ref = _mlp_block(x1, w1a, w2a)
        out_ref.sum().backward()

        # Checkpointed with save
        x2 = x.clone().detach().requires_grad_(True)
        w1b = w1.clone().detach().requires_grad_(True)
        w2b = w2.clone().detach().requires_grad_(True)
        out_ckpt = checkpoint(fn_with_save, x2, w1b, w2b)
        out_ckpt.sum().backward()

        self.assertEqual(out_ref, out_ckpt)
        self.assertEqual(x1.grad, x2.grad)

    def test_no_grad_passthrough(self):
        """checkpoint is a no-op when grad is disabled."""
        x = torch.randn(4, 4)
        w = torch.randn(4, 4)
        with torch.no_grad():
            out = checkpoint(torch.mm, x, w)
        self.assertEqual(out, x @ w)

    def test_multiple_outputs(self):
        """Function returning a tuple."""
        def fn(x):
            return x * 2, x * 3

        x1 = torch.randn(4, requires_grad=True)
        x2 = x1.clone().detach().requires_grad_(True)

        a_ref, b_ref = fn(x1)
        (a_ref + b_ref).sum().backward()

        a_ckpt, b_ckpt = checkpoint(fn, x2)
        (a_ckpt + b_ckpt).sum().backward()

        self.assertEqual(a_ref, a_ckpt)
        self.assertEqual(b_ref, b_ckpt)
        self.assertEqual(x1.grad, x2.grad)


class TestNonStrictMemory(TestCase):
    @torch.no_grad()
    def _reset_peak(self):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    def test_peak_memory_reduction(self):
        """Multi-layer model with checkpoint should use less peak memory."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        device = "cuda"
        n_layers = 16
        dim = 128
        expand = 4096
        batch = 512

        torch.manual_seed(0)
        weights = [
            (torch.randn(dim, expand, device=device, requires_grad=True),
             torch.randn(expand, dim, device=device, requires_grad=True))
            for _ in range(n_layers)
        ]
        x_base = torch.randn(batch, dim, device=device)

        # Without checkpoint
        self._reset_peak()
        x = x_base.clone().requires_grad_(True)
        h = x
        for w_up, w_down in weights:
            h = _expand_block(h, w_up, w_down)
        h.sum().backward()
        peak_no_ckpt = torch.cuda.max_memory_allocated()

        # With checkpoint
        self._reset_peak()
        x = x_base.clone().requires_grad_(True)
        h = x
        for w_up, w_down in weights:
            h = checkpoint(_expand_block, h, w_up, w_down)
        h.sum().backward()
        peak_with_ckpt = torch.cuda.max_memory_allocated()

        self.assertLess(
            peak_with_ckpt, peak_no_ckpt * 0.85,
            f"Expected checkpoint to reduce peak memory. "
            f"Without: {peak_no_ckpt / 1e6:.1f}MB, With: {peak_with_ckpt / 1e6:.1f}MB"
        )


class TestNonStrictTracing(TestCase):
    def test_tracing_annotates_nodes(self):
        """make_fx should produce nodes with recompute metadata."""
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x):
            return checkpoint(lambda x: torch.sin(torch.cos(x)), x)

        x = torch.randn(4, 4)
        gm = make_fx(fn)(x)

        annotated_count = 0
        for node in gm.graph.nodes:
            if node.op == "call_function" and "recompute" in node.meta:
                self.assertEqual(node.meta["recompute"], CheckpointPolicy.PREFER_RECOMPUTE)
                self.assertEqual(node.meta["ac_graph_id"], 0)
                annotated_count += 1

        self.assertGreater(annotated_count, 0, "No nodes were annotated with recompute metadata")

    def test_tracing_save_annotates_must_save(self):
        """save() during tracing should set MUST_SAVE on the node."""
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x):
            def inner(x):
                y = torch.cos(x)
                save(y)
                return torch.sin(y)
            return checkpoint(inner, x)

        x = torch.randn(4, 4)
        gm = make_fx(fn)(x)

        found_must_save = False
        found_prefer_recompute = False
        for node in gm.graph.nodes:
            if node.op == "call_function" and "recompute" in node.meta:
                if node.meta["recompute"] == CheckpointPolicy.MUST_SAVE:
                    found_must_save = True
                elif node.meta["recompute"] == CheckpointPolicy.PREFER_RECOMPUTE:
                    found_prefer_recompute = True

        self.assertTrue(found_must_save, "Expected at least one MUST_SAVE node from save()")
        self.assertTrue(found_prefer_recompute, "Expected at least one PREFER_RECOMPUTE node")

    def test_tracing_with_policy_fn(self):
        """policy_fn should control per-op annotation during tracing."""
        from torch.fx.experimental.proxy_tensor import make_fx

        def policy_fn(func, *args, **kwargs):
            if func == torch.ops.aten.cos.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def fn(x):
            return checkpoint(lambda x: torch.sin(torch.cos(x)), x, policy_fn=policy_fn)

        x = torch.randn(4, 4)
        gm = make_fx(fn)(x)

        for node in gm.graph.nodes:
            if node.op == "call_function" and "recompute" in node.meta:
                if hasattr(node.target, "name") and "cos" in str(node.target):
                    self.assertEqual(node.meta["recompute"], CheckpointPolicy.MUST_SAVE)


def _make_counter_op(name):
    counts = [0]

    @torch.library.custom_op(f"test_ckpt::{name}", mutates_args=())
    def op(x: torch.Tensor) -> torch.Tensor:
        counts[0] += 1
        return x.sin()

    @op.register_fake
    def _(x):
        return torch.empty_like(x)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * x.cos()

    op.register_autograd(backward, setup_context=setup_context)

    return op, counts


class TestNonStrictOpCounts(TestCase):
    def test_all_ops_recomputed(self):
        op_a, counts_a = _make_counter_op("recomp_a")
        op_b, counts_b = _make_counter_op("recomp_b")

        def fn(x):
            return op_b(op_a(x))

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        self.assertEqual(counts_a[0], 2)
        self.assertEqual(counts_b[0], 2)

    def test_saved_op_not_recomputed(self):
        op_a, counts_a = _make_counter_op("saved_a")
        op_b, counts_b = _make_counter_op("saved_b")

        def fn(x):
            y = op_a(x)
            save(y)
            return op_b(y)

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 2)

    def test_policy_must_save_not_recomputed(self):
        op_a, counts_a = _make_counter_op("policy_a")
        op_b, counts_b = _make_counter_op("policy_b")

        def policy_fn(func, *args, **kwargs):
            if func == torch.ops.test_ckpt.policy_a.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def fn(x):
            return op_b(op_a(x))

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x, policy_fn=policy_fn)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 2)

    def test_nested_save_mode(self):
        op_a, counts_a = _make_counter_op("nested_a")
        op_b, counts_b = _make_counter_op("nested_b")

        def fn(x):
            y = op_a(x)
            with SaveMode(lambda func, *a, **kw: CheckpointPolicy.MUST_SAVE):
                y = op_b(y)
            return y

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        self.assertEqual(counts_a[0], 2)
        self.assertEqual(counts_b[0], 1)

    def test_nested_save_mode_with_outer_policy(self):
        op_a, counts_a = _make_counter_op("outer_a")
        op_b, counts_b = _make_counter_op("outer_b")

        def outer_policy(func, *args, **kwargs):
            if func == torch.ops.test_ckpt.outer_a.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def fn(x):
            y = op_a(x)
            with SaveMode(lambda func, *a, **kw: CheckpointPolicy.MUST_SAVE):
                y = op_b(y)
            return y

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x, policy_fn=outer_policy)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

    def test_label_based_policy(self):
        op_a, counts_a = _make_counter_op("label_a")
        op_b, counts_b = _make_counter_op("label_b")

        def policy_fn(func, *args, **kwargs):
            for arg in args:
                if isinstance(arg, torch.Tensor) and get_label(arg) == "expensive":
                    return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def fn(x):
            y = op_a(x)
            label(y, "expensive")
            return op_b(y)

        x = torch.randn(4, requires_grad=True)
        out = checkpoint(fn, x, policy_fn=policy_fn)
        self.assertEqual(counts_a[0], 1)
        self.assertEqual(counts_b[0], 1)

        out.sum().backward()
        # op_b takes the "expensive" labeled tensor as input, so its output is saved
        self.assertEqual(counts_a[0], 2)
        self.assertEqual(counts_b[0], 1)


class TestNonStrictMemoryParity(TestCase):
    @torch.no_grad()
    def _reset_peak(self):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    def _warmup(self):
        x = torch.randn(4, 4, device="cuda", requires_grad=True)
        (x @ x).sum().backward()

    def _measure_peak(self, run_fn):
        # Warmup run to stabilize CUDA allocator
        run_fn()
        self._reset_peak()
        run_fn()
        return torch.cuda.max_memory_allocated()

    def test_full_ac_memory_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        from torch.utils.checkpoint import checkpoint as ref_checkpoint

        device = "cuda"
        n_layers = 16
        dim = 128
        expand = 4096
        batch = 512

        torch.manual_seed(0)
        weights = [
            (torch.randn(dim, expand, device=device, requires_grad=True),
             torch.randn(expand, dim, device=device, requires_grad=True))
            for _ in range(n_layers)
        ]
        x_base = torch.randn(batch, dim, device=device)

        self._warmup()

        def run_ref():
            x = x_base.clone().requires_grad_(True)
            h = x
            for w_up, w_down in weights:
                h = ref_checkpoint(
                    _expand_block, h, w_up, w_down, use_reentrant=False
                )
            h.sum().backward()

        def run_new():
            x = x_base.clone().requires_grad_(True)
            h = x
            for w_up, w_down in weights:
                h = checkpoint(_expand_block, h, w_up, w_down)
            h.sum().backward()

        peak_ref = self._measure_peak(run_ref)
        peak_new = self._measure_peak(run_new)

        ratio = peak_new / peak_ref
        self.assertGreater(ratio, 0.95, f"New uses too little memory vs ref: {ratio:.2f}")
        self.assertLess(ratio, 1.05, f"New uses too much memory vs ref: {ratio:.2f}")

    def test_sac_memory_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        from torch.utils.checkpoint import (
            checkpoint as ref_checkpoint,
            create_selective_checkpoint_contexts,
        )

        device = "cuda"
        n_layers = 16
        dim = 128
        expand = 4096
        batch = 512

        def policy_fn_new(func, *args, **kwargs):
            if func == torch.ops.aten.mm.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def policy_fn_ref(ctx, func, *args, **kwargs):
            if func == torch.ops.aten.mm.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        context_fn = functools.partial(
            create_selective_checkpoint_contexts, policy_fn_ref
        )

        torch.manual_seed(0)
        weights = [
            (torch.randn(dim, expand, device=device, requires_grad=True),
             torch.randn(expand, dim, device=device, requires_grad=True))
            for _ in range(n_layers)
        ]
        x_base = torch.randn(batch, dim, device=device)

        self._warmup()

        def run_ref():
            x = x_base.clone().requires_grad_(True)
            h = x
            for w_up, w_down in weights:
                h = ref_checkpoint(
                    _expand_block, h, w_up, w_down,
                    use_reentrant=False, context_fn=context_fn,
                )
            h.sum().backward()

        def run_new():
            x = x_base.clone().requires_grad_(True)
            h = x
            for w_up, w_down in weights:
                h = checkpoint(
                    _expand_block, h, w_up, w_down, policy_fn=policy_fn_new,
                )
            h.sum().backward()

        peak_ref = self._measure_peak(run_ref)
        peak_new = self._measure_peak(run_new)

        ratio = peak_new / peak_ref
        self.assertGreater(ratio, 0.8, f"SAC: new uses too little memory vs ref: {ratio:.2f}")
        self.assertLess(ratio, 1.2, f"SAC: new uses too much memory vs ref: {ratio:.2f}")


if __name__ == "__main__":
    run_tests()
