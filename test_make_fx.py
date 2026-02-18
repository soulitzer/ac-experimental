import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils.checkpoint import CheckpointPolicy

from ac_experimental.make_fx import (
    apply_ac_policy,
    checkpoint_with_fx,
    tag_with_policy,
)


class CheckpointWithFxTest(TestCase):
    def test_python_side_effects_executed_once(self):
        count = 0

        def fn(x):
            nonlocal count
            count += 1
            return x.exp().exp().sin()

        a = torch.tensor(1., requires_grad=True)

        out, gm = checkpoint_with_fx(fn, a)
        assert out is not None
        out.backward()

        grad = a.grad
        count_copy = count
        a.grad = None
        count = 0

        b = fn(a)
        b.backward()

        grad_ref = a.grad
        count_ref = count

        self.assertEqual(grad, grad_ref)
        self.assertEqual(count_copy, count_ref)

    def test_captured_values_mutated(self):
        captured_t = torch.tensor(2.)

        def fn(x):
            captured_t.add_(2.)
            return (x + captured_t.clone().sin_()).exp().exp().sin()

        a = torch.tensor(1., requires_grad=True)

        out, gm = checkpoint_with_fx(fn, a)
        assert out is not None
        out.backward()

        self.assertIs(gm._tensor_constant0, captured_t)
        self.assertEqual(captured_t, 4.)

        grad = a.grad
        a.grad = None
        captured_t = torch.tensor(2.)

        b = fn(a)
        b.backward()
        grad_ref = a.grad

        self.assertEqual(grad, grad_ref)
        self.assertEqual(captured_t, 4.)

    def test_error_on_explicit_input_mutated(self):
        def fn(x):
            return x.mul_(2).exp().sin()

        a = torch.tensor(1., requires_grad=True).clone()  # non-leaf
        with self.assertRaisesRegex(RuntimeError, "Trying to mutate a tensor being saved for backward"):
            checkpoint_with_fx(fn, a)

    def test_selective_activation_checkpoint(self):
        to_save = set([
            torch.ops.aten.sin.default,
        ])

        def policy(func, out, *args, **kwargs):
            if func in to_save:
                return CheckpointPolicy.MUST_SAVE
            else:
                return CheckpointPolicy.PREFER_RECOMPUTE

        def fn(x):
            return x.mul(2).sin().exp().sin()

        a = torch.tensor(1., requires_grad=True)

        out, gm = checkpoint_with_fx(fn, a, policy_fn=policy)
        assert out is not None
        out.backward()

        grad = a.grad
        a.grad = None

        b = fn(a)
        b.backward()
        grad_ref = a.grad

        self.assertEqual(grad, grad_ref)

    def test_mark_as_save(self):
        def fn(x):
            y = x.mul(2).sin()
            tag_with_policy(y, CheckpointPolicy.MUST_SAVE)
            return y.exp().sin()

        a = torch.tensor(1., requires_grad=True)

        out, gm = checkpoint_with_fx(fn, a)
        assert out is not None
        out.backward()

        grad = a.grad
        a.grad = None

        b = fn(a)
        b.backward()
        grad_ref = a.grad

        self.assertEqual(grad, grad_ref)

    def test_error_on_sac_saved_mutated(self):
        a = torch.tensor(1., requires_grad=True)

        def fn(x):
            y = x.mul(2).sin()
            tag_with_policy(y, CheckpointPolicy.MUST_SAVE)
            y.add_(1)
            return y.exp().sin()

        with self.assertRaisesRegex(RuntimeError, "Trying to mutate a tensor being saved for backward"):
            checkpoint_with_fx(fn, a)

    def test_nest_sac_policy(self):
        def outer_policy(func, out, *args, **kwargs):
            return CheckpointPolicy.PREFER_SAVE

        def inner_policy(func, out, *args, **kwargs):
            return CheckpointPolicy.PREFER_RECOMPUTE

        def f(x):
            y = x.sin().sin().sin()

        def g(x):
            x = x.exp().exp().exp()
            x = apply_ac_policy(f, x, policy_fn=inner_policy)
            return x

        def h(x):
            return apply_ac_policy(g, x, policy_fn=outer_policy)

        a = torch.tensor(1., requires_grad=True)
        h(a)

    def test_rng(self):
        def fn(x):
            return torch.nn.functional.dropout(x, p=0.5, training=True).sum()

        torch.manual_seed(1234)
        a = torch.randn(100, 100, requires_grad=True)

        torch.manual_seed(1234)
        out, gm = checkpoint_with_fx(fn, a)
        out.backward()
        grad_with_checkpoint = a.grad.clone()

        a.grad = None
        torch.manual_seed(1234)
        out_no_checkpoint = fn(a)
        out_no_checkpoint.backward()
        grad_no_checkpoint = a.grad

        self.assertEqual(grad_with_checkpoint, grad_no_checkpoint)


if __name__ == "__main__":
    run_tests()
