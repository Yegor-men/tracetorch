"""Analytical, numerical, and surrogate-gradient contracts."""

import pytest
import torch

import tracetorch as tt

from tests._cases import SNN_CLASSES


@pytest.mark.parametrize("detach", [False, True], ids=["full_history", "detached_history"])
def test_li_input_and_raw_decay_gradients_are_analytical(detach):
    layer = tt.snn.LI(1, beta=torch.tensor(0.5, dtype=torch.float64))
    first = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    second = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    layer(first)
    if detach:
        layer.detach_states()
    result = layer(second)
    torch.testing.assert_close(result, torch.tensor([4.0], dtype=torch.float64))
    result.sum().backward()
    if detach:
        assert first.grad is None
    else:
        torch.testing.assert_close(first.grad, torch.tensor([0.5], dtype=torch.float64))
    torch.testing.assert_close(second.grad, torch.ones_like(second))
    # d(mem2)/d(raw_beta) = input1 * beta * (1 - beta).
    torch.testing.assert_close(layer.raw_beta.grad, torch.tensor(0.5, dtype=torch.float64))


def test_li_three_step_gradient_includes_all_temporal_paths():
    layer = tt.snn.LI(1, beta=torch.tensor(0.5, dtype=torch.float64))
    sequence = torch.tensor([[2.0], [3.0], [-1.0]], dtype=torch.float64, requires_grad=True)
    for x in sequence:
        result = layer(x)
    result.sum().backward()
    torch.testing.assert_close(sequence.grad, torch.tensor([[0.25], [0.5], [1.0]],
                                                          dtype=torch.float64))
    # mem3 = beta**2 * input1 + beta * input2 + input3.
    torch.testing.assert_close(layer.raw_beta.grad, torch.tensor(1.25, dtype=torch.float64))


def test_reset_discards_values_and_temporal_gradient_paths():
    layer = tt.snn.LI(1, beta=0.5)
    first, second = (torch.tensor([value], requires_grad=True) for value in (2.0, 3.0))
    layer(first)
    layer.reset_states()
    result = layer(second)
    result.sum().backward()
    torch.testing.assert_close(result, second)
    assert first.grad is None
    torch.testing.assert_close(second.grad, torch.ones_like(second))
    torch.testing.assert_close(layer.raw_beta.grad, torch.zeros_like(layer.raw_beta))


@pytest.mark.parametrize("learnable", [False, True])
def test_frozen_parameters_do_not_block_input_gradients(learnable):
    layer = tt.snn.LI(1, beta=0.5, learn_beta=learnable)
    x = torch.tensor([2.0], requires_grad=True)
    layer(x)
    layer(torch.zeros_like(x)).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.5]))
    if learnable:
        torch.testing.assert_close(layer.raw_beta.grad, torch.tensor([0.5]))
    else:
        assert layer.raw_beta.grad is None


@pytest.mark.parametrize("spike_fn", [tt.snn.spike_fn.smooth, tt.snn.spike_fn.deterministic,
                                      tt.snn.spike_fn.stochastic], ids=lambda fn: fn.__name__)
def test_spike_backward_matches_prescribed_surrogate(spike_fn):
    x = torch.tensor([-1.0, -0.25, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
    upstream = torch.tensor([-2.0, 0.5, 1.5, 3.0], dtype=torch.float64)
    spike_fn(x).backward(upstream)
    # d sigmoid(4x) / dx = sech(2x)**2; independent expression for the slope.
    torch.testing.assert_close(x.grad, upstream / torch.cosh(2 * x.detach()).square(),
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("layer_class", SNN_CLASSES, ids=lambda cls: cls.__name__)
def test_smooth_temporal_dynamics_pass_numerical_gradcheck(layer_class):
    kwargs = {"spike_fn": tt.snn.spike_fn.smooth} if layer_class is tt.snn.LIF else {}
    layer = layer_class(2, **kwargs).double()
    sequence = torch.tensor([[0.2, -0.3], [0.4, 0.1], [-0.1, 0.5]],
                            dtype=torch.float64, requires_grad=True)
    names = tuple(name for name, _ in layer.named_parameters())
    raw_values = tuple(value.detach().clone().requires_grad_() for value in layer.parameters())

    def trajectory(inputs, *raw):
        # Numerical checks call repeatedly; every call must start at the same state.
        layer.reset_states()
        for x in inputs:
            output = torch.func.functional_call(layer, dict(zip(names, raw)), (x,))
        return output

    assert torch.autograd.gradcheck(trajectory, (sequence,) + raw_values)


def test_thousand_step_impulse_and_gradients_match_closed_form():
    steps = 1000
    beta = 0.999
    layer = tt.snn.LI(1, beta=torch.tensor(beta, dtype=torch.float64))
    x = torch.zeros(steps, 1, dtype=torch.float64)
    x[0] = 1
    x.requires_grad_()
    trace = torch.stack([layer(step) for step in x])
    trace[-1].backward()
    powers = beta ** torch.arange(steps, dtype=torch.float64)
    torch.testing.assert_close(trace[:, 0], powers, rtol=1e-10, atol=0)
    torch.testing.assert_close(x.grad[:, 0], powers.flip(0), rtol=1e-10, atol=0)
    # The optimizer sees logit(beta), so include the sigmoid derivative.
    expected = (steps - 1) * powers[-1] * (1 - beta)
    torch.testing.assert_close(layer.raw_beta.grad, expected, rtol=1e-10, atol=0)
