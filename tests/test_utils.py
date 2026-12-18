"""Standalone layout, decay conversion, and initialization helpers."""

import math

import pytest
import torch
from torch import nn

import tracetorch as tt


METRICS = ("decay", "halflife", "tau", "horizon")


def _metric_values(decay):
    return {"decay": decay, "halflife": math.log(0.5) / math.log(decay),
            "tau": -1 / math.log(decay), "horizon": 1 / (1 - decay)}


@pytest.mark.parametrize("source", METRICS)
@pytest.mark.parametrize("target", METRICS)
def test_scalar_decay_conversion_has_known_values(source, target):
    values = _metric_values(0.5)
    assert tt.utils.convert_decay(values[source], source, target) == pytest.approx(values[target])


@pytest.mark.parametrize("source", METRICS)
@pytest.mark.parametrize("target", METRICS)
def test_tensor_decay_conversion_has_known_values(source, target, device):
    values = [_metric_values(decay) for decay in (0.5, 0.75)]
    inputs = torch.tensor([value[source] for value in values], dtype=torch.float64, device=device)
    expected = torch.tensor([value[target] for value in values], dtype=torch.float64, device=device)
    actual = tt.utils.convert_decay(inputs, source, target)
    assert actual.dtype == inputs.dtype and actual.shape == inputs.shape
    assert actual.device == inputs.device
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, 2.0])
def test_decay_conversion_rejects_invalid_base_decay(tensor, value):
    with pytest.raises(ValueError, match="outside"):
        tt.utils.convert_decay(torch.tensor(value) if tensor else value, "decay", "tau")


@pytest.mark.parametrize("source,target", [("unknown", "decay"), ("decay", "unknown")])
def test_decay_conversion_rejects_unknown_metrics(source, target):
    with pytest.raises(ValueError, match="Unknown"):
        tt.utils.convert_decay(0.5, source, target)


@pytest.mark.parametrize("target", ["tau", "halflife"])
def test_tensor_decay_conversion_preserves_autograd(target, device):
    decay = torch.tensor([0.5, 0.75], dtype=torch.float64, device=device, requires_grad=True)
    tt.utils.convert_decay(decay, "decay", target).sum().backward()
    coefficient = math.log(2) if target == "halflife" else 1.0
    expected = coefficient / (decay.detach() * decay.detach().log().square())
    torch.testing.assert_close(decay.grad, expected)


def test_tensor_halflife_to_decay_preserves_autograd(device):
    halflife = torch.tensor([1.0, 4.0], dtype=torch.float64, device=device, requires_grad=True)
    decay = tt.utils.convert_decay(halflife, "halflife", "decay")
    decay.sum().backward()
    expected = decay.detach() * math.log(2) / halflife.detach().square()
    torch.testing.assert_close(halflife.grad, expected)


@pytest.mark.parametrize("inverse,activation,values", [
    (tt.transforms.unit_interval.inverse, torch.sigmoid, [0.01, 0.25, 0.5, 0.9, 0.99]),
    (tt.transforms.positive.inverse, nn.functional.softplus, [0.01, 0.5, 1.0, 10.0]),
])
def test_initialization_transform_round_trip(inverse, activation, values):
    values = torch.tensor(values, dtype=torch.float64)
    torch.testing.assert_close(activation(inverse(values)), values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("inverse,value", [
    (tt.transforms.unit_interval.inverse, 0.0), (tt.transforms.unit_interval.inverse, 1.0),
    (tt.transforms.unit_interval.inverse, -0.1), (tt.transforms.unit_interval.inverse, 1.1),
    (tt.transforms.positive.inverse, 0.0), (tt.transforms.positive.inverse, -1.0),
])
def test_initialization_transform_rejects_values_outside_domain(inverse, value):
    with pytest.raises(ValueError):
        inverse(torch.tensor(value))


def test_move_dim_round_trip_and_multiple_axes():
    x = torch.randn(2, 4, 3, 5)
    layout = tt.utils.MoveDim(-3, -1)
    reverse = tt.utils.MoveDim(-1, -3)
    torch.testing.assert_close(reverse(layout(x)), x)
    multi = tt.utils.MoveDim((0, 1), (1, 0))
    torch.testing.assert_close(multi(x), x.movedim((0, 1), (1, 0)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_large_positive_threshold_and_small_values_round_trip(dtype, device):
    values = torch.tensor([1e-4, 0.1, 1., 20., 21., 100., 1000.], device=device, dtype=dtype)
    neuron = tt.snn.LIF(len(values), threshold=values)
    assert torch.isfinite(neuron.raw_threshold).all()
    torch.testing.assert_close(neuron.threshold, values, rtol=8 * torch.finfo(dtype).eps, atol=0.)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("transform", [tt.transforms.positive, tt.transforms.unit_interval])
def test_nonfinite_values_rejected_before_registration(value, transform):
    layer = tt.Module()
    with pytest.raises(ValueError):
        layer.define_parameter("gain", torch.tensor(value), transform=transform)
    assert not layer.state_dict()


@pytest.mark.parametrize("transform", [tt.transforms.positive, tt.transforms.unit_interval])
def test_transforms_reject_integer_inputs_instead_of_truncating(transform):
    with pytest.raises(TypeError, match="floating-point"):
        transform.inverse(torch.tensor(1))
    with pytest.raises(TypeError, match="floating-point"):
        transform(torch.tensor(1))


@pytest.mark.parametrize("source", ["tau", "halflife", "horizon"])
@pytest.mark.parametrize("value", [0.0, -1e-6, float("inf"), float("nan")])
def test_invalid_duration_is_rejected_before_conversion(source, value):
    for bad in (value, torch.tensor([2., value])):
        with pytest.raises(ValueError, match=source):
            tt.utils.convert_decay(bad, source, "decay")


@pytest.mark.parametrize("value", [torch.tensor(1e-40), torch.nextafter(torch.tensor(1.), torch.tensor(0.))])
def test_decay_initialization_cannot_round_to_a_saturated_endpoint(value):
    # Different kernels can round differently. A representable result must
    # stay inside the domain and retain its derivative.
    try:
        layer = tt.snn.LI(1, beta=value)
    except ValueError as exc:
        assert "endpoint" in str(exc) or "between" in str(exc)
    else:
        assert 0 < layer.beta.item() < 1
        layer.beta.backward()
        assert layer.raw_beta.grad.item() > 0
