"""Independent trajectories, spike distributions and feature shapes."""

import math

import pytest
import torch

import tracetorch as tt
from tests._cases import SNN_CLASSES


def test_deterministic_spikes_include_the_threshold():
    x = torch.tensor([-1.0, -0.001, 0.0, 0.001, 1.0])
    torch.testing.assert_close(tt.snn.spike_fn.deterministic(x), torch.tensor([0., 0., 1., 1., 1.]))


def test_smooth_spikes_have_known_values():
    x = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64)
    expected = 1 / (1 + torch.exp(-4 * x))
    torch.testing.assert_close(tt.snn.spike_fn.smooth(x), expected, rtol=1e-12, atol=1e-12)


def test_stochastic_spikes_are_binary_with_correct_extremes_and_balanced_threshold():
    torch.testing.assert_close(tt.snn.spike_fn.stochastic(torch.tensor([-100.0, 100.0])),
                               torch.tensor([0.0, 1.0]))
    events = tt.snn.spike_fn.stochastic(torch.zeros(20000))
    assert ((events == 0) | (events == 1)).all()
    # A wide deterministic-seed tolerance, not an exact RNG sequence contract.
    assert abs(events.mean().item() - 0.5) < 0.025


@pytest.mark.parametrize("cell", SNN_CLASSES)
@pytest.mark.parametrize("width", [0, -1, 1.5, True, None, "4"])
def test_invalid_feature_count(cell, width):
    with pytest.raises(ValueError, match="positive integer"):
        cell(width)


@pytest.mark.parametrize("cell", SNN_CLASSES)
def test_width_and_stream_identity_cannot_broadcast(cell):
    layer = cell(3)
    with pytest.raises(ValueError, match="features"):
        layer(torch.zeros(2, 1))
    assert layer.save_states() == {}
    layer(torch.randn(2, 3))
    before = layer.save_states()
    with pytest.raises(ValueError, match="Reset states"):
        layer(torch.randn(1, 3))
    torch.testing.assert_close(before, layer.save_states())
    layer.reset_states()
    assert layer(torch.randn(1, 3)).shape == (1, 3)


def test_shared_scalar_and_heterogeneous_initial_values():
    beta = torch.tensor([0.1, 0.5, 0.8])
    layer = tt.snn.LIF(3, beta=beta, threshold=1.5, threshold_rank=0, learn_threshold=False)
    torch.testing.assert_close(layer.beta, beta)
    torch.testing.assert_close(layer.threshold, torch.tensor(1.5))
    assert not layer.raw_threshold.requires_grad
    with pytest.raises(ValueError):
        tt.snn.LI(3, torch.rand(1))
    with pytest.raises(ValueError):
        tt.snn.LI(3, beta_rank=2)


@pytest.mark.parametrize("cell", SNN_CLASSES)
@pytest.mark.parametrize("smooth", [False, True])
def test_trajectory_matches_scalar_equations(cell, smooth, device):
    firing = cell is tt.snn.LIF
    kwargs = {}
    if firing and smooth:
        kwargs["spike_fn"] = tt.snn.spike_fn.smooth
    layer = cell(1, beta=0.5, **kwargs).to(device=device, dtype=torch.double)
    mem = event = 0.
    for x in (1., 0., 2., 0.125, -0.5, 0., 0.75):
        mem = 0.5 * (mem - event) + (0.5 * x if cell is tt.snn.EMA else x)
        if firing:
            event = 1 / (1 + math.exp(-4 * (mem - 1))) if smooth else float(mem >= 1)
        result = layer(torch.tensor([x], dtype=torch.double, device=device))
        assert result.item() == pytest.approx(event if firing else mem, abs=1e-7)
        assert layer.mem.item() == pytest.approx(mem, abs=1e-7)


@pytest.mark.parametrize("fire", [tt.snn.spike_fn.deterministic, tt.snn.spike_fn.smooth,
                                  tt.snn.spike_fn.stochastic])
def test_synaptic_composition_matches_outputs_and_all_gradients(fire):
    class Filtered(tt.Module):
        def __init__(self):
            super().__init__()
            self.synapse = tt.snn.EMA(3, beta=0.4)
            self.lif = tt.snn.LIF(3, beta=0.8, spike_fn=fire)

        def forward(self, x):
            return self.lif(self.synapse(x))

    cell = Filtered()
    sequential = torch.nn.Sequential(tt.snn.EMA(3, beta=0.4), tt.snn.LIF(3, beta=0.8, spike_fn=fire))
    inputs = torch.randn(8, 2, 3, requires_grad=True)

    def trajectory(model):
        torch.manual_seed(123)
        outputs = torch.stack([model(x) for x in inputs])
        return outputs, torch.autograd.grad(outputs.sum(), (inputs, *model.parameters()))

    torch.testing.assert_close(trajectory(cell), trajectory(sequential))


def test_stochastic_neuron_reuses_the_emitted_event_in_its_reset():
    neuron = tt.snn.LIF(256, beta=0.5, spike_fn=tt.snn.spike_fn.stochastic)
    fired = neuron(torch.ones(256))
    neuron(torch.zeros(256))
    torch.testing.assert_close(neuron.mem, 0.5 * (1 - fired))


def test_custom_firing_function_cannot_collapse_a_batch_axis():
    neuron = tt.snn.LIF(3, spike_fn=lambda x: x.mean(0))
    with pytest.raises(ValueError, match="same shape"):
        neuron(torch.ones(2, 3))


@pytest.mark.parametrize("firing", [tt.snn.spike_fn.deterministic, tt.snn.spike_fn.stochastic,
                                    tt.snn.spike_fn.smooth])
def test_all_trainable_parameters_receive_a_signal_from_the_last_event(firing):
    cell = torch.nn.Sequential(tt.snn.EMA(2, beta=0.25),
                               tt.snn.LIF(2, beta=0.6, threshold=0.8, spike_fn=firing))
    for x in ([0.6, 0.4], [0.8, 0.5], [0.3, 0.2]):
        final = cell(torch.tensor(x))
    final.sum().backward()
    for name, parameter in cell.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all() and (parameter.grad != 0).all(), name


def test_hard_firing_boundary_is_the_effective_threshold():
    layer = tt.snn.LIF(3, threshold=0.2)
    threshold = layer.threshold.detach()
    x = torch.stack([torch.nextafter(threshold[0], torch.tensor(0.)), threshold[1],
                     torch.nextafter(threshold[2], torch.tensor(1.))])
    torch.testing.assert_close(layer(x), torch.tensor([0., 1., 1.]))


def test_learning_a_projection_requires_a_path_to_a_loss_before_detach():
    # Moving the write across the step boundary leaves fixed-weight outputs
    # unchanged, but changes who receives credit in online training.
    def trial(write_first, detach):
        torch.manual_seed(3)
        lif = tt.snn.LIF(3, threshold=0.5, spike_fn=tt.snn.spike_fn.smooth)
        write = torch.nn.Linear(3, 2, bias=False)
        ema = tt.snn.EMA(2)
        read = torch.nn.Linear(2, 3, bias=False)
        outputs = []
        for x in torch.randn(6, 4, 3):
            lif.ensure_states(x)
            ema.ensure_states(x)
            if write_first:
                ema(write(lif.event))
            event = lif(x + read(ema.mem))
            outputs.append(event)
            if not write_first:
                ema(write(event))
            if detach:
                lif.detach_states()
                ema.detach_states()
        result = torch.stack(outputs)
        result.square().mean().backward()
        return result, (write.weight.grad, ema.raw_beta.grad, read.weight.grad)

    torch.testing.assert_close(trial(True, False), trial(False, False))
    early, connected = trial(True, True)
    late, disconnected = trial(False, True)
    torch.testing.assert_close(early, late)
    assert all(g is not None and g.norm() > 0 for g in connected)
    assert disconnected[:2] == (None, None)
    torch.testing.assert_close(connected[2], disconnected[2])
