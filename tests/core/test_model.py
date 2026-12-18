"""Recursive model operations and hidden-state checkpoint contracts."""

import pytest
import torch
from torch import nn

import tracetorch as tt


class StatefulLayer(tt.Module):
    """Minimal stateful module to test core operations without SNN/RNN behavior."""

    def __init__(self, names=("mem",)):
        super().__init__()
        self.define_parameter("gain", torch.ones(4))
        self.names = names
        for name in names:
            self.define_state(name, (4,))

    def forward(self, x):
        self.ensure_states(x)
        for name in self.names:
            setattr(self, name, 0.5 * getattr(self, name) + self.gain * x)
        return getattr(self, self.names[0])


def test_state_checkpoints_are_unique_independent_and_separate_from_weights():
    model = tt.Module()
    model.net = nn.Sequential(StatefulLayer(("mem", "prev_output")), StatefulLayer(("H", "C")))
    model.alias = model.net[0]
    model.cycle = {"model": model}
    model.net(torch.ones(2, 4))
    model.compile_parameters()
    states = model.save_states()
    assert set(states) == {"net.0.mem", "net.0.prev_output", "net.1.H", "net.1.C"}
    assert set(model.state_dict()) == {"net.0.raw_gain", "net.1.raw_gain", "alias.raw_gain"}
    for name in states:
        assert name not in model.state_dict()
    weights = {key: value.clone() for key, value in model.state_dict().items()}
    model.reset_states()
    model.load_states(states)
    torch.testing.assert_close(model.net[0].mem, states["net.0.mem"])
    model.net[0].mem.add_(1)
    assert not torch.equal(model.net[0].mem, states["net.0.mem"])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[key])
    with pytest.raises(ValueError, match="extra"):
        model.load_states({**states, "net.0.raw_gain": torch.ones(4)})
    model.load_states({})
    torch.testing.assert_close(model.net[0].mem, states["net.0.mem"] + 1)
    model.reset_states()
    with pytest.raises(ValueError, match="Shape mismatch"):
        model.load_states({**states, "net.0.mem": torch.zeros(2, 3)})
    model.load_states(states)
    model.load_state_dict(weights)
    torch.testing.assert_close(model.net[0].mem, states["net.0.mem"])


def test_only_registered_tracetorch_modules_receive_operations_once():
    class Decoy(nn.Module):
        def reset_states(self):
            pytest.fail("Called a method on an ordinary PyTorch module")

        detach_states = compile_parameters = decompile_parameters = reset_states

    class Counter(StatefulLayer):
        calls = 0

        def reset_state(self, name):
            self.calls += 1
            super().reset_state(name)

    root = StatefulLayer()
    root.child = Decoy()
    shared = Counter()
    root.child.blocks = nn.ModuleDict({"block": nn.Sequential(shared)})
    root.alias = shared
    root.unregistered = [StatefulLayer()]
    for layer in (root, shared, root.unregistered[0]):
        layer(torch.ones(2, 4))
    assert set(root.save_states()) == {"mem", "child.blocks.block.0.mem"}
    root.detach_states()
    assert not root.mem.requires_grad and not shared.mem.requires_grad
    root.compile_parameters()
    assert not root.raw_gain.requires_grad and not shared.raw_gain.requires_grad
    root.decompile_parameters()
    assert root.raw_gain.requires_grad and shared.raw_gain.requires_grad
    root.reset_states()
    assert shared.calls == 1
    assert root.mem is shared.mem is None
    assert root.unregistered[0].mem.requires_grad


def test_save_omits_uninitialized_states_and_owns_detached_snapshots():
    model = tt.Module()
    model.layer = StatefulLayer()
    assert model.save_states() == {}
    model.layer(torch.ones(2, 4))
    saved = model.save_states()
    assert not saved["layer.mem"].requires_grad
    assert saved["layer.mem"].data_ptr() != model.layer.mem.data_ptr()
    with torch.no_grad():
        model.layer.mem.add_(5)
    torch.testing.assert_close(saved["layer.mem"], torch.ones(2, 4))


@pytest.mark.parametrize("initialized", [0, 1, 2])
def test_empty_partial_and_full_snapshots_resume_only_the_saved_branches(initialized, tmp_path):
    source, restored = tt.Module(), tt.Module()
    for model in (source, restored):
        model.branches = nn.ModuleList([StatefulLayer(), StatefulLayer()])
    restored.load_state_dict(source.state_dict())
    for branch in source.branches[:initialized]:
        branch(torch.full((2, 4), 2.0))

    checkpoint = tmp_path / "states.pt"
    torch.save(source.save_states(), checkpoint)
    states = torch.load(checkpoint, weights_only=True)
    restored.load_states(states)
    assert len(states) == initialized
    for index, (original, resumed) in enumerate(zip(source.branches, restored.branches)):
        if original.mem is None:
            assert resumed.mem is None
        else:
            assert resumed.mem.data_ptr() != states[f"branches.{index}.mem"].data_ptr()
        x = torch.full((2, 4), 3.0)
        torch.testing.assert_close(resumed(x), original(x))


@pytest.mark.parametrize("strict", [True, False])
def test_partial_state_loading_preserves_unspecified_states_and_parameters(strict):
    model = tt.Module()
    model.layer = StatefulLayer(("mem", "other"))
    model.layer(torch.ones(2, 4))
    weight = model.layer.raw_gain.detach().clone()
    model.load_states({"layer.mem": torch.full((2, 4), 3.0)}, strict=strict)
    torch.testing.assert_close(model.layer.mem, torch.full((2, 4), 3.0))
    torch.testing.assert_close(model.layer.other, torch.ones(2, 4))
    torch.testing.assert_close(model.layer.raw_gain, weight)


def test_nonstrict_state_loading_skips_unknown_paths():
    model = tt.Module()
    model.layer = StatefulLayer()
    model.load_states({"layer.mem": torch.ones(2, 4), "unrelated": torch.zeros(1)}, strict=False)
    torch.testing.assert_close(model.layer.mem, torch.ones(2, 4))


def test_state_loading_preserves_saved_dtype_and_can_convert_it_explicitly(device):
    model = tt.Module()
    model.layer = StatefulLayer().to(device)
    saved = {"layer.mem": torch.full((2, 4), 3.0, dtype=torch.float64, requires_grad=True)}
    model.load_states(saved)
    assert model.layer.mem.dtype == torch.float64
    assert model.layer.mem.device == model.layer.raw_gain.device
    assert not model.layer.mem.requires_grad

    model.load_states(saved, device="cpu", dtype=torch.float32)
    assert model.layer.mem.dtype == torch.float32
    assert model.layer.mem.device.type == "cpu"
    assert saved["layer.mem"].dtype == torch.float64
    assert saved["layer.mem"].requires_grad


def test_state_loading_rejects_an_incompatible_live_batch_without_changing_memory():
    model = tt.Module()
    model.layer = StatefulLayer()
    model.layer(torch.ones(2, 4))
    with pytest.raises(ValueError, match="Shape mismatch"):
        model.load_states({"layer.mem": torch.ones(3, 4)})
    torch.testing.assert_close(model.layer.mem, torch.ones(2, 4))
    model.reset_states()
    model.load_states({"layer.mem": torch.ones(3, 4)})
    torch.testing.assert_close(model.layer(torch.ones(3, 4)), torch.full((3, 4), 1.5))


@pytest.mark.parametrize("invalid,error", [(torch.zeros(2, 3), ValueError),
                                         (torch.empty(2, 4, device="meta"), NotImplementedError),
                                         ("not a tensor", TypeError)])
def test_invalid_checkpoint_is_validated_before_any_state_is_changed(invalid, error):
    model = tt.Module()
    model.layer = StatefulLayer(("mem", "other"))
    model.layer(torch.ones(2, 4))
    checkpoint = {"layer.mem": torch.full((2, 4), 3.0), "layer.other": invalid}
    with pytest.raises(error):
        model.load_states(checkpoint)
    torch.testing.assert_close(model.layer.mem, torch.ones(2, 4))
    torch.testing.assert_close(model.layer.other, torch.ones(2, 4))


def test_state_only_module_restores_to_the_existing_stream_device(device):
    module = tt.Module()
    module.define_state("mem", (3,))
    module.ensure_states(torch.zeros(2, 3, device=device))
    module.load_states({"mem": torch.ones(2, 3)})
    torch.testing.assert_close(module.mem, torch.ones(2, 3, device=device))


def test_mask_restarts_nested_streams_from_their_declared_templates(device):
    root, child = tt.Module(), tt.Module()
    root.define_state("counter", (), dtype=torch.long, initial=3)
    root.define_state("unused", (5,))
    template = torch.arange(6.).reshape(2, 3)
    child.define_state("history", (2, 3), initial=template)
    child.define_state("scalar", (), dim=None, initial=-1)
    root.nested = nn.Sequential(nn.Identity(), child)
    root.to(device)
    x = torch.zeros(3, 4, device=device)
    root.ensure_state("counter", x)
    child.ensure_states(x)
    root.counter.add_(10)
    child.history.fill_(12)
    child.scalar.fill_(7)
    root.reset_states(mask=torch.tensor([False, True, False]))
    assert root.unused is None and root.counter.dtype == torch.long
    assert root.counter.tolist() == [13, 3, 13]
    torch.testing.assert_close(child.history[1].cpu(), template)
    assert (child.history[[0, 2]] == 12).all()
    assert (child.scalar[1] == -1).all() and (child.scalar[[0, 2]] == 7).all()
    child.history[1].zero_()
    torch.testing.assert_close(child.initial_history.cpu(), template)
    child.reset_state("history", mask=torch.ones(3, dtype=torch.bool, device=device))
    torch.testing.assert_close(child.history.cpu(), template.expand(3, 2, 3))
    assert (child.scalar[0] == 7).all()


def test_mask_keeps_continuing_gradient_paths_and_reuses_learned_start(device):
    layer = tt.Module()
    layer.define_state("h", (2,), initial=0.5, learn_initial=True)
    layer.to(device)
    x = torch.ones(3, 2, requires_grad=True, device=device)
    layer.ensure_states(x)
    layer.h = 2 * layer.h + x
    finished = torch.tensor([False, True, False], device=device)
    layer.reset_states(mask=finished)
    finished.fill_(False)  # Reusing a caller's mask cannot affect backward.
    torch.testing.assert_close(layer.h.cpu(), torch.tensor([[2., 2.], [.5, .5], [2., 2.]]))
    layer.h.sum().backward()
    torch.testing.assert_close(x.grad.cpu(), torch.tensor([[1., 1.], [0., 0.], [1., 1.]]))
    torch.testing.assert_close(layer.initial_h.grad.cpu(), torch.tensor([5., 5.]))
    layer.reset_states(mask=torch.ones(3, dtype=torch.bool))
    layer.h.sum().backward()  # A full restart must no longer touch the consumed graph.
    torch.testing.assert_close(layer.initial_h.grad.cpu(), torch.tensor([8., 8.]))


def test_masked_reset_is_atomic_and_does_not_mistake_features_for_batch():
    root = tt.snn.LIF(2, threshold=0.5)
    root.child = tt.rnn.LSTM(2, 2)
    root(torch.ones(2, 2))
    root.child(torch.ones(2))  # One unbatched vector has no batch axis.
    saved = root.save_states()
    with pytest.raises(ValueError, match="child.h"):
        root.reset_states(mask=torch.tensor([False, True]))
    torch.testing.assert_close(root.save_states(), saved)
    root.child.reset_states()
    original = root.mem
    root.reset_states(mask=torch.zeros(2, dtype=torch.bool))
    assert root.mem is original
    root.reset_states(mask=torch.tensor([False, True]))
    assert root.mem.tolist() == root.event.tolist() == [[1., 1.], [0., 0.]]
    assert root.child.h is root.child.c is None


@pytest.mark.parametrize("mask,error", [
    ([True, False], TypeError), (torch.tensor([0, 1]), TypeError),
    (torch.tensor([True]), ValueError), (torch.tensor(True), ValueError),
    (torch.ones(2, 1, dtype=torch.bool), ValueError),
])
def test_invalid_mask_cannot_change_memory(mask, error):
    layer = tt.snn.LI(1)
    layer(torch.ones(2, 1))
    with pytest.raises(error, match="mask"):
        layer.reset_states(mask=mask)
    torch.testing.assert_close(layer.mem, torch.ones(2, 1))
