"""Contracts for generic parameter and state management."""

import gc
import io
import inspect
from copy import deepcopy

import pytest
import torch
from torch import nn

import tracetorch as tt


def _decay_layer(beta, learnable=True):
    layer = tt.Module()
    layer.define_parameter("beta", torch.full((4,), beta), learnable,
                           transform=tt.transforms.unit_interval)
    return layer


@pytest.mark.parametrize("reference_shape,state_shape,dim,expected", [
    ((8,), (5, 4), -1, (5, 4)),
    ((2, 8), (5, 4), -1, (2, 5, 4)),
    ((2, 3, 8), (5, 4), -1, (2, 3, 5, 4)),
    ((2, 3, 6, 8), (5, 4), -2, (2, 3, 5, 4)),
    ((2, 3, 6, 8), (5, 4), -4, (5, 4)),
    ((2, 8), (4,), None, (2, 8, 4)),
    ((2, 8), (), -1, (2,)),
    ((), (4,), None, (4,)),
])
def test_state_allocation(reference_shape, state_shape, dim, expected, device):
    layer = tt.Module()
    layer.define_state(name="state", shape=state_shape, dim=dim)
    reference = torch.empty(reference_shape, dtype=torch.float64, device=device)
    layer.ensure_state("state", reference)
    assert layer.state.shape == expected
    assert layer.state.dtype == reference.dtype
    assert layer.state.device == reference.device
    assert torch.count_nonzero(layer.state) == 0
    assert not layer.state.requires_grad
    assert not layer.state_dict()
    assert not hasattr(layer, "num_features")
    assert not hasattr(layer, "dim")
    assert not hasattr(layer, "to_working_dim")
    assert not hasattr(layer, "from_working_dim")


@pytest.mark.parametrize("dim", [0, 1, 2, -1.5, True])
def test_state_rejects_invalid_dimension(dim):
    with pytest.raises(ValueError):
        tt.Module().define_state("state", (4,), dim)


@pytest.mark.parametrize("shape", [4, [4], (-1,), (1.5,), (True,)])
def test_state_rejects_invalid_shape(shape):
    with pytest.raises(ValueError):
        tt.Module().define_state("state", shape)


def test_state_lifecycle_and_independent_rules():
    layer = tt.Module()
    layer.define_state("mem", (5,))
    layer.define_state("matrix", (5, 4), dim=-2)
    layer.define_state("append", (4,), dim=None)
    reference = torch.empty(2, 3, 8)
    layer.ensure_states(reference)
    assert layer.mem.shape == (2, 3, 5)
    assert layer.matrix.shape == (2, 5, 4)
    assert layer.append.shape == (2, 3, 8, 4)

    original = layer.mem
    layer.mem.fill_(7)
    with pytest.raises(ValueError, match="Reset states"):
        layer.ensure_states(torch.empty(9, 8))
    assert layer.mem is original
    assert torch.all(layer.mem == 7)
    layer.mem = torch.ones_like(layer.mem, requires_grad=True) * 2
    layer.detach_state("mem")
    assert not layer.mem.requires_grad
    layer.reset_state("matrix")
    assert layer.matrix is None and layer.mem is not None
    layer.reset_states()
    assert all(getattr(layer, name) is None for name in ("mem", "matrix", "append"))
    layer.ensure_states(torch.empty(9, 8))
    assert layer.mem.shape == (9, 5)
    assert layer.matrix.shape == (5, 4)
    assert layer.append.shape == (9, 8, 4)


def test_state_rejects_removing_more_dimensions_than_exist():
    layer = tt.Module()
    layer.define_state("state", (4,), dim=-2)
    with pytest.raises(ValueError):
        layer.ensure_states(torch.empty(8))


def test_custom_ensure_state_is_used_by_plural_method():
    class RestingLayer(tt.Module):
        def __init__(self):
            super().__init__()
            self.define_parameter("bias", torch.full((4,), 2.0))
            self.define_state("mem", (4,))

        def ensure_state(self, state_name, reference_tensor):
            if getattr(self, state_name) is None:
                super().ensure_state(state_name, reference_tensor)
                setattr(self, state_name, getattr(self, state_name) + self.bias)

    layer = RestingLayer()
    layer.ensure_states(torch.empty(3, 4))
    assert torch.all(layer.mem == 2)
    layer.mem.sum().backward()
    torch.testing.assert_close(layer.raw_bias.grad, torch.full((4,), 3.0))


@pytest.mark.parametrize("shape", [(), (4,), (2, 3), (2, 3, 4)])
@pytest.mark.parametrize("learnable", [False, True])
def test_parameter_accepts_arbitrary_tensor_shape(shape, learnable):
    layer = tt.Module()
    value = torch.ones(shape, dtype=torch.float64)
    calls = []

    def initialize(tensor):
        calls.append(tensor)
        return torch.log(tensor)

    layer.define_parameter("value", value, learnable,
                           transform=tt.transforms.Transform(torch.exp, initialize))
    assert isinstance(layer.raw_value, nn.Parameter)
    assert layer.raw_value.requires_grad is learnable
    assert layer.raw_value.shape == shape
    assert layer.raw_value.dtype == value.dtype
    torch.testing.assert_close(layer.value, value)
    raw = layer.raw_value
    layer.compile_parameter("value")
    layer.compile_parameter("value")
    assert not raw.requires_grad and raw.grad is None
    assert not layer.value.requires_grad
    assert layer.value.data_ptr() != raw.data_ptr()
    assert len(list(layer.buffers())) == 1
    assert set(layer.state_dict()) == {"raw_value"}
    layer.decompile_parameter("value")
    layer.decompile_parameter("value")
    assert layer.raw_value is raw
    assert raw.requires_grad is learnable
    assert not list(layer.buffers())
    assert len(calls) == 1
    torch.testing.assert_close(layer.value, value)


def test_base_parameter_requires_tensor_without_rank_convenience():
    with pytest.raises(TypeError):
        tt.Module().define_parameter("value", 0.9)
    with pytest.raises(TypeError):
        tt.Module().define_parameter("value", torch.tensor(0.9), rank=1)


def test_learnability_changes_survive_compilation_and_singular_operations():
    layer = tt.Module()
    layer.define_parameter("first", torch.ones(4))
    layer.define_parameter("second", torch.ones(2), learnable=False)
    layer.compile_parameter("first")
    assert not layer.raw_first.requires_grad
    assert "_compiled_second" not in layer._buffers
    layer.set_parameter_learnable("first", False)
    layer.compile_parameters()
    layer.set_parameter_learnable("second", True)
    assert not layer.raw_second.requires_grad
    layer.compile_parameters()
    layer.decompile_parameter("first")
    assert not layer.raw_first.requires_grad
    assert "_compiled_second" in layer._buffers
    layer.decompile_parameters()
    assert layer.raw_second.requires_grad
    layer.set_parameter_learnable("first", True)
    layer.first.sum().backward()
    assert layer.raw_first.grad is not None
    layer.set_parameter_learnable("first", False)
    assert layer.raw_first.grad is None


def test_compilation_clears_gradients_preserves_optimizer_and_freezes_updates():
    layer = tt.Module()
    layer.define_parameter("weight", torch.ones(4))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1)
    raw = layer.raw_weight
    layer.weight.sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    layer.weight.sum().backward()
    assert raw.grad is not None
    layer.compile_parameters()
    assert raw.grad is None
    before = raw.detach().clone()
    optimizer.step()
    torch.testing.assert_close(raw, before)
    layer.decompile_parameters()
    assert optimizer.param_groups[0]["params"][0] is layer.raw_weight is raw
    layer.weight.sum().backward()
    optimizer.step()
    assert not torch.equal(raw, before)


def test_compiled_buffers_follow_dtype_and_are_never_in_weight_checkpoints(device):
    layer = _decay_layer(0.9, learnable=False)
    layer.define_parameter("threshold", torch.ones(4))
    layer.define_state("mem", (4,))
    layer.to(device)
    reference = torch.ones(2, 4, device=device)
    layer.ensure_states(reference)
    before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    layer.compile_parameters()
    assert set(layer.state_dict()) == set(before)
    for name, tensor in layer.state_dict().items():
        torch.testing.assert_close(tensor, before[name])
    stream = io.BytesIO()
    torch.save(layer.state_dict(), stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    assert set(saved) == {"raw_beta", "raw_threshold"}
    layer.double()
    assert layer.beta.dtype == layer.raw_beta.dtype == torch.float64
    assert all(buffer.dtype == torch.float64 for buffer in layer.buffers())
    assert layer.beta.device == layer.raw_beta.device == reference.device
    assert layer.mem.dtype == torch.float64
    torch.testing.assert_close(layer.mem, reference.double() * 0)
    layer.reset_states()
    layer.ensure_states(torch.ones(2, 4, dtype=torch.float64, device=device))
    assert layer.mem.dtype == torch.float64


def test_registered_states_follow_module_conversion_and_keep_temporal_gradients(device):
    model = nn.Sequential(tt.snn.LI(4, beta=0.5, learn_beta=False))
    x = torch.ones(2, 4, requires_grad=True)
    model(x)
    model[0].define_state("count", ())
    model[0].define_state("unused", (4,))
    model[0].count = torch.ones(2, dtype=torch.long)

    model.to(device=device, dtype=torch.float64)
    assert model[0].mem.device == model[0].raw_beta.device
    assert model[0].mem.dtype == torch.float64
    assert model[0].raw_beta.dtype == torch.float64
    assert model[0].count.dtype == torch.long
    assert model[0].count.device == model[0].raw_beta.device
    assert model[0].unused is None
    assert set(model.state_dict()) == {"0.raw_beta"}
    output = model(torch.ones(2, 4, device=device, dtype=torch.float64))
    torch.testing.assert_close(output, torch.full_like(output, 1.5))
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.5))
    model.float()
    assert model[0].mem.dtype == model[0].raw_beta.dtype == torch.float32


@pytest.mark.parametrize("assign", [False, True])
def test_weight_loading_invalidates_caches_through_parent_module(assign):
    if assign and "assign" not in inspect.signature(nn.Module.load_state_dict).parameters:
        pytest.skip("PyTorch 2.0 supports only copying weight loads")
    model = nn.Sequential(_decay_layer(0.9, learnable=False))
    source = nn.Sequential(_decay_layer(0.5))
    model[0].compile_parameters()
    kwargs = {"assign": True} if assign else {}
    model.load_state_dict(source.state_dict(), **kwargs)
    assert not list(model[0].buffers())
    assert not model[0].raw_beta.requires_grad
    torch.testing.assert_close(model[0].beta, torch.full((4,), 0.5))
    model[0].compile_parameters()
    torch.testing.assert_close(model[0].beta, torch.full((4,), 0.5))


@pytest.mark.parametrize("method", ["detach_state", "reset_state", "ensure_state"])
def test_state_operations_reject_undeclared_names(method):
    layer = tt.Module()
    args = ("unknown", torch.empty(4)) if method == "ensure_state" else ("unknown",)
    with pytest.raises(KeyError, match="unknown"):
        getattr(layer, method)(*args)


@pytest.mark.parametrize("method", ["compile_parameter", "decompile_parameter",
                                    "set_parameter_learnable"])
def test_parameter_operations_reject_undeclared_names(method):
    layer = tt.Module()
    args = ("unknown", False) if method == "set_parameter_learnable" else ("unknown",)
    with pytest.raises(KeyError, match="unknown"):
        getattr(layer, method)(*args)


@pytest.mark.parametrize("name", ["", "bad.name", "training", "existing"])
@pytest.mark.parametrize("kind", ["parameter", "state"])
def test_definitions_reject_invalid_or_occupied_names(name, kind):
    layer = tt.Module()
    layer.define_state("existing", (4,))
    with pytest.raises(ValueError):
        if kind == "parameter":
            layer.define_parameter(name, torch.ones(4))
        else:
            layer.define_state(name, (4,))


def test_parameter_definition_owns_a_detached_copy_of_its_initial_value():
    layer = tt.Module()
    value = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_()
    layer.define_parameter("weight", value)
    original = value.detach().clone()
    assert layer.raw_weight.is_leaf and layer.raw_weight.grad_fn is None
    with torch.no_grad():
        value.add_(10)
    torch.testing.assert_close(layer.weight, original)


def test_learned_initial_state_receives_gradients_only_at_sequence_start():
    module = tt.Module()
    module.define_state("h", (2,), initial=0.5, learn_initial=True)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    x = torch.zeros(3, 2)
    module.ensure_states(x)
    module.h = 2 * module.h
    module.ensure_states(x)
    module.h.sum().backward()
    torch.testing.assert_close(module.initial_h.grad, torch.full((2,), 6.))
    optimizer.step()
    module.detach_states()
    assert not module.h.requires_grad
    torch.testing.assert_close(module.h, torch.ones_like(x))
    saved = module.save_states()
    module.reset_states()
    module.ensure_states(x)
    torch.testing.assert_close(module.h, torch.full_like(x, -0.1))
    module.load_states(saved)
    module.ensure_states(x)
    torch.testing.assert_close(module.h, torch.ones_like(x))
    assert not module.h.requires_grad
    assert set(module.state_dict()) == {"initial_h"}


def test_matrix_template_is_shared_but_live_storage_is_independent(device):
    module = tt.Module()
    template = torch.arange(6.).reshape(2, 3)
    module.define_state("matrix", (2, 3), initial=template)
    module.define_state("counter", (), dtype=torch.long)
    module.to(device=device, dtype=torch.float64)
    module.ensure_states(torch.zeros(2, 4, 8, device=device, dtype=torch.float64))
    module.matrix[0, 0].fill_(-1)
    torch.testing.assert_close(module.matrix[1, 0].cpu(), template.double())
    assert module.counter.dtype == torch.long and module.counter.shape == (2, 4)
    assert not list(module.parameters())
    module.reset_states()
    module.ensure_states(torch.zeros(8, device=device))
    torch.testing.assert_close(module.matrix.cpu(), template)


def test_custom_transform_and_cache_preserve_gradient_and_raw_parameter():
    model = tt.Module()
    weights = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
    transform = tt.transforms.Transform(lambda z: z.softmax(-1), torch.log)
    model.define_parameter("mixture", weights, transform=transform)
    torch.testing.assert_close(model.mixture, weights)
    model.mixture[:, 0].sum().backward()
    slope = weights[:, 0] * weights[:, 1]
    torch.testing.assert_close(model.raw_mixture.grad, torch.stack([slope, -slope], -1))
    raw = model.raw_mixture
    model.compile_parameters()
    torch.testing.assert_close(model.mixture, weights)
    model.decompile_parameters()
    assert model.raw_mixture is raw and raw.requires_grad


def test_checkpoint_restores_exact_logits_after_a_mixture_intervention():
    module = tt.Module()
    transform = tt.transforms.Transform(lambda logits: logits.softmax(-1), torch.log)
    uniform = torch.full((2, 4), 0.25)
    module.define_parameter("mixture", uniform, transform=transform)
    # Training can leave logits far from the particular inverse log(softmax(x)).
    with torch.no_grad():
        module.raw_mixture.copy_(torch.arange(8.).view(2, 4))
    saved = {k: v.clone() for k, v in module.state_dict().items()}
    expected = module.mixture.detach()
    module.set_parameter_value("mixture", uniform)
    module.compile_parameters()
    torch.testing.assert_close(module.mixture, uniform)
    module.load_state_dict(saved)
    torch.testing.assert_close(module.raw_mixture, saved["raw_mixture"], rtol=0, atol=0)
    torch.testing.assert_close(module.mixture, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [torch.ones(2, 1), torch.ones(1), torch.ones(4)])
def test_invalid_template_shape_rejected_at_declaration(bad):
    with pytest.raises(ValueError, match="initial shape"):
        tt.Module().define_state("mem", (2,), initial=bad)


def test_converting_compiled_weights_recomputes_at_the_new_precision():
    layer = _decay_layer(0.9)
    layer.compile_parameters()
    layer.double()
    cached = layer.beta
    layer.decompile_parameters()
    torch.testing.assert_close(cached, layer.beta, atol=0, rtol=0)


@pytest.mark.parametrize("forward", [lambda x: x[:1], lambda x: x / 0])
def test_malformed_transform_is_rejected_before_registration(forward):
    module = tt.Module()
    transform = tt.transforms.Transform(forward, lambda x: x)
    with pytest.raises(ValueError, match="Transform"):
        module.define_parameter("gain", torch.ones(4), transform=transform)
    assert not module.state_dict() and not hasattr(module, "gain")


def test_state_names_cannot_collide_with_parameter_caches_or_initial_values():
    module = tt.Module()
    module.define_parameter("gain", torch.ones(3))
    with pytest.raises(ValueError):
        module.define_state("_compiled_gain", (3,))
    module.define_state("initial_h", (3,))
    with pytest.raises(ValueError):
        module.define_state("h", (3,), learn_initial=True)
    assert not hasattr(module, "h")
    module.compile_parameters()
    assert not module.raw_gain.requires_grad


def test_finite_but_incorrect_inverse_does_not_silently_change_the_start():
    module = tt.Module()
    wrong_pair = tt.transforms.Transform(torch.sigmoid, torch.log)
    with pytest.raises(ValueError, match="initial value"):
        module.define_parameter("decay", torch.tensor(0.9), transform=wrong_pair)
    assert not module.state_dict()


@pytest.mark.parametrize("value", [torch.tensor(0.5), nn.Parameter(torch.tensor(0.5)), None])
def test_effective_parameter_assignment_cannot_shadow_weights(value):
    layer = _decay_layer(0.9)
    with pytest.raises(AttributeError, match="set_parameter_value"):
        layer.beta = value
    torch.testing.assert_close(layer.beta, torch.full((4,), 0.9))


def test_set_effective_value_preserves_parameter_optimizer_and_checkpoint(device):
    layer = _decay_layer(0.9).to(device)
    raw = layer.raw_beta
    optimizer = torch.optim.Adam(layer.parameters())
    layer.beta.sum().backward()
    optimizer.step()
    state = optimizer.state[raw]
    layer.set_parameter_value("beta", torch.full((4,), 0.5, dtype=torch.double))
    assert raw.grad is None and raw is layer.raw_beta and optimizer.state[raw] is state
    assert raw is optimizer.param_groups[0]["params"][0]
    torch.testing.assert_close(layer.beta, torch.full_like(raw, 0.5))
    layer.beta.sum().backward()
    torch.testing.assert_close(raw.grad, torch.full_like(raw, 0.25))
    loaded = _decay_layer(0.9).to(device)
    loaded.load_state_dict(layer.state_dict())
    torch.testing.assert_close(loaded.beta, layer.beta)


def test_parameter_intervention_rejects_invalid_or_cached_edits_atomically():
    layer = _decay_layer(0.9)
    before = layer.beta.detach()
    with pytest.raises(KeyError):
        layer.set_parameter_value("unknown", torch.zeros(4))
    for bad in (torch.ones(4), torch.full((4,), float("nan")), torch.full((1,), 0.5)):
        with pytest.raises(ValueError):
            layer.set_parameter_value("beta", bad)
    layer.compile_parameters()
    with pytest.raises(RuntimeError, match="Decompile"):
        layer.set_parameter_value("beta", torch.full((4,), 0.5))
    torch.testing.assert_close(layer.beta, before)
    layer.decompile_parameters()
    torch.testing.assert_close(layer.beta, before)


def test_cache_roundtrip_restores_freeze_from_an_ordinary_parent():
    parent = nn.Sequential(nn.Linear(4, 4), tt.snn.LIF(4))
    parent.requires_grad_(False)
    cell = parent[1]
    cell.compile_parameters()
    cell.compile_parameters()
    cell.decompile_parameters()
    assert not any(p.requires_grad for p in parent.parameters())
    cell.raw_beta.requires_grad_(True)
    cell.compile_parameters()
    cell.compile_parameters()
    cell.set_parameter_learnable("threshold", True)
    parent.load_state_dict(parent.state_dict())
    assert cell.raw_beta.requires_grad and cell.raw_threshold.requires_grad


@pytest.mark.parametrize("forward", [torch.Tensor.detach, lambda x: x.detach().requires_grad_()])
def test_detached_transform_rejected_even_if_it_recovers_the_value(forward):
    layer = tt.Module()
    with pytest.raises(ValueError, match="differentiable"):
        layer.define_parameter("gain", torch.ones(2),
                               transform=tt.transforms.Transform(forward, lambda x: x))
    assert not layer.state_dict()


def test_stationary_point_is_still_connected_to_the_raw_parameter():
    layer = tt.Module()
    with torch.no_grad():
        layer.define_parameter("gain", torch.zeros(2),
                               transform=tt.transforms.Transform(torch.square, torch.sqrt))
    layer.gain.sum().backward()
    torch.testing.assert_close(layer.raw_gain.grad, torch.zeros(2))


def test_finite_reconstruction_with_a_singular_derivative_is_rejected():
    layer = tt.Module()
    # sqrt(square(0)) recovers zero, but the derivative of sqrt there is infinite.
    transform = tt.transforms.Transform(torch.sqrt, torch.square)
    with pytest.raises(ValueError, match="non-finite gradient"):
        layer.define_parameter("scale", torch.zeros(2), transform=transform)
    assert not layer.state_dict()
    layer.define_parameter("scale", torch.ones(2), transform=transform)
    with pytest.raises(ValueError, match="non-finite gradient"):
        layer.set_parameter_value("scale", torch.zeros(2))
    torch.testing.assert_close(layer.scale, torch.ones(2))


@pytest.mark.parametrize("allocate_first", [False, True])
def test_explicit_state_dtype_converts_even_after_reset(allocate_first):
    cell = tt.Module()
    cell.define_state("h", (2,), dtype=torch.float64)
    cell.define_state("counter", (), dtype=torch.long)
    x = torch.ones(3, 2, dtype=torch.float64)
    if allocate_first:
        cell.ensure_states(x)
    cell.float()
    for _ in range(2):
        cell.ensure_states(x)
        assert cell.h.dtype == torch.float32 and cell.counter.dtype == torch.long
        cell.reset_states()


def test_partial_restore_detects_batch_error_before_allocating_companion():
    cell = tt.snn.LIF(3)
    saved = {"event": torch.ones(4, 3)}
    cell.load_states(saved)
    with pytest.raises(ValueError, match="Reset"):
        cell(torch.ones(1, 3))
    torch.testing.assert_close(cell.save_states(), saved)


def test_intervention_rejects_underflow_before_mutating_weights_or_gradients():
    layer = tt.Module()
    layer.define_parameter("scale", torch.ones(2, dtype=torch.float32))
    layer.scale.sum().backward()
    with pytest.raises(ValueError, match="underflow"):
        layer.set_parameter_value("scale", torch.tensor([2., 1e-100], dtype=torch.float64))
    torch.testing.assert_close(layer.scale, torch.ones(2))
    torch.testing.assert_close(layer.raw_scale.grad, torch.ones(2))
    layer.set_parameter_value("scale", torch.tensor([2., 0.], dtype=torch.float64))
    torch.testing.assert_close(layer.scale, torch.tensor([2., 0.]))


def test_state_cannot_become_a_registered_parameter_or_module():
    layer = tt.Module()
    layer.define_state("h", (2,), learn_initial=True)
    for value in (layer.initial_h, nn.Parameter(torch.ones(2)), nn.Identity(), [1, 2]):
        with pytest.raises(TypeError, match="State"):
            layer.h = value
        assert layer.h is None
        assert set(layer.state_dict()) == {"initial_h"}
    layer.h = layer.initial_h.clone()
    layer.h.sum().backward()
    torch.testing.assert_close(layer.initial_h.grad, torch.ones(2))
    layer.reset_states()
    layer.ensure_states(torch.empty(3, 2))
    assert layer.h.shape == (3, 2)


@pytest.mark.parametrize("dtype,requested,factor", [
    (torch.float64, 1e-9, 0.0),
    (torch.float32, 1e-10, 0.0),
    (torch.bfloat16, 0.3, 1.05),
])
def test_inverse_cannot_erase_small_values_or_distort_low_precision(dtype, requested, factor):
    transform = tt.transforms.Transform(lambda x: x, lambda x: x * factor)
    value = torch.tensor(requested, dtype=dtype)
    module = tt.Module()
    with pytest.raises(ValueError, match="initial value"):
        module.define_parameter("scale", value, transform=transform)
    assert not module.state_dict()


@pytest.mark.parametrize("change_forward", [True, False])
def test_custom_mapping_preserves_dtype_at_declaration_and_intervention(change_forward):
    def cast(x):
        return x.double() if (x > 1).any() else x

    def identity(x):
        return x

    mapping = tt.transforms.Transform(cast, identity) if change_forward else tt.transforms.Transform(identity, cast)
    layer = tt.Module()
    with pytest.raises(ValueError, match="dtype"):
        layer.define_parameter("scale", torch.tensor(2.), transform=mapping)
    layer.define_parameter("scale", torch.tensor(1.), transform=mapping)
    with pytest.raises(ValueError, match="dtype"):
        layer.set_parameter_value("scale", torch.tensor(2.))
    torch.testing.assert_close(layer.scale, torch.tensor(1.))


@pytest.mark.parametrize("learnable", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_shared_parameter_keeps_its_flag_until_the_last_cache_is_removed(learnable, reverse):
    root = tt.Module()
    root.a, root.b = _decay_layer(0.7, learnable), _decay_layer(0.9)
    raw = root.b.raw_beta = root.a.raw_beta
    optimizer = torch.optim.SGD(root.parameters(), lr=0.1)
    root.compile_parameters()
    root.compile_parameters()
    first, last = (root.b, root.a) if reverse else (root.a, root.b)
    first.decompile_parameter("beta")
    assert not raw.requires_grad
    with pytest.raises(RuntimeError, match="Decompile"):
        first.set_parameter_value("beta", torch.full((4,), 0.2))
    last.decompile_parameters()
    assert raw.requires_grad is learnable
    assert raw is root.a.raw_beta is root.b.raw_beta is optimizer.param_groups[0]["params"][0]
    if learnable:
        (root.a.beta + root.b.beta).sum().backward()
        torch.testing.assert_close(raw.grad, torch.full_like(raw, 2 * 0.7 * 0.3))


def test_tied_weight_edit_and_child_load_invalidate_all_affected_caches():
    root = tt.Module()
    root.a, root.b = _decay_layer(0.7), _decay_layer(0.9)
    root.b.raw_beta = root.a.raw_beta
    root.a.compile_parameters()
    root.b.set_parameter_learnable("beta", False)
    root.b.compile_parameters()
    copy = deepcopy(root)
    copy.b.set_parameter_learnable("beta", True)
    copy.decompile_parameters()
    assert copy.a.raw_beta is copy.b.raw_beta and copy.a.raw_beta.requires_grad
    assert not root.a.raw_beta.requires_grad
    root.a.load_state_dict(_decay_layer(0.25).state_dict())
    assert not list(root.buffers())
    assert not root.a.raw_beta.requires_grad
    torch.testing.assert_close(root.b.beta, torch.full((4,), 0.25))
    torch.testing.assert_close(copy.b.beta, torch.full((4,), 0.7))


def test_two_aliases_on_one_module_cache_their_own_transforms():
    layer = tt.Module()
    layer.define_parameter("positive", torch.ones(2), transform=tt.transforms.positive)
    layer.define_parameter("probability", torch.full((2,), 0.5), transform=tt.transforms.unit_interval)
    layer.raw_positive = layer.raw_probability
    layer.compile_parameters()
    torch.testing.assert_close(layer.probability, torch.full((2,), 0.5))
    torch.testing.assert_close(layer.positive, torch.full((2,), 2.).log())
    layer.decompile_parameters()
    assert layer.raw_positive.requires_grad


def test_discarding_a_compiled_branch_releases_its_shared_parameter():
    survivor, transient = _decay_layer(0.7), _decay_layer(0.9)
    transient.raw_beta = survivor.raw_beta
    transient.compile_parameters()
    assert not survivor.raw_beta.requires_grad
    with pytest.raises(RuntimeError, match="Decompile"):
        transient.raw_beta = nn.Parameter(torch.ones(4))
    del transient
    gc.collect()
    assert survivor.raw_beta.requires_grad
    survivor.set_parameter_value("beta", torch.full((4,), 0.6))


def test_cache_can_be_moved_before_decompiling(device):
    layer = _decay_layer(0.7)
    layer.compile_parameters()
    layer.to(device=device, dtype=torch.float64)
    assert not layer.raw_beta.requires_grad
    layer.decompile_parameters()
    layer.beta.sum().backward()
    assert layer.raw_beta.grad is not None
