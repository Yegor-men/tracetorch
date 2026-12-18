from typing import Dict, NamedTuple, Optional, Tuple, Union
from weakref import ref

import torch
from torch import nn

from ..transforms import Transform


class _Freeze:
    """One trainability decision per raw parameter, one cache per transformation."""

    def __init__(self, learnable):
        self.learnable = learnable
        self.owners = {}

    def attach(self, raw, module, name):
        key = (id(module), name)
        weight = ref(raw)

        def release_deleted_owner(_):
            # An uncompiled sibling may outlive the last compiled layer.
            parameter = weight()
            if parameter is not None:
                parameter._tracetorch_freeze.release(parameter, key)

        self.owners[key] = ref(module, release_deleted_owner)
        raw._tracetorch_freeze = self

    def release(self, raw, key):
        del self.owners[key]
        if not self.owners:
            raw.requires_grad_(self.learnable)
            del raw._tracetorch_freeze

    def __getstate__(self):
        # Module.__setstate__ reconnects aliases in a copied model.
        return {"learnable": self.learnable}

    def __setstate__(self, state):
        self.__init__(state["learnable"])


class _StateSpec(NamedTuple):
    shape: Tuple[int, ...]
    dim: Optional[int]
    initial: Union[float, str]  # A scalar fill value or a registered template name.
    dtype: Optional[torch.dtype]


class Module(nn.Module):
    """One timestep of a stateful layer, a composite block or a complete model.

    Reset, detach, save, load and parameter caching include the receiver and
    all registered traceTorch descendants. Ordinary PyTorch containers are
    traversed without calling any traceTorch operations on them.

    States are ordinary tensor attributes, separate from PyTorch weight
    checkpoints. Each state declares its own trailing shape and input slice.
    Parameters retain their raw nn.Parameter throughout compilation.
    """

    def __init__(self):
        super().__init__()
        self._states: Dict[str, _StateSpec] = {}
        self._dynamic_params = {}
        self._frozen = {}

    def __setstate__(self, state):
        super().__setstate__(state)
        for name, freeze in self._frozen.items():
            freeze.attach(getattr(self, f"raw_{name}"), self, name)

    def __setattr__(self, name, value):
        if name in self.__dict__.get("_dynamic_params", {}):
            raise AttributeError(f"{name!r} is read-only. Use set_parameter_value({name!r}, value).")
        if name.startswith("raw_") and name[4:] in self.__dict__.get("_frozen", {}):
            raise RuntimeError(f"Decompile {name[4:]!r} before replacing its raw parameter")
        if name in self.__dict__.get("_states", {}):
            if isinstance(value, nn.Parameter):
                raise TypeError(f"State {name!r} cannot be a Parameter. Use ensure_state or "
                                "assign parameter.clone() to retain its gradient.")
            if value is not None and not isinstance(value, torch.Tensor):
                raise TypeError(f"State {name!r} must be a tensor or None")
            # nn.Module would register a torch.nn.Buffer assigned to a state.
            object.__setattr__(self, name, value)
            return
        super().__setattr__(name, value)

    def _apply(self, fn, *args, **kwargs):
        # Include plain state attributes in PyTorch device/dtype conversions.
        # Forward optional arguments to support both old and new PyTorch versions.
        previous = {name: getattr(self, f"raw_{name}") for name in self._frozen}
        super()._apply(fn, *args, **kwargs)
        for name, spec in self._states.items():
            # A dtype conversion should also apply to the next allocation,
            # even if there is no current batch.
            if spec.dtype is not None:
                converted = fn(torch.empty(0, dtype=spec.dtype))
                self._states[name] = spec._replace(dtype=converted.dtype)
            state = getattr(self, name)
            if state is not None:
                setattr(self, name, fn(state))
        # Casting a previously rounded cache can disagree with transforming
        # the converted raw weight, especially when increasing precision.
        with torch.no_grad():
            for name, old in previous.items():
                raw = getattr(self, f"raw_{name}")
                if raw is not old:
                    # PyTorch can replace a Parameter when crossing devices.
                    freeze = self._frozen[name]
                    freeze.release(old, (id(self), name))
                    self._frozen[name] = _Freeze(freeze.learnable)
                    self._frozen[name].attach(raw, self, name)
                self._buffers[f"_compiled_{name}"] = self._activated(name).detach().clone()
        return self

    def _name_in_use(self, name):
        return (not isinstance(name, str) or not name or "." in name or hasattr(self, name)
                or (name.startswith("_compiled_") and name[len("_compiled_"):] in self._dynamic_params))

    def define_parameter(
            self,
            name: str,
            value: torch.Tensor,
            learnable: bool = True,
            *, transform: Optional[Transform] = None,
    ) -> None:
        """Define a raw parameter and its optional runtime transformation.

        Pass a floating tensor in effective units. A transform maps the initial
        value to raw space with its inverse and maps it back on each access.
        self.raw_<name> is always an nn.Parameter; self.<name> returns its
        activated value, or a detached cache while compiled.
        Only the raw parameter is included in state_dict().
        """
        if (self._name_in_use(name) or self._name_in_use(f"raw_{name}")
                or self._name_in_use(f"_compiled_{name}")):
            raise ValueError(f"Parameter name is invalid or already in use: {name!r}")
        if transform is not None and not isinstance(transform, Transform):
            raise TypeError("Use a tracetorch.transforms.Transform for transform")
        raw = self._raw_value(name, value, transform)
        self.register_parameter(f"raw_{name}", nn.Parameter(raw, requires_grad=learnable))
        self._dynamic_params[name] = transform

    @staticmethod
    def _raw_value(name, value, transform):
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError("Expected a floating-point tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite initial parameter {name!r}")
        if transform is None:
            return value.detach().clone()
        with torch.no_grad():
            raw = transform.inverse(value.detach().clone())
            if not isinstance(raw, torch.Tensor) or not raw.is_floating_point():
                raise TypeError("The inverse must return a floating-point tensor")
            if raw.dtype != value.dtype or raw.device != value.device:
                raise ValueError("The inverse must preserve dtype and device")
            if not torch.isfinite(raw).all():
                raise ValueError(f"Non-finite raw parameter {name!r}")
        # Validate connectivity once, outside the timestep loop. A zero
        # derivative at the starting point is different from a detached graph.
        with torch.inference_mode(False), torch.enable_grad():
            probe = raw.detach().clone().requires_grad_()
            effective = transform(probe)
            if not isinstance(effective, torch.Tensor) or not effective.is_floating_point():
                raise TypeError("The forward transform must return a floating-point tensor")
            if effective.dtype != value.dtype or effective.device != value.device:
                raise ValueError("The forward transform must preserve dtype and device")
            if effective.shape != value.shape or not torch.isfinite(effective).all():
                raise ValueError(f"Transform for {name!r} must recover the initial shape and finite values")
            # An absolute tolerance would let an inverse erase small values.
            # Bound the relative allowance for the lower precision formats.
            eps = torch.finfo(value.dtype).eps
            rtol = 4 * eps if value.dtype in (torch.float16, torch.bfloat16) else 32 * eps
            if not torch.allclose(effective.detach(), value, rtol=rtol, atol=0):
                raise ValueError(f"Transform for {name!r} did not recover the requested initial value")
            gradient = None
            if effective.requires_grad:
                gradient, = torch.autograd.grad(effective.sum(), probe, allow_unused=True)
            if gradient is None:
                raise ValueError(f"Transform for {name!r} must be differentiable with respect to its input")
            if not torch.isfinite(gradient).all():
                raise ValueError(f"Transform for {name!r} produced a non-finite gradient at initialization")
        return raw.detach().clone()

    def set_parameter_value(self, name: str, value: torch.Tensor) -> None:
        """Replace an effective value without replacing the optimizer's parameter.

        Supply a floating tensor of the exact effective shape. The existing
        raw dtype and device are preserved. Decompile before editing. Neither
        stream memory nor optimizer moments are reset by this operation.
        """
        transform = self._dynamic_params[name]
        raw = getattr(self, f"raw_{name}")
        if hasattr(raw, "_tracetorch_freeze"):
            raise RuntimeError(f"Decompile {name!r} before changing its value")
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError("Expected a floating-point tensor")
        with torch.no_grad():
            current = getattr(self, name)
            if value.shape != current.shape:
                raise ValueError(f"Expected shape {tuple(current.shape)}, got {tuple(value.shape)}")
            converted = value.to(current)
            if value.dtype != converted.dtype and ((value != 0) & (converted.to(value) == 0)).any():
                raise ValueError(f"Parameter {name!r} would underflow to zero in {current.dtype}")
            replacement = self._raw_value(name, converted, transform)
            if replacement.shape != raw.shape or replacement.dtype != raw.dtype:
                raise ValueError("The inverse changed raw shape or dtype")
            raw.copy_(replacement)
            raw.grad = None

    def _activated(self, name):
        raw = super().__getattr__(f"raw_{name}")
        transform = self._dynamic_params[name]
        return raw if transform is None else transform(raw)

    def __getattr__(self, name: str):
        dynamic_params = self.__dict__.get("_dynamic_params", {})
        if name in dynamic_params:
            cache_name = f"_compiled_{name}"
            if cache_name in self._buffers:
                return self._buffers[cache_name]
            return self._activated(name)
        return super().__getattr__(name)

    def _learnable(self, name):
        raw = getattr(self, f"raw_{name}")
        freeze = getattr(raw, "_tracetorch_freeze", None)
        return freeze.learnable if freeze is not None else raw.requires_grad

    def set_parameter_learnable(self, name: str, learnable: bool) -> None:
        """Change trainability, deferring a change until decompilation if cached."""
        if name not in self._dynamic_params:
            raise KeyError(name)
        if not isinstance(learnable, bool):
            raise TypeError("learnable must be a bool")
        raw = getattr(self, f"raw_{name}")
        freeze = getattr(raw, "_tracetorch_freeze", None)
        if freeze is not None:
            freeze.learnable = learnable
            return
        raw.requires_grad_(learnable)
        if not learnable:
            raw.grad = None

    def define_state(
            self,
            name: str,
            shape: Tuple[int, ...],
            dim: Optional[int] = -1,
            *,
            initial: Union[float, torch.Tensor] = 0.0,
            learn_initial: bool = False,
            dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Declare a state, initially None, with its own allocation rule.

        Allocation uses reference.shape[:dim] + shape. Negative dim drops
        trailing reference dimensions; None drops none and appends shape to
        the full reference shape. Zero and positive indices are rejected.
        An empty shape is allowed. A scalar fills the shape. A tensor template
        must have exactly the declared shape. Fixed tensor templates are buffers.
        With learn_initial=True, initial_<name> is a trainable parameter shared
        by all instances. Live states are separate from these templates.
        Unless dtype is explicit, allocation follows the reference tensor.
        Module conversions also update explicit allocation dtypes.
        """
        if self._name_in_use(name):
            raise ValueError(f"State name is invalid or already in use: {name!r}")
        if not isinstance(shape, tuple) or any(
                not isinstance(size, int) or isinstance(size, bool) or size < 0
                for size in shape):
            raise ValueError("shape must be a tuple of nonnegative integers")
        if dim is not None and (not isinstance(dim, int) or isinstance(dim, bool) or dim >= 0):
            raise ValueError("dim must be a negative integer or None")
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        if not isinstance(initial, (float, int, torch.Tensor)):
            raise TypeError("initial must be a number or tensor")
        if isinstance(initial, torch.Tensor) and tuple(initial.shape) != shape:
            raise ValueError(f"Expected initial shape {shape}, got {initial.shape}")
        if learn_initial or isinstance(initial, torch.Tensor):
            key = f"initial_{name}"
            if self._name_in_use(key):
                raise ValueError(f"Initial state name already in use: {key!r}")
            template = (initial.detach().clone().to(dtype=dtype) if isinstance(initial, torch.Tensor)
                        else torch.full(shape, float(initial), dtype=dtype))
            if learn_initial:
                if not template.is_floating_point():
                    raise TypeError("Learned initial states must be floating point")
                self.register_parameter(key, nn.Parameter(template))
            else:
                self.register_buffer(key, template)
            initial = key
        self._states[name] = _StateSpec(shape, dim, initial, dtype)
        setattr(self, name, None)

    def detach_state(self, state_name: str) -> None:
        """Cut history, making inference tensors safe for subsequent training."""
        if state_name not in self._states:
            raise KeyError(state_name)
        state = getattr(self, state_name)
        if state is not None:
            # detach alone would leave an inference tensor unusable by backward.
            if torch.is_inference(state):
                with torch.inference_mode(False):
                    state = state.clone()
            setattr(self, state_name, state.detach())

    def detach_states(self) -> None:
        """Detach all states."""
        for _, module, name in self._state_slots():
            module.detach_state(name)

    def reset_state(self, state_name: str, *, mask: Optional[torch.Tensor] = None) -> None:
        """Forget one local state, optionally for selected batch members only."""
        if state_name not in self._states:
            raise KeyError(state_name)
        if mask is None:
            setattr(self, state_name, None)
        else:
            self._reset_selected([(state_name, self, state_name)], mask)

    def reset_states(self, *, mask: Optional[torch.Tensor] = None) -> None:
        """Forget all registered states or restart selected batch members.

        Without a mask, discard memory for lazy initialization on the next call.
        A Boolean vector selects rows of the first batch axis. Selected rows
        restart from the declared initial values, including learned templates.
        Other rows keep their values and gradient paths. Missing states stay
        uninitialized. All live states must have a matching leading batch axis.
        """
        if mask is not None:
            self._reset_selected(self._state_slots(), mask)
            return
        for _, module, name in self._state_slots():
            module.reset_state(name)

    @staticmethod
    def _reset_selected(slots, mask):
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("mask must be a Boolean tensor")
        if mask.ndim != 1:
            raise ValueError("mask must be a one-dimensional batch vector")
        # Own the mask used by backward. The caller may reuse it on the next step.
        selected = mask.clone()
        count = selected.count_nonzero().item()
        replacements = []
        for path, module, name in slots:
            live = getattr(module, name)
            if live is None:
                continue
            spec = module._states[name]
            if live.ndim <= len(spec.shape) or live.shape[0] != len(selected):
                raise ValueError(f"State {path!r} needs a batch axis matching mask length {len(selected)}")
            if not count:
                continue
            start = module._initial_value(spec, live, live.dtype)
            if count == len(selected):
                updated = start.expand_as(live).clone()
            else:
                rows = selected.to(live.device).reshape((-1,) + (1,) * (live.ndim - 1))
                updated = torch.where(rows, start, live)
            replacements.append((module, name, updated))
        # A bad mask for a later child must not restart the earlier streams.
        for module, name, updated in replacements:
            setattr(module, name, updated)

    def _initial_value(self, spec, reference, dtype):
        if isinstance(spec.initial, str):
            template = getattr(self, spec.initial)
            if isinstance(template, nn.Parameter) and not dtype.is_floating_point:
                raise TypeError("Use a floating reference or dtype for a learned initial state")
            return template.to(device=reference.device, dtype=dtype)
        return reference.new_full((), spec.initial, dtype=dtype)

    def ensure_state(self, name: str, reference: torch.Tensor) -> None:
        """Initialize one local state if absent. Reject changed instance shapes."""
        spec = self._states[name]
        trailing, dim, _, dtype = spec
        if dim is not None and -dim > reference.ndim:
            raise ValueError(f"State {name!r} cannot drop {-dim} axes from shape {reference.shape}")
        shape = reference.shape[:dim] + trailing
        live = getattr(self, name)
        if live is not None:
            if live.shape != shape:
                raise ValueError(f"State {name!r} has shape {tuple(live.shape)}, expected {tuple(shape)}. "
                                 "Reset states before starting a different batch.")
            return
        start = self._initial_value(spec, reference, dtype or reference.dtype)
        # Keep the gradient to the template, but never alias it or other instances.
        setattr(self, name, start.expand(shape).clone())

    def ensure_states(self, reference: torch.Tensor, *, features: Optional[int] = None) -> None:
        """Check input width if specified and initialize only this module's states.

        Each child receives its own reference when its forward method runs.
        """
        if features is not None and (not reference.ndim or reference.shape[-1] != features):
            raise ValueError(f"Expected {features} features on the final axis, got {tuple(reference.shape)}")
        # A sparse restore may have initialized only the last declared state.
        # Check all live shapes before allocating any missing companions.
        missing = []
        for name in self._states:
            if getattr(self, name) is None:
                missing.append(name)
            else:
                self.ensure_state(name, reference)
        for name in missing:
            self.ensure_state(name, reference)

    def _stateful_modules(self):
        for path, module in self.named_modules():
            if isinstance(module, Module):
                yield path, module

    def _state_slots(self):
        for path, module in self._stateful_modules():
            for name in module._states:
                yield f"{path}.{name}" if path else name, module, name

    def save_states(self) -> Dict[str, torch.Tensor]:
        """Return detached copies of initialized states, keyed by layer path.

        None states are omitted. The result can be saved with torch.save();
        neither raw weights nor compiled parameter buffers are included.
        """
        return {
            full_name: getattr(layer, name).detach().clone()
            for full_name, layer, name in self._state_slots()
            if getattr(layer, name) is not None
        }

    def load_states(self, states: Dict[str, torch.Tensor], strict: bool = True,
                    device=None, dtype=None) -> None:
        """Load a hidden-state checkpoint without modifying model parameters.

        Only supplied states are updated; an empty dictionary is valid. Strict
        mode rejects unknown state paths. With strict=False, those paths are
        ignored. Existing shapes and declared trailing shapes are checked.
        Loaded tensors are detached copies, so subsequent updates do not mutate
        the checkpoint dictionary. Device defaults to the live state, then the
        layer's parameters, buffers or saved tensor. Dtype defaults to the saved dtype;
        an explicit dtype converts every supplied state. Validation and copying
        finish before any live states are replaced.
        """
        slots = list(self._state_slots())
        expected = {full_name for full_name, _, _ in slots}
        if strict:
            extra = states.keys() - expected
            if extra:
                raise ValueError(f"Unknown state paths: extra={sorted(extra)}")

        # Validate everything before changing any state.
        restored = []
        for full_name, layer, name in slots:
            if full_name not in states:
                continue
            tensor = states[full_name]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"State {full_name!r} must be a torch.Tensor")
            shape = layer._states[name].shape
            if shape and tuple(tensor.shape[-len(shape):]) != shape:
                raise ValueError(f"Shape mismatch for {full_name}: expected trailing {shape}, got {tensor.shape}")
            current = getattr(layer, name)
            if current is not None and current.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {full_name}: expected {current.shape}, got {tensor.shape}")

            target_device = device
            if target_device is None and current is not None:
                target_device = current.device
            if target_device is None:
                parameter = next(layer.parameters(), None)
                buffer = next(layer.buffers(), None)
                target_device = (parameter.device if parameter is not None else
                                 buffer.device if buffer is not None else tensor.device)
            copy = tensor.detach().to(device=target_device, dtype=dtype).clone()
            restored.append((layer, name, copy))

        for layer, name, tensor in restored:
            setattr(layer, name, tensor)

    def compile_parameter(self, name: str) -> None:
        """Cache an activated parameter for inference and freeze its raw value.

        The cache is a nonpersistent buffer. Raw parameter identity and intended
        learnability are preserved. Repeated compilation is a no-op.
        Use set_parameter_learnable to change the flag while cached.
        Decompile before modifying weights or calling ``requires_grad_()`` again.
        """
        if name not in self._dynamic_params:
            raise KeyError(name)
        cache_name = f"_compiled_{name}"
        if cache_name in self._buffers:
            return
        with torch.no_grad():
            cache = getattr(self, name).detach().clone()
        self.register_buffer(cache_name, cache, persistent=False)
        raw = getattr(self, f"raw_{name}")
        freeze = getattr(raw, "_tracetorch_freeze", None)
        if freeze is None:
            freeze = _Freeze(raw.requires_grad)
        freeze.attach(raw, self, name)
        self._frozen[name] = freeze
        raw.requires_grad_(False)
        raw.grad = None

    def compile_parameters(self) -> None:
        """Compile every parameter defined through define_parameter."""
        for _, module in self._stateful_modules():
            for name in module._dynamic_params:
                module.compile_parameter(name)

    def decompile_parameter(self, name: str) -> None:
        """Delete a parameter cache and restore intended learnability."""
        if name not in self._dynamic_params:
            raise KeyError(name)
        cache_name = f"_compiled_{name}"
        if cache_name not in self._buffers:
            return
        delattr(self, cache_name)
        freeze = self._frozen.pop(name)
        freeze.release(getattr(self, f"raw_{name}"), (id(self), name))

    def decompile_parameters(self) -> None:
        """Decompile every parameter defined through define_parameter."""
        for _, module in self._stateful_modules():
            for name in module._dynamic_params:
                module.decompile_parameter(name)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Covers both layer.load_state_dict() and loading through a parent model.
        # A cache computed from the old weights must never survive a weight load.
        for name in self._dynamic_params:
            raw = getattr(self, f"raw_{name}")
            freeze = getattr(raw, "_tracetorch_freeze", None)
            if freeze is not None:
                # Loading just one child also changes weights tied to its siblings.
                for (_, alias), reference in list(freeze.owners.items()):
                    owner = reference()
                    if owner is not None:
                        owner.decompile_parameter(alias)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def extra_repr(self):
        states = [f"{name}={spec.shape}" for name, spec in self._states.items()]
        return ", ".join(states)
