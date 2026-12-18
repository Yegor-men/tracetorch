"""Feature-wise temporal updates. Time advances once per call."""
import torch

from .. import transforms
from ..core import Module
from . import spike_fn as firing


def _value(width, value, rank):
    if type(rank) is not int or rank not in (0, 1):
        raise ValueError("rank must be 0 (shared) or 1 (per feature)")
    if isinstance(value, torch.Tensor):
        if value.shape not in ((), (width,)):
            raise ValueError(f"Expected a scalar or a vector of length {width}")
        return value
    return torch.full((width,) if rank else (), float(value))


class LI(Module):
    """Leaky integrator. Multiply the previous membrane by beta and add x.

    Inputs and outputs have shape [..., num_features]. Each leading position
    has independent memory. A numeric beta uses beta_rank=1 for separate
    decays or 0 for one shared decay. A floating tensor specifies its own
    shape. Decays must lie strictly between zero and one.
    """

    def __init__(self, num_features: int, beta=0.9, *, beta_rank=1, learn_beta=True):
        super().__init__()
        if type(num_features) is not int or num_features <= 0:
            raise ValueError("num_features must be a positive integer")
        self.num_features = num_features
        self.define_state("mem", (num_features,))
        self.define_parameter("beta", _value(num_features, beta, beta_rank),
                              learn_beta, transform=transforms.unit_interval)

    def forward(self, x):
        self.ensure_states(x, features=self.num_features)
        self.mem = self.beta * self.mem + x
        # A downstream in-place activation must not rewrite the next step's memory.
        return self.mem.clone()

    def extra_repr(self):
        return (f"num_features={self.num_features}, beta_rank={self.raw_beta.ndim}, "
                f"learn_beta={self._learnable('beta')}")


class EMA(LI):
    """Exponential moving average with input gain 1 - beta.

    Initialization and shapes follow LI. For constant input and fixed decay,
    the trace approaches that input. This filters activations across time.
    """

    def forward(self, x):
        self.ensure_states(x, features=self.num_features)
        beta = self.beta
        self.mem = beta * self.mem + (1 - beta) * x
        return self.mem.clone()


class LIF(LI):
    """Leaky integrate-and-fire neuron with delayed subtractive reset.

    Subtract the previous event times threshold, decay the remainder, then
    add the input. Save and return the same event obtained by applying spike_fn
    to the new membrane minus the positive threshold. The default fires at
    equality with the effective threshold. Its floating-point representation
    may differ slightly from the requested value. Gradients follow the reset
    path too. Threshold shape and learnability follow the conventions of LI's beta.
    """

    def __init__(self, num_features: int, beta=0.9, threshold=1.0, *,
                 beta_rank=1, threshold_rank=1, learn_beta=True, learn_threshold=True,
                 spike_fn=firing.deterministic):
        super().__init__(num_features, beta, beta_rank=beta_rank, learn_beta=learn_beta)
        if not callable(spike_fn):
            raise TypeError("spike_fn must be callable")
        self.define_state("event", (num_features,))
        self.define_parameter("threshold", _value(num_features, threshold, threshold_rank),
                              learn_threshold, transform=transforms.positive)
        self.spike_fn = spike_fn

    def forward(self, x):
        self.ensure_states(x, features=self.num_features)
        threshold = self.threshold
        membrane = self.beta * (self.mem - threshold * self.event) + x
        event = self.spike_fn(membrane - threshold)
        if not isinstance(event, torch.Tensor) or event.shape != membrane.shape:
            raise ValueError("spike_fn must return a tensor with the same shape as its input")
        self.mem, self.event = membrane, event
        return event.clone()

    def extra_repr(self):
        firing_name = getattr(self.spike_fn, "__name__", type(self.spike_fn).__name__)
        return (f"{super().extra_repr()}, threshold_rank={self.raw_threshold.ndim}, "
                f"learn_threshold={self._learnable('threshold')}, spike_fn={firing_name}")
