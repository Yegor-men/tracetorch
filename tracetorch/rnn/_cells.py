"""Stateful, single-step adapters for PyTorch cells."""
from torch import nn

from ..core import Module


def _validate_widths(inputs, outputs):
    if any(type(size) is not int or size <= 0 for size in (inputs, outputs)):
        raise ValueError("in_features and out_features must be positive integers")


class _Cell(Module):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        self.define_state("h", (cell.hidden_size,))

    def forward(self, x):
        self.ensure_states(x, features=self.cell.input_size)
        # A PyTorch cell accepts one batch axis. Each leading position is
        # independent, so we can fold the axes together for just this call.
        inputs = x.reshape(-1, self.cell.input_size)
        previous = self.h.reshape(-1, self.cell.hidden_size)
        self.h = self.cell(inputs, previous).reshape_as(self.h)
        return self.h.clone()


class RNN(_Cell):
    """One RNNCell update. Return h with all leading dimensions preserved."""

    def __init__(self, in_features, out_features, *, bias=True, nonlinearity="tanh"):
        _validate_widths(in_features, out_features)
        super().__init__(nn.RNNCell(in_features, out_features, bias=bias, nonlinearity=nonlinearity))


class GRU(_Cell):
    """One GRUCell update using PyTorch's reset and update conventions."""

    def __init__(self, in_features, out_features, *, bias=True):
        _validate_widths(in_features, out_features)
        super().__init__(nn.GRUCell(in_features, out_features, bias=bias))


class LSTM(Module):
    """One LSTMCell update. Store h and c internally and return h."""

    def __init__(self, in_features, out_features, *, bias=True):
        super().__init__()
        _validate_widths(in_features, out_features)
        self.cell = nn.LSTMCell(in_features, out_features, bias=bias)
        self.define_state("h", (out_features,))
        self.define_state("c", (out_features,))

    def forward(self, x):
        self.ensure_states(x, features=self.cell.input_size)
        inputs = x.reshape(-1, self.cell.input_size)
        width = self.cell.hidden_size
        h, c = self.cell(inputs, (self.h.reshape(-1, width), self.c.reshape(-1, width)))
        self.h, self.c = h.reshape_as(self.h), c.reshape_as(self.c)
        return self.h.clone()
