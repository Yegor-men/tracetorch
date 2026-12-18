"""CPU experiments with recurrent cells. No training data required."""

import torch
from torch import nn

import tracetorch as tt


class StatefulGRU(tt.Module):
    """Wrap a PyTorch GRUCell for one batch of vectors per call."""

    def __init__(self, inputs, width):
        super().__init__()
        self.cell = nn.GRUCell(inputs, width)
        self.define_state("h", (width,))

    def forward(self, x):
        self.ensure_states(x, features=self.cell.input_size)
        self.h = self.cell(x, self.h)
        return self.h.clone()


class ManualGRU(tt.Module):
    """A bias-free GRU with a choice of where to apply the reset gate."""

    def __init__(self, inputs, width, *, reset_first=False):
        super().__init__()
        self.input = nn.Linear(inputs, 3 * width, bias=False)
        self.hidden = nn.Linear(width, 3 * width, bias=False)
        self.reset_first = reset_first
        self.define_state("h", (width,))

    def forward(self, x):
        self.ensure_states(x, features=self.input.in_features)
        xr, xz, xn = self.input(x).chunk(3, dim=-1)
        hr, hz, hn = self.hidden(self.h).chunk(3, dim=-1)
        reset = torch.sigmoid(xr + hr)
        update = torch.sigmoid(xz + hz)
        if self.reset_first:
            candidate_weight = self.hidden.weight.chunk(3, dim=0)[2]
            recurrent = nn.functional.linear(reset * self.h, candidate_weight)
        else:
            recurrent = reset * hn
        candidate = torch.tanh(xn + recurrent)
        self.h = (1 - update) * candidate + update * self.h
        return self.h.clone()


def compare_gru(sequence):
    native = nn.GRUCell(2, 4, bias=False).double()
    manual = ManualGRU(2, 4).double()
    with torch.no_grad():
        manual.input.weight.copy_(native.weight_ih)
        manual.hidden.weight.copy_(native.weight_hh)

    x = sequence.double().requires_grad_()
    expected = []
    h = None
    for step in x:
        h = native(step, h)
        expected.append(h)
    expected = torch.stack(expected)
    actual = torch.stack([manual(step) for step in x])
    torch.testing.assert_close(actual, expected)

    # A loss on the last vector tests paths through the earlier steps.
    reference = torch.autograd.grad(expected[-1].square().sum(), (x, *native.parameters()))
    gradients = torch.autograd.grad(actual[-1].square().sum(), (x, *manual.parameters()))
    torch.testing.assert_close(gradients, reference)

    manual.reset_states()
    manual.reset_first = True
    with torch.no_grad():
        variant = torch.stack([manual(step) for step in x])
    torch.testing.assert_close(variant[0], expected[0])
    return expected.detach(), variant


class GatedCell(tt.Module):
    """Interpolate between a learned proposal and the previous hidden value."""

    def __init__(self, inputs, width):
        super().__init__()
        self.inputs = inputs
        self.projection = nn.Linear(inputs + width, 2 * width)
        self.define_state("h", (width,), learn_initial=True)

    def forward(self, x):
        self.ensure_states(x, features=self.inputs)
        joined = torch.cat((x, self.h), dim=-1)
        gate, proposal = self.projection(joined).chunk(2, dim=-1)
        self.h = torch.lerp(self.h, proposal.tanh(), gate.sigmoid())
        return self.h.clone()


class DualTrace(tt.Module):
    """Experimental signed memory with a separate retention factor for each sign."""

    def __init__(self, features, positive, negative):
        super().__init__()
        self.features = features
        self.define_state("pos", (features,))
        self.define_state("neg", (features,))
        self.define_parameter("p", torch.tensor(positive), transform=tt.transforms.unit_interval)
        self.define_parameter("n", torch.tensor(negative), transform=tt.transforms.unit_interval)

    def forward(self, x):
        self.ensure_states(x, features=self.features)
        # At zero the two paths each receive half the input gradient.
        pos = 0.5 * x + 0.5 * x.abs()
        self.pos = self.p * self.pos + pos
        self.neg = self.n * self.neg + (x - pos)
        return self.pos + self.neg


def pulse_train():
    x = torch.zeros(32, 1)
    x[[1, 9, 17, 25]] = 1
    x[[5, 13, 21, 29]] = -1
    return x


def main():
    torch.manual_seed(0)
    sequence = torch.randn(8, 3, 2)
    wrapper = StatefulGRU(2, 4)
    builtin = tt.rnn.GRU(2, 4)
    builtin.load_state_dict(wrapper.state_dict())
    for x in sequence:
        torch.testing.assert_close(wrapper(x), builtin(x))
    print("GRU outputs agree at every timestep.")

    expected, variant = compare_gru(sequence)
    print("Manual GRU matches native outputs and gradients.")
    print("Largest change from moving reset:", (variant - expected).abs().max().item())

    network = tt.Module()
    network.cells = nn.Sequential(GatedCell(2, 4), tt.snn.LI(4))
    for x in sequence[:4]:
        network.cells(x)
    snapshot = network.save_states()
    expected = torch.stack([network.cells(x) for x in sequence[4:]])
    expected[-1].sum().backward()
    print("Gradient norm at the learned start:", network.cells[0].initial_h.grad.norm().item())
    network.reset_states()
    network.load_states(snapshot)
    torch.testing.assert_close(expected, torch.stack([network.cells(x) for x in sequence[4:]]))
    print("Resumed both memories:", list(snapshot))

    # Only the middle stream starts a new sequence at the next input.
    finished = torch.tensor([False, True, False])
    with torch.no_grad():
        network.reset_states()
        fresh = network.cells(sequence[4])
        network.load_states(snapshot)
        network.reset_states(mask=finished)
        mixed = network.cells(sequence[4])
    torch.testing.assert_close(mixed[finished], fresh[finished])
    torch.testing.assert_close(mixed[~finished], expected[0, ~finished])
    print("Restarted the middle stream and continued both neighbors.")

    pulses = pulse_train().requires_grad_()
    baseline = tt.snn.LI(1, beta=0.8)
    equal = DualTrace(1, 0.8, 0.8)
    varied = DualTrace(1, 0.95, 0.5)
    reference = torch.stack([baseline(x) for x in pulses])
    combined = torch.stack([equal(x) for x in pulses])
    torch.testing.assert_close(reference, combined)
    torch.testing.assert_close(torch.autograd.grad(reference.sum(), pulses)[0],
                               torch.autograd.grad(combined.sum(), pulses)[0])
    print("Matched LI values and input gradients, including at zero.")
    for x in pulses:
        final = varied(x)
    print(f"Final signed traces: {varied.pos.item():.3f} and {varied.neg.item():.3f}, sum {final.item():.3f}")


if __name__ == "__main__":
    main()
