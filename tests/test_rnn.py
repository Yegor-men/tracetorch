"""Compare independent stream lanes and their gradients with native PyTorch cells."""

import pytest
import torch
from torch import nn

import tracetorch as tt


@pytest.mark.parametrize("wrapper,reference", [
    (tt.rnn.RNN, nn.RNNCell), (tt.rnn.GRU, nn.GRUCell), (tt.rnn.LSTM, nn.LSTMCell),
])
@pytest.mark.parametrize("leading", [(), (1,), (3,), (2, 3)])
@pytest.mark.parametrize("bias", [False, True])
def test_wrapper_matches_independent_cells_and_gradients(wrapper, reference, leading, bias, device):
    layer = wrapper(3, 4, bias=bias).to(device=device, dtype=torch.double)
    cell = reference(3, 4, bias=bias).to(device=device, dtype=torch.double)
    cell.load_state_dict(layer.cell.state_dict())
    sequence = torch.randn(4, *leading, 3, dtype=torch.double, device=device, requires_grad=True)
    inputs = sequence.detach().clone().requires_grad_()
    actual = torch.stack([layer(x) for x in sequence])

    # Independently step each position. No flattening across time is allowed.
    outputs = []
    for lane in inputs.reshape(4, -1, 3).unbind(1):
        state = None
        trajectory = []
        for x in lane:
            state = cell(x, state)
            trajectory.append(state[0] if reference is nn.LSTMCell else state)
        outputs.append(torch.stack(trajectory))
    expected = torch.stack(outputs, dim=1).reshape(4, *leading, 4)
    torch.testing.assert_close(actual, expected)
    actual[-1].sum().backward()
    expected[-1].sum().backward()
    torch.testing.assert_close(sequence.grad, inputs.grad)
    for param, original in zip(layer.parameters(), cell.parameters()):
        torch.testing.assert_close(param.grad, original.grad)
    snapshot = layer.save_states()
    assert set(snapshot) == ({"h", "c"} if wrapper is tt.rnn.LSTM else {"h"})
    next_output = layer(sequence[0])
    layer.reset_states()
    layer.load_states(snapshot)
    torch.testing.assert_close(layer(sequence[0]), next_output)


@pytest.mark.parametrize("cell", [tt.rnn.RNN, tt.rnn.GRU, tt.rnn.LSTM])
def test_mismatched_inputs_fail_before_a_cell_update(cell):
    module = cell(3, 4)
    with pytest.raises(ValueError, match="features"):
        module(torch.ones(2, 1))
    assert not module.save_states()
    module(torch.ones(2, 3))
    with pytest.raises(ValueError, match="Reset states"):
        module(torch.ones(1, 3))


@pytest.mark.parametrize("cell", [tt.rnn.RNN, tt.rnn.GRU, tt.rnn.LSTM])
@pytest.mark.parametrize("widths", [(0, 2), (3, 0), (3, False), (-1, 2)])
def test_recurrent_widths_are_positive_integers(cell, widths):
    with pytest.raises(ValueError, match="positive integers"):
        cell(*widths)
