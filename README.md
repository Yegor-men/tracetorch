![traceTorch Banner](https://raw.githubusercontent.com/Yegor-men/tracetorch/main/media/tracetorch_banner.png)

[![Documentation](https://img.shields.io/badge/Documentation-online-blue)](https://yegor-men.github.io/tracetorch/)
[![CI](https://github.com/Yegor-men/tracetorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yegor-men/tracetorch/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/tracetorch)](https://pypi.org/project/tracetorch/)
[![License](https://img.shields.io/badge/License-MIT-purple)](https://opensource.org/license/mit)

# traceTorch

traceTorch helps you build recurrent cells in PyTorch. Write the update for one timestep, declare the tensors
that need to survive the call, and decide in your training loop when to reset memory or stop gradients.

For example, suppose a GRU proposes a new feature vector at each step. We want to smooth each feature over
a different, learned timescale. The GRU keeps its own hidden vector and our module keeps the filtered output.

```python
import torch
import tracetorch as tt


class FilteredGRU(tt.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.gru = tt.rnn.GRU(inputs, width)
        self.define_state("trace", (width,), learn_initial=True)
        self.define_parameter("decay", torch.linspace(0.5, 0.99, width),
                              transform=tt.transforms.unit_interval)

    def forward(self, x):
        proposal = self.gru(x)
        self.ensure_states(proposal)
        self.trace = torch.lerp(proposal, self.trace, self.decay)
        return self.trace.clone()


model = FilteredGRU(16, 64)
sequence = torch.randn(49, 8, 16)
for x in sequence[:20]:
    model(x)
memory = model.save_states()
assert set(memory) == {"trace", "gru.h"}

model.detach_states()
for x in sequence[20:]:
    features = model(x)
model.reset_states()
```

The first call creates a separate trace for each of the eight streams from a shared learned start.
Returning a clone keeps the gradient path while protecting the next timestep from in-place edits to the output.
`detach_states()` keeps both memories and cuts their gradient history at step 20. `reset_states()` discards
them for the next batch. To replay the second part with the same weights, call `model.load_states(memory)`.

When only some streams finish, pass a Boolean vector to `model.reset_states(mask=finished)`.
Each `True` entry restarts that batch member from its declared initial values. Other streams retain
their memory and, with gradient recording enabled, their gradient history. The [recurrent cells tutorial](https://github.com/Yegor-men/tracetorch/blob/main/examples/recurrent_cells/tutorial.ipynb)
checks the result against independent fresh and uninterrupted runs.

A cell, a block and a full network can all inherit from `tt.Module`. State operations visit registered
traceTorch descendants once, including those inside ordinary PyTorch containers. The live tensors stay
out of `state_dict()`, which contains the model's weights and persistent buffers.

## Installation

These examples target traceTorch 1.0. Install the repository checkout to use the code and tutorials together.

```bash
git clone https://github.com/Yegor-men/tracetorch.git
cd tracetorch
pip install -e .
```

traceTorch 1.0 requires Python 3.9 or newer and PyTorch 2.0 or newer. PyTorch is its only direct runtime dependency. The
examples list their own dataset, plotting, progress bar and notebook packages, so you can install those when you choose
an example to work through.

The test suite covers ordinary PyTorch execution on CPU and CUDA. See the
[execution and compatibility notes](https://github.com/Yegor-men/tracetorch/blob/main/docs/source/installation/index.rst) before using advanced
execution modes such as graph compilation or activation checkpointing.

To reproduce an experiment with the published 1.0 release, install the exact version with `pip install tracetorch==1.0.0`.

## Quickstart

We'll start with a small model that remembers a random value through seven timesteps of silence, then reproduces it from
the final output. It needs no dataset download, and the complete training loop fits in one file:

```bash
python examples/quickstart/main.py
```

The [quickstart explanation](https://yegor-men.github.io/tracetorch/quickstart.html) follows
the [program](https://github.com/Yegor-men/tracetorch/blob/main/examples/quickstart/main.py) through model construction, state reset, the timestep loop and a weight
update. [Understanding traceTorch](https://yegor-men.github.io/tracetorch/introduction/index.html) then connects those
choices to the layer equations and the library's design.

## Examples and tutorials

The notebooks are exploratory lessons. They explain the input and equations, visualize neuron histories, try controlled
alternatives, then train a useful model. For the four training tasks, `main.py` runs the complete workflow with one progress bar per epoch, task
diagnostics and intermediate validation predictions or generated text.

| Task                                                        | When we calculate loss       | Notebook                                                       | Program                                          |
|-------------------------------------------------------------|------------------------------|----------------------------------------------------------------|--------------------------------------------------|
| Retaining 784 separately revealed MNIST pixels              | After the final pixel        | [tutorial.ipynb](https://github.com/Yegor-men/tracetorch/blob/main/examples/mnist/tutorial.ipynb)                | [main.py](https://github.com/Yegor-men/tracetorch/blob/main/examples/mnist/main.py)                |
| Rebuilding a GRU, designing a gate and splitting signed traces | Controlled input probes | [tutorial.ipynb](https://github.com/Yegor-men/tracetorch/blob/main/examples/recurrent_cells/tutorial.ipynb) | [main.py](https://github.com/Yegor-men/tracetorch/blob/main/examples/recurrent_cells/main.py) |
| Recognizing spoken digits with heterogeneous spiking memory | After the complete recording | [tutorial.ipynb](https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/tutorial.ipynb)                  | [main.py](https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/main.py)                  |
| Extending SHD with matrix-shaped neuron histories           | After the complete recording | [tutorial.ipynb](https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/tutorial.ipynb)        | [main.py](https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/main.py)        |
| Modeling bytes with residual temporal mixers and FFNs       | At every timestep            | [tutorial.ipynb](https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/tutorial.ipynb) | [main.py](https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/main.py) |

For example, install the MNIST requirements and run its complete program:

```bash
pip install -r examples/mnist/requirements.txt
python examples/mnist/main.py
```

Or run `jupyter lab` and open `examples/mnist/tutorial.ipynb` to investigate how the image builds up, how decay changes
retention, and what the classifier sees while learning. Each example's requirements cover its program and notebook.
Training programs select CUDA when available and `--device cpu` selects CPU execution.

The SHD notebooks compare LIF, filtered input, learned feedback, GRU and LSTM, then investigate one and four histories per feature. The
language notebook shows why projecting the previous event before prediction matters for online learning. It compares plain LIF and recurrent feedback with causal attention
while keeping the FFN and residual structure fixed. It also compares per-step detachment with retaining a complete
sequence's computation graph under a matched optimizer schedule. The training programs maintain averaged model
weights alongside the active weights and use validation loss to select the saved model.

All examples use `examples/data/`. Weights and unfinished-stream states are saved separately inside each example's
`checkpoints/` folder. [examples/README.md](https://github.com/Yegor-men/tracetorch/blob/main/examples/README.md) describes the entry points and saved files.

## Building blocks

- `tt.snn.LI` accumulates inputs with decay. `tt.snn.EMA` scales incoming values by one minus the decay,
  so a constant signal approaches its original magnitude.
- `tt.snn.LIF` adds firing and delayed subtractive reset. Choose deterministic, sampled, smooth or custom firing.
  Compose an EMA and LIF with `nn.Sequential` to filter input before firing.
- `tt.rnn.RNN`, `tt.rnn.GRU` and `tt.rnn.LSTM` wrap PyTorch cells and keep their hidden states between calls.

All six operate on the final feature dimension. A custom module can declare vector, matrix or higher-dimensional
states. To constrain a parameter, supply a starting tensor in the units your equation uses. Choose
`tt.transforms.unit_interval` or `tt.transforms.positive`, or pair your own functions, for example
`tt.transforms.Transform(forward=torch.exp, inverse=torch.log)`. During evaluation `compile_parameters()`
can cache transformed parameters. Call `decompile_parameters()` before resuming training.

See the [API reference](https://yegor-men.github.io/tracetorch/reference/index.html) for signatures and equations.

To change a transformed value during an experiment, use `set_parameter_value(name, tensor)` with the original
shape. Direct assignment would disconnect the parameter from its optimizer, so effective attributes are read-only.
The [MNIST tutorial](https://github.com/Yegor-men/tracetorch/blob/main/examples/mnist/tutorial.ipynb) measures the effect of shortening memory this way.

## Citation

traceTorch builds on [PyTorch](https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html). Cite the datasets and methods used in your experiment as well as the software.
Citation metadata is provided in [CITATION.cff](https://github.com/Yegor-men/tracetorch/blob/main/CITATION.cff). GitHub's **Cite this
repository** menu provides a formatted citation and BibTeX. Include the version
you used, or the commit hash when working with a development checkout.

## Author and license

Created by [Yegor Menovchshikov](https://github.com/Yegor-men) and distributed under the MIT license.
