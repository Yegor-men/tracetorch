![traceTorch Banner](https://raw.githubusercontent.com/Yegor-men/tracetorch/main/media/tracetorch_banner.png)

[![Documentation](https://img.shields.io/badge/Documentation-online-blue)](https://yegor-men.github.io/tracetorch/)
[![CI](https://github.com/Yegor-men/tracetorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yegor-men/tracetorch/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/tracetorch)](https://pypi.org/project/tracetorch/)
[![License](https://img.shields.io/badge/License-MIT-purple)](https://opensource.org/license/mit)

# traceTorch

This repository is developing traceTorch 1.0, currently version `1.0.0.dev0`. This README and the hosted documentation
describe that development version. The latest published release is `0.19.2`; its source and README are available at
the [v0.19.2 tag](https://github.com/Yegor-men/tracetorch/tree/v0.19.2).

An image can arrive one pixel at a time. Audio arrives over time, and the next byte in a passage depends on what came
before. In each case, a model needs a way to retain information while processing new input.

traceTorch brings that memory to ordinary PyTorch models, with a focus on spiking neural networks. A layer processes one
timestep and keeps its own hidden states, so you can place recurrent neurons between familiar linear layers and write
the sequence loop yourself:

```python
import torch
from torch import nn
import tracetorch as tt


class Model(tt.Model):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(16, 64),
            tt.snn.LIB(64),
            nn.Linear(64, 10),
            tt.snn.LI(10, beta=0.9, beta_rank=0, learn_beta=False),
        )

    def forward(self, x):
        return self.layers(x)


model = Model()
sequence = torch.randn(49, 8, 16)  # 49 timesteps, 8 independent sequences
model.reset_states()
for timestep in sequence:
    scores = model(timestep)
```

The last scores contain the result of processing the sequence. You choose whether to train from those final scores or
from every timestep, when to begin a new sequence, and how long gradients should follow its history. Parameters work
with PyTorch optimizers and checkpoints; memory can be reset, detached, saved and restored across the whole model.

The practical examples make temporal memory part of the problem: retaining an image revealed over 784 steps, recognizing
a spoken digit only after it ends, and predicting each next byte of a passage. The notebooks build the models through
experiments with memory, firing and architecture. Their neighboring programs run the complete training workflows.

## Installation

To use the development version described here, install the repository checkout:

```bash
git clone https://github.com/Yegor-men/tracetorch.git
cd tracetorch
pip install -e .
```

traceTorch 1.0 requires Python 3.9 or newer and PyTorch 2.0 or newer. PyTorch is its only direct runtime dependency. The
examples list their own dataset, plotting, progress bar and notebook packages, so you can install those when you choose
an example to work through.

The published `0.19.2` release is available with `pip install tracetorch==0.19.2`.

## Quickstart

We'll start with a small model that remembers a random value through seven timesteps of silence, then reproduces it from
the final output. It needs no dataset download, and the complete training loop fits in one file:

```bash
python examples/quickstart/main.py
```

The [quickstart explanation](https://yegor-men.github.io/tracetorch/quickstart.html) follows
the [program](examples/quickstart/main.py) through model construction, state reset, the timestep loop and a weight
update. [Understanding traceTorch](https://yegor-men.github.io/tracetorch/introduction/index.html) then connects those
choices to the layer equations and the library's design.

## Examples and tutorials

The notebooks are exploratory lessons. They explain the input and equations, visualize neuron histories, try controlled
alternatives, then train a useful model. `main.py` is the finished program, with one progress bar per epoch, task
diagnostics and intermediate validation predictions or generated text.

| Task                                                        | When we calculate loss       | Notebook                                                       | Program                                          |
|-------------------------------------------------------------|------------------------------|----------------------------------------------------------------|--------------------------------------------------|
| Retaining 784 separately revealed MNIST pixels              | After the final pixel        | [tutorial.ipynb](examples/mnist/tutorial.ipynb)                | [main.py](examples/mnist/main.py)                |
| Recognizing spoken digits with heterogeneous spiking memory | After the complete recording | [tutorial.ipynb](examples/shd/tutorial.ipynb)                  | [main.py](examples/shd/main.py)                  |
| Extending SHD with matrix-shaped neuron histories           | After the complete recording | [tutorial.ipynb](examples/custom_neuron/tutorial.ipynb)        | [main.py](examples/custom_neuron/main.py)        |
| Modeling bytes with residual temporal mixers and FFNs       | At every timestep            | [tutorial.ipynb](examples/alice_language_model/tutorial.ipynb) | [main.py](examples/alice_language_model/main.py) |

For example, install the MNIST requirements and run its complete program:

```bash
pip install -r examples/mnist/requirements.txt
python examples/mnist/main.py
```

Or run `jupyter lab` and open `examples/mnist/tutorial.ipynb` to investigate how the image builds up, how decay changes
retention, and what the classifier sees while learning. Each example's requirements cover its program and notebook.
Programs select CUDA when available; `--device cpu` selects CPU execution.

The SHD notebooks examine heterogeneous timescales, recurrent interactions and a custom neuron's learned mixtures. The
language notebook compares firing functions and neuron layers, then replaces the temporal mixer with causal attention
while keeping the FFN and residual structure fixed. It also compares per-step detachment with retaining a complete
sequence's computation graph under a matched optimizer schedule. The training programs maintain averaged model
weights alongside the active weights and use validation loss to select the saved model.

All examples use `examples/data/`. Weights and unfinished-stream states are saved separately inside each example's
`checkpoints/` folder. [examples/README.md](examples/README.md) describes the entry points and saved files.

## Available layers

The library includes 32 leaky-integrator variants with continuous or firing outputs, plus SimpleRNN, GRU and LSTM
layers. You can choose deterministic, stochastic or smooth firing, add synaptic and recurrent histories, or use
`tt.Layer` to define a different state update.

Built-in recurrent layers use the final dimension for features. `tt.Model` coordinates their state operations, while
parameter compilation can cache transformed values during evaluation and decompilation restores their intended
learnability. The [API reference](https://yegor-men.github.io/tracetorch/reference/index.html) gives the exact
signatures and equations.

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). GitHub's **Cite this
repository** menu provides a formatted citation and BibTeX. Include the version
you used, or the commit hash when working with a development checkout.

## Author and license

Created by [Yegor Menovchshikov](https://github.com/Yegor-men) and distributed under the MIT license.
