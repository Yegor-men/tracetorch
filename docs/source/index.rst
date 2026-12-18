traceTorch
==========

.. image:: _static/tracetorch_banner.png
   :alt: traceTorch banner

These pages describe traceTorch |release|. For a reproducible experiment,
use the :doc:`installation/index` instructions to match your checkout and documentation.

A recurrent model uses earlier inputs to make sense of what it sees now.
Spiking neural networks do this with neurons that integrate input, retain a
decaying membrane state and produce firing events. GRUs and LSTMs keep their
own forms of memory, using gates to control what remains from one step to the next.

With ``tt.Module`` we can write our own recurrence in PyTorch. We declare
each state, implement one timestep in ``forward`` and decide in the outer
loop where sequences begin, which predictions contribute to loss and how far
gradients travel. The same module can own states and contain other recurrent
modules. One call can reset, detach or save the memory of a complete network.

The built-in layers give us starting points. We can accumulate or smooth
inputs with LI and EMA, add firing with LIF, or use a stateful
wrapper around a PyTorch RNN, GRU or LSTM cell. The
:doc:`tutorials/recurrent_cells` lesson builds a wrapper and then changes
the update equation itself.

Getting started
---------------

If you're new to the library, start with :doc:`installation/index` and the
:doc:`quickstart`. We'll build a small model that remembers a random value
through several timesteps, then train it with a complete PyTorch loop.

:doc:`introduction/index` follows that example with the reasoning behind the
interface and the equations behind the layers. From there, the
:doc:`tutorials/index` work through practical image, audio and text tasks, with
notebooks for exploration and complete Python programs alongside them.

You can use the :doc:`reference/index` whenever you need a method signature,
parameter constraint or the exact update for a particular layer.

Citation
--------

traceTorch builds on `PyTorch (Paszke et al., 2019)
<https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html>`_.
The tutorials link to the datasets, original algorithms and training methods
used in each example. Cite the ones you use alongside the library.

The repository includes `citation metadata
<https://github.com/Yegor-men/tracetorch/blob/main/CITATION.cff>`_. GitHub's
**Cite this repository** menu provides a formatted citation and BibTeX. Include
the version used in your work, or the commit hash for a development checkout.

.. toctree::
   :maxdepth: 2
   :caption: Documentation
   :hidden:

   installation/index
   quickstart
   introduction/index
   tutorials/index
   reference/index
