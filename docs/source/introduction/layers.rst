Choosing and composing layers
=============================

Start with the update you want to express. A memory variable can have any
trailing shape. If an update needs several memories, give each one a name.
If it needs several stages, combine modules and let each stage own its states.

.. list-table::
   :header-rows: 1

   * - Operation per timestep
     - Module
     - Live memory
   * - Accumulate with decay
     - ``tt.snn.LI``
     - ``mem``
   * - Smooth a signal with unit steady-state gain
     - ``tt.snn.EMA``
     - ``mem``
   * - Integrate and emit an event
     - ``tt.snn.LIF``
     - ``mem`` and ``event``
   * - Filter before firing
     - ``nn.Sequential(tt.snn.EMA(n), tt.snn.LIF(n))``
     - ``0.mem``, ``1.mem`` and ``1.event``
   * - Mix input and hidden features through a learned projection
     - ``tt.rnn.RNN``
     - ``h``
   * - Use reset and update gates
     - ``tt.rnn.GRU``
     - ``h``
   * - Gate a separate cell memory
     - ``tt.rnn.LSTM``
     - ``h`` and ``c``

Constrained weights
-------------------

Suppose a custom cell needs one decay per feature. We can draw the values
directly in the range we want, then specify how to keep them in that range
during optimization.

.. code-block:: python

   class Filter(tt.Module):
       def __init__(self, width):
           super().__init__()
           self.width = width
           self.define_state("trace", (width,))
           start = torch.empty(width).uniform_(0.8, 0.99)
           self.define_parameter("decay", start, transform=tt.transforms.unit_interval)

       def forward(self, x):
           self.ensure_states(x, features=self.width)
           self.trace = self.decay * self.trace + x
           return self.trace.clone()

Here ``start`` chooses the initialization. ``unit_interval`` applies the logit
once to initialize ``raw_decay`` and the sigmoid whenever we read ``decay``.
In real arithmetic :math:`d=\sigma(b)` lies in :math:`(0,1)`. Finite precision
can round very large or small logits to an endpoint. For long horizons, choose
a dtype that can resolve the desired difference from one.

The built-in neurons accept a numeric decay or threshold with a rank of 0
for a shared scalar or 1 for a per-feature vector. Passing a tensor sets its
own shape. For example, ``tt.snn.LIF(16, beta=torch.linspace(0.8, 0.99, 16))``
starts with a range of timescales. To train only the threshold, pass
``learn_beta=False``. Change that choice with
``set_parameter_learnable("beta", True)`` so it survives a cache cycle.

For a controlled intervention use the same units as at initialization.

.. code-block:: python

   layer = tt.snn.LI(4)
   layer.set_parameter_value("beta", torch.full((4,), 0.75))

This operation checks the effective shape, converts to the existing dtype,
inverts the transform and copies into the same raw parameter. If conversion
would turn a nonzero value into zero or produce a nonfinite value, the edit
fails without changing the weight. A successful edit clears the gradient and preserves
the optimizer's running statistics. It also preserves any ongoing sequence.
Start a fresh sequence to measure the new value from a common initial state.
The effective attribute is read-only. Assigning a new tensor to it would
disconnect the optimizer from the calculation.

To undo an intervention exactly, reload the original ``state_dict()`` from
a file or a deep copy. A shallow snapshot still shares storage with the
weights. In addition, a transform can map several raw values to the same
effective value. For example, adding a constant to every logit in a row
leaves its softmax unchanged. The :doc:`../tutorials/custom_layer` notebook
uses the saved logits to reproduce a recording after changing a mixture.

Set trainability before calling ``compile_parameters()``. The first compilation
records the actual PyTorch flag, including a freeze on a parent network.
Use ``set_parameter_learnable`` to change what will be restored while cached.
Decompile before editing weights or calling ``requires_grad_`` again. This
cache only covers values declared with ``define_parameter``. It leaves ordinary
PyTorch weights and learned initial states under PyTorch's control.

Two distinct layers can share a parameter while keeping separate states.
For example, after placing both layers on the intended device, assign
``second.raw_beta = first.raw_beta`` before constructing the optimizer.
Each layer caches its own transformation. The shared weight remains frozen
until its last cache is removed. Setting learnability through either layer
changes the shared decision. Loading weights through either alias invalidates
all its caches. Recreate the tie when constructing a model for restoration.

An input-dependent gate must be computed in ``forward``. Caching it as a
parameter would freeze its response to new inputs. The
:doc:`../tutorials/recurrent_cells` lesson constructs such a gate, while
:doc:`../tutorials/custom_layer` gives a matrix of static parameters a custom
softmax transformation.

Conventional recurrent networks
--------------------------------

For the origins of these gated updates, see
`Cho et al. <https://aclanthology.org/D14-1179/>`_ for the GRU and
`Hochreiter and Schmidhuber <https://pubmed.ncbi.nlm.nih.gov/9377276/>`_
for the LSTM. The :doc:`../tutorials/recurrent_cells` lesson implements a
GRU directly and measures how moving the reset changes its output.

The three recurrent wrappers delegate their projections and gate equations to
`RNNCell <https://docs.pytorch.org/docs/stable/generated/torch.nn.RNNCell.html>`_,
`GRUCell <https://docs.pytorch.org/docs/stable/generated/torch.nn.GRUCell.html>`_
and `LSTMCell <https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTMCell.html>`_.
For example, the GRU applies its reset gate :math:`r_t` after the hidden
projection. With update gate :math:`z_t` and candidate :math:`n_t`,

.. math::

   n_t &= \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})), \\
   h_t &= (1-z_t)\odot n_t + z_t\odot h_{t-1}.

The matrices and biases belong to the PyTorch cell. The traceTorch wrapper
owns the stream's hidden vector. To reuse a native cell's checkpoint, load it
into ``layer.cell``. The wrapper folds any leading dimensions into one batch
for that single call and restores them on return.
