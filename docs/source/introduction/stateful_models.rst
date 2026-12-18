Following a sequence through the model
======================================

A layer keeps its states until we change them, so the first question in a
stateful model is where one sequence ends and another begins. We'll use sparse
image frames and text streams to see how that choice affects both the numerical memory
and the calculations PyTorch keeps for training.

Independent sequences and batches
---------------------------------

In the MNIST example, an image arrives as 784 sparse frames, each revealing
one coordinate. We retain its pixel memories throughout that sequence and
classify only after the final pixel. A new image batch needs fresh states:

.. code-block:: python

   for images, labels in dataloader:
       model.reset_states()
       for frame in pixel_frames(images, order):
           model(frame)
       loss = loss_fn(model.classify(), labels)

The reset sets declared states to ``None``. On the next forward call, the layer
allocates zeros using that input's leading dimensions, device and data type.
This also lets the last batch be smaller than the others: we create the right
number of state positions when we see its first input.

Each batch position has its own memory, even though every position uses the same
learned parameters. If position 0 previously contained one image and now contains
another, keeping its membrane would mix the two images' histories. Sequence
boundaries therefore concern which input occupies each position, as well as the
shape of the tensor.

Restarting individual streams
-----------------------------

Suppose three recordings arrive together and the middle recording finishes
first. Before replacing it with a new one, pass a Boolean vector with one
entry per batch member.

.. code-block:: python

   finished = torch.tensor([False, True, False])
   model.reset_states(mask=finished)
   prediction = model(next_frame)

The middle row starts from each state's declared initial value, including
learned starts. The other two rows continue with their existing memories
and gradient paths. The :doc:`../tutorials/recurrent_cells` lesson compares
these predictions with two independent runs. To restart just one local
state, use ``layer.reset_state("h", mask=finished)``.

The first leading dimension of every initialized state must match the mask
length. A matrix state of shape ``[B, F, K]`` resets a complete matrix for
each selected stream. A feature vector without a batch axis cannot be masked.
An incompatible state raises an error before any replacements are applied.
Missing states stay uninitialized. An all-true mask keeps the batch shape and
installs fresh values immediately. Use ``reset_states()`` without a mask to
discard the batch and allow a different batch size on the next call.

During training, keep gradient recording enabled for the masked reset.
This preserves the continuing rows' gradient paths and lets the next loss
train a learned start for the new rows. A masked reset uses the declared
template. For a start that
depends on a new input, compute the replacement rows in your own forward
method. A partial reset still retains a graph for the continuing streams.
At an online update boundary, detach the old history **before** installing
new learned starts.

Outputs and live memory
-----------------------

The six built-in layers return independent output tensors with gradients
connected. For example, applying an in-place ReLU to the output of an LI
leaves its stored negative membrane values intact for the next call. A
custom layer can do the same by returning ``self.h.clone()`` whenever it
exposes a live state. Direct edits to ``self.h`` still change the memory.

Assign ordinary tensors or ``None`` to a declared state. Assigning a
parameter directly would register that state as a weight, so traceTorch
rejects it. Use ``learn_initial=True`` and ``ensure_states`` to broadcast a
learned start, or clone a parameter when you need a differentiable copy.

Memory and gradients are connected, but different
-------------------------------------------------

Consider a leaky integrator that starts from zero:

.. math::

   m_t = \beta m_{t-1} + x_t,
   \qquad
   m_T = \sum_{t=1}^{T}\beta^{T-t}x_t.

The final membrane contains a weighted history of the inputs. It also shows why
a loss at the final timestep can train earlier calculations: for a fixed decay,

.. math::

   \frac{\partial m_T}{\partial x_t} = \beta^{T-t}.

PyTorch records the calculations that connect those values. Calling
``loss.backward()`` follows them through the timesteps to calculate parameter
gradients; this is backpropagation through time. We can use the final output for
a classification task or include predictions from every timestep for a language
model, without changing the layer's state interface.

As a sequence grows, retaining all those calculations also uses more memory.
For a long text stream, we can keep the numerical state while limiting how far
gradients follow its history. The language tutorial uses an update at every
timestep:

.. code-block:: python

   model.reset_states()
   for timestep in range(streams.shape[0] - 1):
       optimizer.zero_grad(set_to_none=True)
       output = model(streams[timestep])
       loss = loss_fn(output, streams[timestep + 1])
       loss.backward()
       optimizer.step()
       model.detach_states()

After ``detach_states()``, the next call begins with the same state values,
but its loss won't send gradients back through the preceding timesteps.
This is one-step truncated backpropagation through time: past information can
affect the prediction, but later losses cannot train the earlier operations
that stored it. We can instead process several steps before backward and detach
when we want gradients to follow a longer interval. By contrast,
``reset_states()`` discards the values themselves, so it removes the passage's
numerical context too.

To start training after processing a prefix under ``torch.inference_mode()``,
leave the context and call ``model.detach_states()``. It copies any inference
tensors into ordinary tensors so backward can use their values. Ordinary
states use a cheap detach. If the prefix used cached parameters, also call
``model.decompile_parameters()`` before training.

The order of operations can also decide whether a parameter learns at all.
Suppose we project an event into a feedback memory. If we write the current
event after producing the prediction and the loss uses only that prediction,
the write has no path to this loss. Detachment cuts its path to the next loss.
Instead, keep the previous event and project it at the start of the next step,
before computing the prediction that uses it. Both the projection and the
memory update then belong to that step's graph.

What matters is the dependency. A separate loss on the new memory would also
supply a gradient. The :doc:`../tutorials/language_model` notebook checks both
update schedules at fixed weights and compares gradients before training.

The inputs need to continue the same streams in the same batch positions for
this to make sense. Shuffling unrelated passages while retaining states would
attach each passage to someone else's history. The :doc:`../tutorials/language_model`
tutorial constructs continuous stream lanes and works through this boundary.

Calculating a loss doesn't clear the graph or detach the states. Backward
normally frees the graph's saved intermediates, but retained state tensors
still refer to their preceding calculations until we detach them. This matters
when an optimizer changes parameters before the next timestep.

Clearing gradients is another separate operation. ``optimizer.zero_grad()``
clears accumulated parameter gradients before an update, but it neither resets
nor detaches hidden states. That is why it appears alongside state operations
in the training code.

Choosing state shapes
---------------------

A state doesn't have to be a vector. Each declaration specifies its own trailing
shape, and the default allocation rule replaces the input's last feature axis
with that shape. For a feature count :math:`F` and a history count :math:`K`,
we can therefore give a layer both a membrane vector and a matrix of histories:

.. list-table::
   :header-rows: 1

   * - Input
     - Declared state
     - Allocated state
   * - ``[B, F]``
     - ``(F,)``
     - ``[B, F]``
   * - ``[B, F]``
     - ``(F, K)``
     - ``[B, F, K]``
   * - ``[B, H, W, F]``
     - ``(F, K)``
     - ``[B, H, W, F, K]``

Here :math:`B` is batch size, and :math:`H` and :math:`W` are spatial dimensions.
Every leading position has independent states; none of these axes represents
time. Time still comes from the outer loop. The :doc:`../tutorials/custom_layer`
tutorial gives the matrix a concrete purpose by storing several filtered
histories for each neuron.

For channel-first images, we move channels to the final dimension before a
built-in recurrent layer. ``MoveDim`` provides an ordinary module for that
layout change:

.. code-block:: python

   layer = nn.Sequential(
       tt.utils.MoveDim(-3, -1),
       tt.snn.LIF(32),
       tt.utils.MoveDim(-1, -3),
   )

The surrounding model sees ``[B, 32, H, W]``, while the neuron sees and stores
states in ``[B, H, W, 32]`` layout. This makes each spatial location an independent
state position; a convolution can mix neighboring positions when the task needs it.

We can choose the model's device and data type with ordinary PyTorch calls.
For registered layers, ``model.to(device=device, dtype=torch.float64)`` converts
parameters, compiled parameter caches and existing floating-point hidden states.
``model.double()`` and ``model.float()`` work the same way. Integer state tensors
keep their dtype during these conversions. Newly allocated states take their
device and dtype from the input, so inputs should use the intended device and
data type too. If you declare an explicit state dtype, it also follows later
module conversions, including across resets. For example, a float64 template
and state will both switch to float32 after ``model.float()``.

Local initialization and registered children
---------------------------------------------

Inside ``forward`` call ``self.ensure_states(x)`` to allocate or validate
only the states declared on this module. A child may see an entirely different
feature width. For a known input width use ``features=width`` to reject even a
broadcastable mismatch. A cell with several inputs can call
``ensure_state("mem", projected)`` for a specific state.

.. code-block:: python

   self.define_state("mem", (width,))
   self.define_state("syn", (width, traces), initial=baseline)
   self.define_state("h", (width,), learn_initial=True)
   self.define_state("count", (), dtype=torch.long)

A tensor baseline has exactly the declared trailing shape. A learned start
is a parameter named ``initial_h``. Each new sequence receives a fresh copy
for every instance, and backpropagation accumulates gradients into the
shared template. A restored state takes precedence over the template.
For an input-dependent start, assign the computed value when ``self.h is None``
before checking the state shape.

For recursive operations we use PyTorch's
`registered module hierarchy <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.named_modules>`_.
Assign children as attributes or use ``nn.ModuleList``, ``nn.ModuleDict`` or
``nn.Sequential``. A plain Python list does not register its contents.
traceTorch visits the root and each registered ``tt.Module`` once, even through
ordinary PyTorch containers. A shared instance has one memory and one snapshot
path, the first registered path. Use separate instances for independent histories.
An ordinary ``nn.Module`` with a method named ``reset_states`` is left alone.

A failed forward pass can leave an earlier stage updated if a later stage
rejects its input. Check compatible shapes before advancing coupled cells.
After a failed call, reset and restore the last complete snapshot before
retrying an unfinished stream.

Saving an unfinished sequence
-----------------------------

When we save a model, its weights describe how it processes any sequence. Hidden
states describe the particular sequence it has already seen, so we save them
separately when we need to continue that sequence:

.. code-block:: python

   torch.save({"weights": model.state_dict()}, "model.pt")
   torch.save({"states": model.save_states(), "cursor": next_position}, "states.pt")

``save_states()`` returns detached copies, which lets the live model continue
without changing that saved snapshot. To resume, we construct the same model,
load its weights, load its hidden states, and continue from the saved input
position. Resetting after loading would discard the very history we're restoring.

The dictionary keys identify each state by its layer path. Only initialized
states are saved, and ``load_states()`` updates only the paths in that dictionary.
An empty snapshot is valid. Other states keep their current values; on a newly
constructed model they remain uninitialized. ``strict=True`` checks for unknown
paths, while ``strict=False`` skips them. Supplied states must satisfy their
declared trailing shapes and match any existing state shape. Reset the receiving
states first when restoring a sequence with a different batch size.

Loading preserves the saved dtype and uses the live state's device if it
exists. Otherwise it uses a receiving parameter or buffer, falling back to
the saved device for a weightless module. We can choose either explicitly
when restoring memory:

.. code-block:: python

   model.double()
   model.load_states(saved_states, device=device, dtype=torch.float64)

Here the explicit dtype converts every supplied state tensor. State loading
validates and copies the supplied tensors before replacing any live states.

For independent images or recordings, the next input starts from zero anyway,
so a hidden-state file isn't needed. The practical examples keep ``model.pt``
and, where useful, ``states.pt`` together in their local ``checkpoints/`` folder.
The language-model tutorial compares every remaining output with an uninterrupted
run, so we can check that the restored state represents the same computation.


Restoring an experiment
-----------------------

An inference checkpoint needs the model configuration and selected weights.
Continuing a deterministic stream additionally needs its live memory and cursor.
For stochastic continuation, also restore the relevant random generator states
after constructing the new model and before drawing the next event. Sampling
remains stochastic even in evaluation mode.

Resuming training exactly also requires the active training weights, optimizer,
learning-rate scheduler, any running weight average and update count, data order
and random states. The example checkpoints support inference and the shown
stream checks. They do not implement arbitrary mid-epoch training resumption.
