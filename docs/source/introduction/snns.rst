Understanding the neuron updates
================================

The SNN layers differ in what they remember and how they turn that memory into
an output. We'll start with one membrane value, then add firing, input filtering
and output history. The equations use one feature to keep the notation readable;
the implementation applies the same operations across the final feature axis.

Membrane memory
---------------

A leaky integrator, ``LI``, adds the current input :math:`x_t` to a decayed copy
of its previous membrane :math:`m_{t-1}`:

.. math::

   m_t = \beta m_{t-1} + x_t, \qquad y_t = m_t.

The decay :math:`0 < \beta < 1` controls how quickly old input fades. With no
further input, an initial membrane value becomes :math:`\beta^n m_0` after
:math:`n` calls. We usually work directly with the decay: 0.9 keeps 90% of a
passive trace at each step, while 0.99 keeps 99%.

When we want a rough duration, the **time horizon** gives a convenient scale:

.. math::

   H = \frac{1}{1-\beta}, \qquad \beta = 1-\frac{1}{H}.

Thus 0.9 gives a horizon of 10 timesteps, and 0.99 gives 100. This is also the
total weight :math:`\sum_{k=0}^{\infty}\beta^k` of the exponential history.
It isn't a point where memory disappears: after roughly one horizon, a slow
passive trace retains about :math:`e^{-1}`, or 37%, of its initial value.
New input and firing resets can change that trace, so the horizon describes
decay rather than guaranteeing how long a model remembers a fact.

For recordings with a known frame duration we can also express the horizon
in seconds. For text it counts bytes, with no assigned physical duration.
``tt.utils.convert_decay`` converts between these descriptions, including
half-life when we specifically want the time for a trace to fall by half.
The :doc:`../tutorials/shd` tutorial relates decays to its recording time bins,
while :doc:`../tutorials/language_model` explores uniform random decays without
choosing a single sequence duration in advance.

LI accumulates input, so a constant input :math:`c` approaches
:math:`c/(1-\beta)`. ``EMA`` instead uses an exponential moving average:

.. math::

   m_t = \beta m_{t-1} + (1-\beta)x_t.

The extra input factor changes the steady value to :math:`c`, which makes this
form useful for smoothing a signal without increasing its constant magnitude.
Both forms retain time-dependent information, but both are linear in the input
sequence for a fixed decay and zero initial state. Memory alone doesn't make a
transformation nonlinear.

From a membrane to firing
-------------------------

``LIF`` adds a positive threshold :math:`\theta` and a previous firing state
:math:`s_{t-1}`. It first subtracts the previous event's reset, then decays the
membrane and adds the new input:

.. math::

   m_t &= \beta(m_{t-1} - \theta s_{t-1}) + x_t, \\
   s_t &= H(m_t-\theta), \qquad y_t = s_t,

where :math:`H(z)` is 1 when :math:`z \geq 0` and 0 otherwise. Equality is tested against the actual transformed threshold. A decimal
starting value can move slightly when transformed to raw space and back.
For a boundary experiment inspect ``layer.threshold`` at the intended dtype.
The threshold therefore determines whether the current membrane produces a firing event.
That event affects the membrane on the *next* call: reset is delayed and occurs
before decay, rather than setting the current membrane to zero immediately.

We can see the distinction with a decay of 0.9, threshold 1 and constant input
0.6. Starting from zero, the first two membrane values are 0.6 and 1.14, so the
second call fires. The next update uses
:math:`0.9(1.14-1)+0.6=0.726`, which falls below threshold again. The membrane
stores continuous values even though the returned output is binary.

This firing rule is nonlinear. Its hard threshold has zero derivative away
from the boundary, so the default function uses a surrogate derivative during
training. For distance :math:`z=m-\theta`, we define

.. math::

   g(z) = \sigma(4z), \qquad g'(z)=4g(z)(1-g(z)),
   \qquad \sigma(z)=\frac{1}{1+e^{-z}}.

``deterministic`` returns the hard event in the forward pass but uses
:math:`g'(z)` during backpropagation. ``stochastic`` samples a hard event with
probability :math:`g(z)` and uses that same surrogate derivative. With
``smooth``, the forward output itself is :math:`g(z)`, so ordinary differentiation
gives its gradient. The smooth intensity also enters the next reset; changing
the firing function changes the forward dynamics as well as the output values.

The :doc:`../tutorials/shd` tutorial plots the hard and smooth outputs and their
derivatives. The :doc:`../tutorials/language_model` notebook compares their
learning behavior in a small byte-prediction experiment.

Filtering input before firing
-----------------------------

We can construct a synapse with ``tt.snn.EMA``. It smooths the input
with decay :math:`\alpha`. The second stage is ``tt.snn.LIF``. It uses that
smoothed value for the membrane update with decay :math:`\beta`.

.. math::

   a_t &= \alpha a_{t-1} + (1-\alpha)x_t, \\
   m_t &= \beta(m_{t-1}-\theta s_{t-1}) + a_t, \\
   s_t &= f(m_t-\theta).

For a one-to-one connection we can express these equations with two modules.

.. code-block:: python

   stages = nn.Sequential(tt.snn.EMA(32, beta=0.5), tt.snn.LIF(32, beta=0.9))

A different synapse could project its 32 traces into 64 neurons. Put
``nn.Linear(32, 64)`` between the stages and make the LIF width 64.
The :doc:`../tutorials/shd` notebook compares filtering with and without
feedback. The :doc:`../tutorials/language_model` notebook instead filters a
projection of the previous output. In both examples the EMA filters activations
at each timestep. Averaging model weights happens separately after optimization.

Conventions for comparing implementations
------------------------------------------

The `integrate-and-fire model <https://neuronaldynamics.epfl.ch/online/Ch1.S3.html>`_
combines a leaky membrane with a threshold and reset. Discrete implementations
differ in the input gain, timing and reset rule. For example, the published
`snnTorch Synaptic equations <https://snntorch.readthedocs.io/en/latest/snn.neurons_synaptic.html>`_
add the full input to the synaptic current. Here the gain is :math:`1-\alpha`
and we subtract the previous event's reset inside the membrane decay.

For background on training with spikes, see
`Neftci, Mostafa and Zenke <https://arxiv.org/abs/1901.09948>`_ and
`Gygax and Zenke <https://arxiv.org/abs/2404.14964>`_. The hard and sampled
rules in this library prescribe a backward derivative. Matching the one-step
mean of a sampled event with a smooth intensity does not guarantee matching
multi-step dynamics. Each sampled event also changes the next reset.
