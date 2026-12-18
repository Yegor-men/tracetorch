Helpers
=======

Firing functions
----------------

SNN layers use deterministic events with a smooth surrogate derivative by default.
We can instead pass ``smooth`` when the forward output should be a continuous
intensity, or ``stochastic`` when it should sample hard events. These functions
take the membrane's distance from threshold, rather than the raw membrane itself.

.. autofunction:: tracetorch.snn.spike_fn.smooth

.. autofunction:: tracetorch.snn.spike_fn.deterministic

.. autofunction:: tracetorch.snn.spike_fn.stochastic

Initialization transforms
-------------------------

Pass a tensor in effective units to ``define_parameter``. The predefined
``tt.transforms.unit_interval`` uses sigmoid and logit.
``tt.transforms.positive`` uses softplus and its numerically stable inverse.
Their initial values must be finite and strictly inside the stated domain.

.. autoclass:: tracetorch.transforms.Transform

For example, to use exponentiation for a positive parameter, start with
positive values and supply a matching logarithm.

.. code-block:: python

   scale = tt.transforms.Transform(forward=torch.exp, inverse=torch.log)
   self.define_parameter("gain", torch.ones(8), transform=scale)

Both functions must preserve the input dtype and device. They may use
higher precision internally and cast the result back before returning.
The functions should be pure tensor operations. A custom inverse should
validate its domain and recover the requested effective value under the
forward mapping. At declaration and when you call ``set_parameter_value``,
traceTorch checks the recovered shape, finiteness and numerical agreement.
The comparison uses relative error with zero absolute tolerance, so even a
very small nonzero request must survive the round trip. If the requested
value is hard to represent, use a higher precision for the parameter.
It also differentiates the sum of the effective values with respect to the raw
tensor. This catches disconnected graphs and non-finite gradients in that
direction. A zero gradient is valid, for example when summing a softmax.
Check the derivatives of your update against its equations, especially at boundaries.
For an arbitrary mapping without an inverse, initialize
an ordinary ``nn.Parameter`` in raw units and transform it in ``forward``.

Decay conversion
----------------

``convert_decay(value, from_type, to_type)`` connects ``"decay"`` with
``"halflife"``, ``"tau"`` and ``"horizon"`` descriptions. Its time quantities
are measured in timesteps, so relating them to seconds also requires the
duration assigned to one call by the task. Supply finite positive durations
for half-life and time constant, or a horizon strictly greater than one.

.. autofunction:: tracetorch.utils.convert_decay

Layout movement
---------------

.. autoclass:: tracetorch.utils.MoveDim
   :members:
   :show-inheritance:
