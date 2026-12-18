Integrators and spiking neurons
===============================

All three layers preserve the shape ``[..., num_features]`` and reject changes
of instance shape until reset. A scalar tensor supplies one shared value. A
vector supplies one value per feature. A Python number uses the named rank
argument. See :doc:`../../introduction/snns` for the equations and reset timing.

.. autoclass:: tracetorch.snn.LI
   :show-inheritance:

.. autoclass:: tracetorch.snn.EMA
   :show-inheritance:

.. autoclass:: tracetorch.snn.LIF
   :show-inheritance:
