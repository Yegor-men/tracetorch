Stateful modules
================

Subclass ``tt.Module`` to define a cell, a block or the root of a network.
The :doc:`../../tutorials/recurrent_cells` lesson builds all three. Local
state initialization happens inside each forward call. Operations at sequence
boundaries follow the registered PyTorch hierarchy.

.. autoclass:: tracetorch.core.Module
   :members:
   :member-order: bysource
   :show-inheritance:
