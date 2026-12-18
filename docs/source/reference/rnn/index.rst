Recurrent cells
===============

The modules in ``tt.rnn`` wrap one PyTorch cell each, available as ``layer.cell``.
They accept ``[..., in_features]`` and return ``[..., out_features]``.
Every leading position has its own memory. In particular, passing a time
dimension here would treat timesteps as independent instances.
Call the module once per step, as in :doc:`../../tutorials/recurrent_cells`.

.. autoclass:: tracetorch.rnn.RNN

.. autoclass:: tracetorch.rnn.GRU

.. autoclass:: tracetorch.rnn.LSTM
