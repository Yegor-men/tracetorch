Tutorials
=========

After the :doc:`../quickstart`, we stretch the same memory problem to 784
timesteps with MNIST. Then we open up a GRU, verify the gates against a
native cell and change the update. The audio and language tutorials build
larger recurrent blocks from these pieces. The programs beside each lesson
run the complete experiments.

You can read each notebook here with its saved figures, or open it and work
through the cells yourself. To get the source, follow :doc:`../installation/index`:
clone the repository, install the chosen example's ``requirements.txt``, and
open its ``tutorial.ipynb``. The adjacent ``main.py`` runs the finished workflow.
The links below open those files on GitHub.

.. list-table::
   :header-rows: 1

   * - Task
     - Notebook
     - Complete program
   * - Retaining a sparse image
     - `MNIST notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/mnist/tutorial.ipynb>`_
     - `MNIST program <https://github.com/Yegor-men/tracetorch/blob/main/examples/mnist/main.py>`_
   * - Building recurrent cells
     - `Recurrent cells notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/recurrent_cells/tutorial.ipynb>`_
     - `Recurrent cells program <https://github.com/Yegor-men/tracetorch/blob/main/examples/recurrent_cells/main.py>`_
   * - Auditory events
     - `SHD notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/tutorial.ipynb>`_
     - `SHD program <https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/main.py>`_
   * - Custom neuron
     - `Custom-neuron notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/tutorial.ipynb>`_
     - `Custom-neuron program <https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/main.py>`_
   * - Alice language model
     - `Language notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/tutorial.ipynb>`_
     - `Language program <https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/main.py>`_

All examples share downloaded data under ``examples/data/``. Each training example keeps its
figures and ``checkpoints/model.pt`` inside its own folder; where continuing
an unfinished sequence matters, we'll save its memory in
``checkpoints/states.pt`` too.

MNIST begins with retention: every pixel needs to survive until a final
classifier can read the image. SHD then asks neurons with varied timescales to
form features from auditory events. The custom-neuron lesson extends the same
task with matrix-shaped histories and learned mixtures. Language modeling
changes the supervision to every timestep and compares recurrent temporal
mixers with causal attention inside the same residual/FFN block structure.

In each training notebook the final architecture and training rule match
the accompanying program. Earlier experiments give you room to change one
assumption at a time and see how the result changes.

.. toctree::
   :maxdepth: 1

   mnist
   recurrent_cells
   shd
   custom_layer
   language_model
