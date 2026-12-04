Tutorials
=========

The tutorials use four different questions about temporal memory: accumulating
an image delivered one pixel at a time, recognizing a recording with a final
label, extending auditory memory with a custom neuron, and predicting every next
byte in a passage. They develop useful models through small experiments,
figures and interpretation. The adjacent programs run the final training
workflows with progress bars and intermediate predictions.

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
   * - Auditory events
     - `SHD notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/tutorial.ipynb>`_
     - `SHD program <https://github.com/Yegor-men/tracetorch/blob/main/examples/shd/main.py>`_
   * - Alice language model
     - `Language notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/tutorial.ipynb>`_
     - `Language program <https://github.com/Yegor-men/tracetorch/blob/main/examples/alice_language_model/main.py>`_
   * - Custom neuron
     - `Custom-neuron notebook <https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/tutorial.ipynb>`_
     - `Custom-neuron program <https://github.com/Yegor-men/tracetorch/blob/main/examples/custom_neuron/main.py>`_

All examples share downloaded data under ``examples/data/``. Each keeps its
figures and ``checkpoints/model.pt`` inside its own folder; where continuing
an unfinished sequence matters, we'll save its memory in
``checkpoints/states.pt`` too.

MNIST begins with retention: every pixel needs to survive until a final
classifier can read the image. SHD then asks neurons with varied timescales to
form features from auditory events. The custom-neuron lesson extends the same
task with matrix-shaped histories and learned mixtures. Language modeling
changes the supervision to every timestep and compares recurrent temporal
mixers with causal attention inside the same residual/FFN block structure.

Each notebook includes explanatory detours and controlled alternatives. Its
final architecture and training rule agree with the program; its purpose is
to explain and investigate that solution, not simply duplicate the script.

.. toctree::
   :maxdepth: 1

   mnist
   shd
   custom_layer
   language_model
