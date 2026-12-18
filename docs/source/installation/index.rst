Installation
============

These pages describe traceTorch |release|. Install the
repository checkout to use the API and examples shown here:

.. code-block:: bash

   git clone https://github.com/Yegor-men/tracetorch.git
   cd tracetorch
   pip install -e .

traceTorch 1.0 requires Python 3.9 or newer and PyTorch 2.0 or newer.
PyTorch is its only direct runtime dependency and brings its own dependencies.
Choose a PyTorch release that supports your Python version and intended CPU or
GPU. More recent PyTorch releases can require a newer Python version.

Building the package uses setuptools 77.0.3 or newer and wheel. Pip installs
these in an isolated build environment when needed. The test extra adds pytest
7 or newer. Practical examples declare their dataset, plotting, progress bar
and notebook packages in their own requirements files, while
``docs/requirements.txt`` declares the documentation tools.

Execution and compatibility
---------------------------

The core tests exercise eager PyTorch on CPU and, when available, CUDA.
They check full and truncated backpropagation, online updates, batched resets,
checkpoint continuation and parameter caching. CI runs CPU tests on Linux,
Windows and macOS. CUDA checks run locally. Some tests cover float16 and
bfloat16 initialization. Full mixed-precision training remains unverified.

We have not verified MPS, distributed execution, ``torch.compile``, TorchScript,
ONNX export or activation checkpointing. In particular, rerunning a stateful
forward call during backward can advance the same memory twice. If you use
recomputation, verify both outputs and gradients against an ordinary loop
with the same initial states. traceTorch's ``compile_parameters()`` caches
effective weights and leaves execution in eager mode.

Getting the examples
--------------------

The runnable examples are included in the repository we just installed, with a
notebook beside each program when a tutorial is available.

We can now run :doc:`../quickstart` without installing anything else or downloading
a dataset:

.. code-block:: bash

   python examples/quickstart/main.py

The quickstart trains a small model to remember an initial value through several
timesteps. Its complete loop gives us a starting point before the background
material and practical tutorials.

Running a practical example
---------------------------

Each practical example keeps its additional packages in a local
``requirements.txt``. We'll install those for the task we want to try, then run
its ``main.py``. For MNIST, using the terminal in the downloaded repository:

.. code-block:: bash

   pip install -r examples/mnist/requirements.txt
   python examples/mnist/main.py --device cpu

The program trains the model and saves a checkpoint inside ``examples/mnist``.
The notebook displays the figures. Downloaded data goes into the shared
``examples/data`` folder, so another example using MNIST can reuse it. Other
example folders follow the same pattern, with their own requirements and main files.

Working through a notebook
--------------------------

The same requirements include JupyterLab. Once they're installed, we can open
the interactive version:

.. code-block:: bash

   jupyter lab

Open ``examples/mnist/tutorial.ipynb`` and run its cells in order. The notebook
builds the solution step by step, so we can inspect intermediate values, change
a setting and rerun an experiment. An IDE with Jupyter support can open it too;
use the environment where the example's packages are installed.

The web :doc:`../tutorials/index` display these same notebooks with their saved
figures and results. ``main.py`` is the complete automatic version, while
``tutorial.ipynb`` provides the explanation and room to experiment.

Each notebook records the Python, PyTorch and traceTorch versions and the
seed used for its main run. The dataset examples also identify their data
source and relevant loader versions. For Alice, compare the SHA-256 digest
of the actual input bytes. The downloaded book can change independently of
the library. Matching versions and seeds helps investigate differences, but
does not guarantee identical numerical results across platforms.

Installing a published release
------------------------------

Once a version is published, you can use the package alone by pinning that
version in your environment. For example, after the 1.0.0 release use
``pip install tracetorch==1.0.0``. The repository checkout also contains
the complete programs and the notebooks.

Working on the documentation
----------------------------

The `hosted documentation <https://yegor-men.github.io/tracetorch/>`_ is the main
development version and updates automatically after a push to the main branch.
When reproducing an experiment, use the same Git revision for the library,
programs and documentation. In a fresh clone, run ``git switch --detach REVISION``
with the recorded tag or commit in place of ``REVISION`` before installation.
CI also saves the HTML build for tagged revisions as a downloadable Actions
artifact named with the commit hash. When the artifact expires, the tagged
source still contains the notebook outputs and everything needed for a rebuild.

To build the documentation from that checkout, run

.. code-block:: bash

   pip install -r docs/requirements.txt
   python -m sphinx -W --keep-going -b html docs/source docs/build/html

The build uses saved notebook outputs, so it doesn't run training or download
datasets. The requirements include Pandoc for notebook rendering, and the
generated pages appear under ``docs/build/html``.

The small ``.nblink`` files in ``docs/source/tutorials`` point Sphinx to the
notebooks under ``examples/``. They let the website render each notebook,
including its saved outputs, without keeping another copy of the lesson.
