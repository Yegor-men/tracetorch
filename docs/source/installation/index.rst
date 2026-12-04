Installation
============

These pages describe the development version, ``1.0.0.dev0``. Install the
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

Installing the published release
--------------------------------

Version ``0.19.2`` is the latest published release and can be installed from PyPI:

.. code-block:: bash

   pip install tracetorch==0.19.2

Its source and README are available at the
`v0.19.2 tag <https://github.com/Yegor-men/tracetorch/tree/v0.19.2>`_.

Working on the documentation
----------------------------

The `hosted documentation <https://yegor-men.github.io/tracetorch/>`_ is the main
reading version and updates automatically after a push to the main branch.
If you're changing the documentation, you can also build it locally:

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs/
   make html

The build uses saved notebook outputs, so it doesn't run training or download
datasets. The requirements include Pandoc for notebook rendering, and the
generated pages appear under ``docs/build/html``.

The small ``.nblink`` files in ``docs/source/tutorials`` point Sphinx to the
notebooks under ``examples/``. They let the website render each notebook,
including its saved outputs, without keeping another copy of the lesson.
