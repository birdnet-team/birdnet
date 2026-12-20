.. _installation-install:
.. _installation-python:

Installation
============

birdnet needs Python 3.11 or newer:

.. code-block:: bash

   pip install birdnet

The base install brings ONNX Runtime and LiteRT, which run the BirdNET 3.0 models on
the ``onnx`` backend and the ``tf`` backend with ``library="litert"``
(:ref:`backends-tf`). The other runtimes come with extras.

.. _installation-extras:

Extras
------

.. code-block:: bash

   pip install "birdnet[tf,pt]"

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Extra
     - Adds
     - Needed for
   * - ``birdnet[tf]``
     - TensorFlow
     - The ``pb`` backend, the ``tf`` backend with its default library, Perch v2
   * - ``birdnet[and-cuda]``
     - TensorFlow with CUDA, on Linux
     - The ``pb`` backend on an NVIDIA GPU
   * - ``birdnet[pt]``
     - PyTorch, older than 2.16
     - The ``pt`` backend

``birdnet[onnx]`` adds nothing: ONNX Runtime is part of the base install.
:doc:`/deployment/gpus` has the install commands for the GPU builds of the runtimes.

.. versionchanged:: 1.8.0
   ``birdnet[repro]``, which pinned the versions of most dependencies, is removed.
   pip and uv warn about the unknown extra and install birdnet without the pins.

   ``birdnet[pt]`` installs PyTorch older than 2.16: PyTorch 2.16 has no
   ``torch.jit.load``, which the ``pt`` backend loads its models with.

.. _installation-runtimes:
.. _installation-platforms:

Runtimes per platform and Python version
----------------------------------------

.. bn-runtime-wheels::

On Python 3.14, ``pip install ai-edge-litert`` adds LiteRT.
:doc:`/reference/support-matrix` lists the runtime of every model and backend.

.. _installation-libsndfile:

libsndfile
----------

birdnet reads audio with soundfile, whose wheels for Linux (x86_64 and aarch64 with
glibc), macOS and Windows contain libsndfile. Anywhere else, ``import birdnet`` fails
with soundfile's :exc:`OSError` until the system has the library:

.. code-block:: bash

   sudo apt-get install libsndfile1  # Debian, Ubuntu
   brew install libsndfile           # macOS
   choco install libsndfile          # Windows

.. _installation-check:

Check the installation
----------------------

birdnet has no ``__version__`` attribute. This script prints the installed version and
which runtimes are present:

.. code-block:: python

   import importlib.metadata
   import importlib.util

   import birdnet

   print("birdnet", importlib.metadata.version("birdnet"))
   for module in ("onnxruntime", "ai_edge_litert", "tensorflow", "torch"):
     found = importlib.util.find_spec(module) is not None
     print(module, "found" if found else "missing")
