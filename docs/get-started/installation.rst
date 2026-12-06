Installation
============

birdnet is a pure-Python package for Python 3.11 and newer. The runtimes that run its
models (ONNX Runtime, LiteRT, TensorFlow and PyTorch) come as dependencies, and which of
them pip installs depends on the extras you name, your platform and your Python version.
This page gives the install commands and shows what each install runs where.

.. _installation-install:

Install birdnet
---------------

Create a virtual environment and install birdnet into it:

.. tab-set::
   :sync-group: os

   .. tab-item:: Linux and macOS
      :sync: unix

      .. code-block:: bash

         python3 -m venv .venv
         source .venv/bin/activate
         pip install birdnet

   .. tab-item:: Windows
      :sync: windows

      .. code-block:: powershell

         python -m venv .venv
         .venv\Scripts\Activate.ps1
         pip install birdnet

      Where PowerShell refuses to run ``Activate.ps1`` because of its execution policy,
      the script's own help names the command that allows it for your account,
      ``Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser``; it was
      not tried for this page.

With uv, ``uv venv`` creates the environment in the folder ``.venv``, and
``uv pip install`` installs into it without activating it, unless another environment
is active:

.. code-block:: bash

   uv venv
   uv pip install birdnet

Every ``pip install`` on this page also works as ``uv pip install``. Without activating
the environment, run Python and ``birdnet-benchmark`` through ``uv run``, as in
``uv run python script.py``: a plain ``python`` is not the environment's.

Leave out ``--user``: inside a virtual environment pip refuses it with
:extmsg:`Can not perform a '--user' install. User site-packages are not visible in this
virtualenv.`

The base install brings NumPy, SciPy, pandas, PyArrow, soundfile, psutil, requests, tqdm
and ordered-set. On the platforms and Python versions that
`Runtimes per platform and Python version`_ lists, it also brings two model runtimes:

* ONNX Runtime (``onnxruntime>=1.18.0``), which runs the 3.0 models on the ``onnx``
  backend;
* LiteRT (``ai-edge-litert>=2.0.2``), which runs ``tf`` models with
  ``library="litert"``, except the 3.0 version of the geo model, which predicts the
  species expected at a location and week.

To run a ``tf`` model without TensorFlow, pass ``library="litert"``. The ``tf`` backend
uses TensorFlow's TFLite interpreter by default (``library="tflite"``), and the base
install has no TensorFlow. With the default library, :func:`birdnet.load` then raises
:exc:`ValueError` with :errmsg:`requires TensorFlow, which is not installed.` and, where
it can, names what runs instead. :ref:`The backends reference <backends-tf>` explains
the argument.

The install also adds the command ``birdnet-benchmark`` (:doc:`/reference/cli`).

.. _installation-extras:

Add runtimes with extras
------------------------

Name the extra in brackets and put the whole name in quotes:

.. code-block:: bash

   pip install "birdnet[tf]"

Without the quotes, zsh, the default shell of macOS, reads the brackets as a file
pattern and stops with :extmsg:`no matches found: birdnet[tf]`. Several extras share one
pair of brackets, as in ``pip install "birdnet[tf,pt]"``. Each extra adds to the base
install:

``birdnet[tf]``
   TensorFlow, for the ``pb`` backend, the ``tf`` backend with its default library, and
   Perch v2.

``birdnet[and-cuda]``
   What ``birdnet[tf]`` adds and, on Linux only, ``tensorflow[and-cuda]``, for the
   ``pb`` backend on an NVIDIA GPU. Its requirement names no architecture, so the extra
   asks for it on Linux aarch64 too; whether a GPU works there was not checked.

``birdnet[pt]``
   PyTorch (``torch>=2.0.0``), for the ``pt`` backend: the 3.0 models and custom
   TorchScript models.

``birdnet[onnx]``
   Nothing: ONNX Runtime is part of the base install. The extra stays so that
   requirement files that name it keep working.

``birdnet[repro]``
   Exact versions of most dependencies, among them TensorFlow 2.21.0 and ONNX Runtime
   1.28.0; PyTorch is not pinned. It is meant for reproducible results with Python 3.12
   on the CPU, not on an Intel Mac. A comment in ``pyproject.toml`` states these
   conditions, but nothing enforces them: most pins carry no marker, and pip installs
   them wherever they resolve. The geo 3.0 ``tf`` backend refuses TensorFlow 2.21.0
   (`Choose a TensorFlow version`_), and :issue:`88` tracks that the extra is stale
   (:ref:`known-limitations-repro-extra`).

The extras ``tests``, ``dev`` and ``docs`` install the tools for working on birdnet
itself, which :doc:`/help/contributing` describes.

.. _installation-runtimes:

Runtimes per platform and Python version
----------------------------------------

Each runtime requirement carries a marker that names the platforms and Python versions
on which this release asks for it. This table evaluates the markers:

.. bn-runtime-wheels::

The runtimes run these official models, on these backends and libraries:

.. bn-support-matrix::
   :columns: model-type, version, backend, library, runtime

A custom model needs the runtime of its backend (:doc:`/reference/support-matrix`), and
Perch v2 needs TensorFlow 2.20 or newer. For the newest Python versions and for an Intel
Mac, the tables mean:

* **Python 3.15.** Only ``birdnet[pt]`` brings a runtime, and not on an Intel Mac, so
  only the ``pt`` backend runs: the acoustic and geo 3.0 models and custom ``pt``
  models.
* **Python 3.14.** On Linux, Windows and a Mac with Apple silicon, the base install
  brings ONNX Runtime but not LiteRT, although this release records LiteRT wheels for
  3.14. To run ``tf`` models without TensorFlow, install LiteRT yourself, as birdnet's
  own tests do on 3.14: ``pip install ai-edge-litert``.
* **Intel Mac.** No install brings LiteRT, for which this release records no wheels
  there. ONNX Runtime comes on Python 3.11 to 3.13. TensorFlow 2.16, the newest release
  with wheels there, and PyTorch come on 3.11 and 3.12 only, so from Python 3.14 on no
  install brings a runtime. Perch v2 does not run on an Intel Mac at all:
  :func:`~birdnet.load_perch_v2` raises :exc:`OSError` with :errmsg:`The Perch v2 model
  is not supported on Intel macOS systems.`

.. _installation-tensorflow:

Choose a TensorFlow version
---------------------------

``birdnet[tf]`` asks for TensorFlow 2.8 or newer, so pip installs the newest release
that fits your platform, Python and other packages. On Python 3.14 that is TensorFlow
2.22 or newer, the first release with wheels for 3.14.

Wherever the extra installs TensorFlow 2.16 on an Intel Mac
(`Runtimes per platform and Python version`_), it adds ``pyarrow<26`` with it:
TensorFlow 2.16 holds NumPy below 2, with which pyarrow 26 does not import.

.. versionchanged:: next
   ``birdnet[tf]`` and ``birdnet[and-cuda]`` install TensorFlow on Python 3.14, except
   on an Intel Mac. On an Intel Mac with Python 3.13 they install none, where they could
   not be resolved before.

Two models need a particular TensorFlow:

* **The geo 3.0 model on the** ``tf`` **backend** needs TensorFlow 2.18 or 2.19, which
  have wheels for Python 3.12 and older and none for an Intel Mac. ``birdnet[tf]``
  installs another release, which the backend refuses with a :exc:`RuntimeError`
  (:ref:`support-matrix-geo-3-0-tf`). On Python 3.11 or 3.12, ask for the version:

  .. code-block:: bash

     pip install "birdnet[tf]" "tensorflow>=2.18,<2.20"

  The ``pb``, ``onnx`` and ``pt`` backends run the geo 3.0 model without this pin.
* **Perch v2** needs TensorFlow 2.20 or newer; with an older one
  :func:`~birdnet.load_perch_v2` raises :exc:`RuntimeError`. One environment
  therefore cannot run Perch v2 and the geo 3.0 model on ``tf``: run the geo model on
  another backend, or use two environments.

.. _installation-gpus:

Install a GPU runtime
---------------------

On a GPU, each backend needs a build of its runtime with GPU support.
:doc:`/deployment/gpus` has the install commands for each:

* ``pb``: TensorFlow with CUDA, which ``birdnet[and-cuda]`` installs on Linux
  (:ref:`gpus-install-pb`).
* ``onnx``: an ONNX Runtime build with the CUDA or DirectML provider, such as
  ``onnxruntime-gpu`` or ``onnxruntime-directml``, in place of the base install's
  ``onnxruntime``. The builds share one folder, so the swap takes the exact order of
  commands given there (:ref:`gpus-install-onnx`).
* ``pt``: a CUDA build of PyTorch (:ref:`gpus-install-pt`).
* ``tf``: none; the backend runs on the CPU only, with either library.

:bdg-warning:`experimental` On a Mac with Apple silicon, the ONNX Runtime of the base
install runs the official acoustic 3.0 model on the ``onnx`` backend in ``fp32`` on the
GPU, through CoreML, with nothing more to install (:ref:`mac-gpu-requirements`).

.. versionadded:: next
   ``device="GPU"`` on a Mac with Apple silicon.

.. _installation-libsndfile:

Install libsndfile
------------------

birdnet reads audio with the soundfile package, which needs the libsndfile library.
Most installs need nothing more: according to the files on PyPI on 2026-12-04, the
wheels of soundfile 0.13.0 and newer for macOS (x86_64 and arm64), Windows (x86 and
x64, and ARM64 from 0.14.0) and Linux (x86_64 and aarch64, glibc 2.28 or newer) contain
libsndfile. A system libsndfile is needed only where pip installs soundfile's pure
wheel, which contains none, such as on a musl-based Linux or on 32-bit ARM. birdnet
accepts soundfile 0.11.0 and newer, and ``birdnet[repro]`` pins 0.12.1; which version
of libsndfile the wheels before 0.13.0 contain was not checked.

``import birdnet`` imports soundfile, so where soundfile finds no libsndfile, the import
itself fails with soundfile's :exc:`OSError`. With soundfile 0.14.0 on Linux, its
message starts with :extmsg:`cannot load library 'libsndfile.so'`.

Where the import fails, install libsndfile with the system's package manager:

.. tab-set::

   .. tab-item:: Debian and Ubuntu

      .. code-block:: bash

         sudo apt-get install libsndfile1

   .. tab-item:: macOS

      .. code-block:: bash

         brew install libsndfile

   .. tab-item:: Windows

      .. code-block:: powershell

         choco install libsndfile

A system copy does not replace the one in a soundfile wheel: soundfile 0.12.1 to 0.14.0
load the copy of libsndfile that their wheel contains, if there is one, and a system
copy only otherwise. ``soundfile.__libsndfile_version__`` tells which version soundfile
loaded.

.. _installation-python:

Python versions
---------------

birdnet requires Python 3.11 or newer (``requires-python = ">=3.11"``), because it uses
features new in 3.11 such as :data:`typing.Self`.

On Python 3.10 and older, pip skips this release; if it finds an older birdnet release
that accepts your Python, it installs that one instead. An error such as
:extmsg:`AttributeError: module 'birdnet' has no attribute 'load'` can come from such
an old release (:issue:`14`): print the installed version, as `Check the installation`_
shows, before you look for another cause.

There is no upper bound. ONNX Runtime, LiteRT and TensorFlow publish no source
distribution, so their requirements in the base install, ``birdnet[tf]`` and
``birdnet[and-cuda]`` carry markers that stop at the last Python version with wheels,
or earlier (LiteRT's at 3.13). On a newer Python, pip installs this release without
that runtime instead of an older birdnet release that still asks for it.

``birdnet[pt]`` is the exception: its requirement has no marker, so where PyTorch has
no wheels, such as on an Intel Mac from Python 3.13 on
(`Runtimes per platform and Python version`_), pip cannot install it.

Where this release records no wheels of the runtime a load call needs, the call raises
:exc:`ValueError`, which says that the runtime :errmsg:`had no wheels for … when this
birdnet version was released` and, where it can, names what to use instead.

.. _installation-platforms:

Platform notes
--------------

birdnet's test suite runs on Linux x86_64 and aarch64, macOS on Apple silicon and
Windows x86_64 with Python 3.11 to 3.15, and on an Intel Mac with Python 3.11 and 3.12.
Apart from the one for ``birdnet[repro]``, its environments pin no runtime, so they run
the newest releases that the requirements allow when they are built. On an Intel Mac
they install PyTorch only together with TensorFlow 2.16, which holds NumPy below 2, so
``birdnet[pt]`` alone, which sets no upper bound on NumPy, is not tested there.
:doc:`/deployment/edge` covers small Linux devices such as a Raspberry Pi.

**Windows on ARM64** is not tested. The base install asks for ONNX Runtime there but not
for LiteRT, and the extras ask for their runtimes as on Windows x86_64; whether pip
finds a wheel for each was not checked for this release. The errors for a missing
runtime treat Windows on ARM64 as Linux, so the Python versions they name are those of
Linux.

**Other Linux systems**, such as other architectures or musl-based distributions, are
not tested either. The base install asks for ONNX Runtime and LiteRT on every Linux,
and neither publishes a source distribution. Where they have no wheel, pip cannot
install this release: it stops with an error or installs an older birdnet.

.. _installation-check:

Check the installation
----------------------

This script prints the installed version of birdnet, which runtimes are present, and
the number of classes of BirdNET 3.0:

.. code-block:: python

   import importlib.metadata
   import importlib.util

   import birdnet

   print("birdnet", importlib.metadata.version("birdnet"))
   for module in ("onnxruntime", "ai_edge_litert", "tensorflow", "torch"):
     found = importlib.util.find_spec(module) is not None
     print(module, "found" if found else "missing")
   print(birdnet.AcousticModelV3_0.get_n_classes(), "classes")

* birdnet has no ``__version__`` attribute; :func:`importlib.metadata.version` reads
  the version of the installed package.
* ``import birdnet`` fails here if soundfile finds no libsndfile
  (`Install libsndfile`_).
* :func:`importlib.util.find_spec` looks for each runtime without importing it, so a
  runtime that is present but broken passes this check.
* :meth:`~birdnet.AcousticModelV3_0.get_n_classes` returns the number of classes of
  BirdNET 3.0. The class holds it, so the call needs no download and no runtime.

``birdnet-benchmark --help`` shows that the command the install adds is on your path.
