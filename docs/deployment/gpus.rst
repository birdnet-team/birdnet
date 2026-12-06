GPUs
====

The ``pb``, ``pt`` and ``onnx`` backends run the acoustic models and the geo model,
which predicts the species expected at a location and week, on an NVIDIA GPU through
CUDA. The ``onnx`` backend also runs them through DirectML on Windows, and the ``tf``
backend runs on the CPU only. This page installs the GPU build of each runtime, runs
analyses on one or several GPUs and shows what a GPU that cannot be used raises. A
Mac's GPU takes another path, which :doc:`/deployment/mac-gpu` describes.

.. _gpus-backends:

Pick a backend
--------------

These official models run on a GPU:

.. bn-support-matrix::
   :backend: pb, pt, onnx
   :columns: model-type, version, backend, precisions, batch, devices

GPU in the Devices column means that birdnet hands the device to the runtime, which
then needs a build with GPU support (`Install a GPU runtime`_). Mac GPU is the CoreML
path of :doc:`/deployment/mac-gpu`. A Batch size of ``1`` means that the export takes
one segment per batch and refuses a larger ``batch_size``; the geo models take no batch
size.

Custom models on these three backends take a GPU in the same way, and so does Perch v2
on ``pb`` (:ref:`support-matrix-devices`).

.. _gpus-install:

Install a GPU runtime
---------------------

Each backend reaches the GPU through its runtime, and only a build of the runtime with
GPU support finds one. Install that build into the environment that holds birdnet:

.. list-table::
   :header-rows: 1
   :widths: 12 26 62

   * - Backend
     - Platforms
     - What to install
   * - ``pb``
     - Linux, also in WSL2 on Windows
     - ``birdnet[and-cuda]``
   * - ``onnx``
     - Linux, Windows
     - ``onnxruntime-gpu`` (CUDA) in place of the ``onnxruntime`` of the base install
   * - ``onnx``
     - Windows
     - ``onnxruntime-directml`` (DirectML) in place of ``onnxruntime``
   * - ``pt``
     - Linux, Windows
     - a CUDA build of PyTorch, then ``birdnet[pt]``

.. _gpus-install-pb:

TensorFlow for ``pb``
^^^^^^^^^^^^^^^^^^^^^

The NVIDIA driver must be installed already. Then install birdnet with the ``and-cuda``
extra:

.. code-block:: bash

   pip install "birdnet[and-cuda]"

On Linux this extra adds TensorFlow's own ``and-cuda`` extra, which installs the CUDA
libraries that TensorFlow needs. On macOS and native Windows it installs only what
``birdnet[tf]`` installs, without the CUDA libraries, and current TensorFlow releases
do not use an NVIDIA GPU there.

`TensorFlow's install guide <https://www.tensorflow.org/install/pip>`_ lists the driver
versions and the setup in WSL2, and :ref:`the installation page
<installation-runtimes>` the Python versions for which the extra installs TensorFlow.

.. _gpus-install-onnx:

ONNX Runtime for ``onnx``
^^^^^^^^^^^^^^^^^^^^^^^^^

The GPU builds of ONNX Runtime are packages of their own, and they install into the
same folder, ``onnxruntime``, as the CPU build of the base install. Uninstalling one of
two installed builds deletes files of both, so once birdnet is installed, remove every
build and then install the one you want:

.. tab-set::

   .. tab-item:: CUDA

      .. code-block:: bash

         pip uninstall -y onnxruntime onnxruntime-gpu
         pip install onnxruntime-gpu

   .. tab-item:: DirectML (Windows)

      .. code-block:: powershell

         pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu
         pip install onnxruntime-directml

Run the commands again after every later ``pip install`` that installs or upgrades
birdnet. birdnet requires ``onnxruntime``, and pip does not count a GPU build as that
package, so it installs the CPU build again, over the files of the GPU build. For the
same reason ``pip check`` reports the requirement as missing after the swap.

``onnxruntime-gpu`` needs the CUDA and cuDNN libraries of the versions it was built
for. `ONNX Runtime's CUDA requirements
<https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements>`_
list them for each release: on a system with an older CUDA, install a release of
``onnxruntime-gpu`` built for it.

The DirectML path is not tested on a GPU. birdnet's tests choose the provider only
against a faked list of providers, and the GPU tests, apart from those of a Mac's GPU,
skip where TensorFlow lists no GPU, as current TensorFlow releases do on native
Windows. For DirectML, birdnet only selects the provider, as :ref:`the backends
reference <backends-onnx>` describes.

birdnet recognizes an install that two builds have damaged, and names the command that
repairs it at the end of its message:

* :func:`birdnet.load` raises :exc:`ValueError` where a build's files are missing
  (:errmsg:`Uninstalling one of two builds that share the folder, such as onnxruntime
  next to onnxruntime-gpu, deletes files of both.`).
* A GPU session on two installed builds, the last of which has no GPU provider, names
  both builds in its error (`Recognize a GPU that cannot be used`_).

.. versionchanged:: next
   The ``onnx`` backend names the command that repairs an install with two ONNX
   Runtime builds.

.. _gpus-install-pt:

PyTorch for ``pt``
^^^^^^^^^^^^^^^^^^

Install PyTorch first, with the command that
`PyTorch's install selector <https://pytorch.org/get-started/locally/>`_ gives for your
system and CUDA version, then birdnet, which keeps the PyTorch that is installed. For
example, with the build for CUDA 12.8 from PyTorch's own package index:

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install "birdnet[pt]"

``birdnet[pt]`` asks for ``torch>=2.0.0`` and leaves the build to pip, which need not
suit your GPU: the PyTorch wheels on PyPI have no CUDA support on Windows, and on Linux
they are built for one CUDA version, which the NVIDIA driver must support.

.. _gpus-install-check:

Check what the runtimes see
^^^^^^^^^^^^^^^^^^^^^^^^^^^

This script prints what each installed runtime finds, with the calls birdnet makes
before it uses a GPU:

.. code-block:: python

   import importlib.util

   if importlib.util.find_spec("onnxruntime"):
     import onnxruntime

     print("ONNX Runtime", onnxruntime.__version__, onnxruntime.get_available_providers())
   if importlib.util.find_spec("torch"):
     import torch

     print("PyTorch", torch.__version__, "built for CUDA", torch.version.cuda)
     print("PyTorch finds CUDA:", torch.cuda.is_available())
   if importlib.util.find_spec("tensorflow"):
     import tensorflow as tf

     print("TensorFlow", tf.__version__, tf.config.list_physical_devices("GPU"))

* **ONNX Runtime** must list ``CUDAExecutionProvider`` or, on Windows,
  ``DmlExecutionProvider``; birdnet asks for CUDA where both are listed. The list does
  not prove that the provider works: ONNX Runtime also lists it where it cannot load
  the CUDA and cuDNN libraries it needs, and birdnet then raises when it opens the
  model (`Recognize a GPU that cannot be used`_).
* **PyTorch** built without CUDA shows ``None`` as its CUDA version, and the ``pt``
  backend needs ``torch.cuda.is_available()`` to be ``True``.
* **TensorFlow** must list a GPU.

.. _gpus-run:

Run an analysis on a GPU
------------------------

Pass ``device="GPU"`` to an analysis method or a session, and set ``n_workers`` and
``batch_size`` yourself (`Choose workers and a batch size`_). The scripts on this page
that save a file write it into the folder ``results``, which must exist:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", device="GPU", n_workers=1, batch_size=64)
     result.to_csv("results/detections.csv")

:func:`birdnet.load` takes no device, so one model runs on the CPU or a GPU as each
analysis asks. ``"GPU"`` is the first GPU and ``"GPU:N"`` the GPU with index ``N``. A
name without ``CPU`` or ``GPU`` in capitals, such as ``"cuda:0"``, raises
:exc:`ValueError` when the session is created (:ref:`backends-device`). Whether the GPU
can be used shows only when the model is opened or runs its first batch (`Recognize a
GPU that cannot be used`_).

.. versionchanged:: 1.6.0
   A session checks ``device`` when it is created: its form, the ``tf`` backend's
   CPU-only rule and the length of a device list.

.. _gpus-workers:

Choose workers and a batch size
-------------------------------

Set ``n_workers`` on a GPU, and start with one worker per GPU. Each worker is a process
that opens its own copy of the model on its device and runs one batch after the other
there. With ``n_workers=None`` and a single device string, birdnet chooses the number
of workers on Linux and Windows by the physical cores and the memory available to it
(:ref:`performance-default-workers`) and does not look at the GPU: it can start a
worker per core, each with a copy of the model in the GPU's memory.

A second worker on the same GPU can keep it busy while the first one works on the CPU
between two batches, at the cost of a second copy of the model and its batches in the
GPU's memory. :ref:`The benchmarking guide <benchmarking-gpus>` shows how to measure
which is faster.

Raise ``batch_size`` on a GPU: its default is 1 outside a Mac, and a GPU runs the whole
batch in one call (:ref:`backends-batches`). A batch that does not fit into the GPU's
memory fails the worker, and the run raises :exc:`RuntimeError` (`Recognize a GPU that
cannot be used`_). The BirdNET 3.0 SavedModel (``pb``) takes one segment per batch: a
larger ``batch_size`` raises :exc:`ValueError` when the session is created.

The ``pb`` backend turns on TensorFlow's memory growth, so a ``pb`` worker takes GPU
memory as it needs it instead of all of it at once. Every worker also takes memory on
the host, and the buffers between producers and workers grow with ``batch_size``:
:ref:`the estimate of the default worker count <performance-default-workers>` includes
both.

.. _gpus-several:

Use several GPUs
----------------

Pass a list with one device per worker; with ``n_workers=None`` the session starts one
worker per entry (:ref:`backends-device-list`):

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", device=["GPU:0", "GPU:1"], batch_size=64)
     result.to_csv("results/detections.csv")

Repeat an entry for two workers on one GPU, as in ``["GPU:0", "GPU:0", "GPU:1",
"GPU:1"]``. A list may also mix GPUs and the CPU, as in ``["GPU:0", "CPU", "CPU"]``;
the CPU workers then share the physical cores among themselves
(:ref:`backends-threads`).

birdnet's GPU tests run every session on one GPU, so a session on several GPUs is not
covered by them.

.. _gpus-geo-perch:

Run geo models and Perch v2 on a GPU
------------------------------------

A geo model runs in your own process and takes one ``device`` string, not a list. It
opens the model when its session is entered, so an unusable GPU raises
:exc:`ValueError` there, at the start of ``predict``. A session keeps the model on the
GPU for many queries:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   with model.predict_session(device="GPU") as session:
     for week in (10, 20, 30, 40):
       result = session.run(42.5, -76.45, week=week)
       print(week, len(result.to_set()))

In a program that also runs acoustic analyses on a GPU, run the geo model on ``onnx``
or ``pt``, which leave ``CUDA_VISIBLE_DEVICES`` alone. A geo model on ``pb`` sets the
variable in your process, to an empty string on the CPU and to ``N`` on ``"GPU:N"``,
and leaves it set (:ref:`environment-set`). Every process your program starts later
with ``spawn`` or ``fork`` inherits the value, and CUDA shows such a process only the
GPU that the value names, or none at all. An acoustic worker on ``onnx`` or ``pt``
started after it can therefore miss its GPU.

:func:`birdnet.load_perch_v2` loads one of two builds of Perch v2, and
``device="GPU"`` chooses the build for a GPU, which the first such call downloads. The
model does not keep that choice, so pass the device to the analysis as well:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_perch_v2(device="GPU")
     result = model.predict("recordings", device="GPU", n_workers=1, batch_size=64)
     result.to_csv("results/perch.csv")

birdnet's tests run the GPU build with ``device="GPU"``; other pairings are not tested.
Perch v2 returns logits by default; :doc:`the Perch v2 guide </guides/perch>` covers
its outputs and labels.

.. _gpus-errors:

Recognize a GPU that cannot be used
-----------------------------------

Where a backend cannot use the GPU it was given, for one of the causes below, the
analysis raises instead of running on the CPU. The workers of an acoustic session open
the model when the session is entered, which ``predict`` does at its start, but their
error reaches you at the first run: a :exc:`RuntimeError` that begins with
:errmsg:`Pipeline process '…' failed: …`, carries the type and message of the worker's
exception and ends with the path of the session log (:ref:`errors-failed-run`).
Outside macOS, the worker's exception tells the cause:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 10 40 50

   * - Backend
     - Cause
     - Message
   * - ``pb``
     - TensorFlow lists no GPU, which is also what a TensorFlow that cannot load its
       CUDA libraries does, and what an ``N`` in ``"GPU:N"`` that is not the index of
       a GPU leads to: then pass an index that exists (:ref:`backends-device-index`).
     - :errmsg:`No GPU found! Please check your TensorFlow installation`
   * - ``pt``
     - ``torch.cuda.is_available()`` is ``False``, as with a PyTorch built without CUDA.
     - :errmsg:`No GPU found! Please check your PyTorch installation`
   * - ``pt``
     - ``N`` of ``"GPU:N"`` is not below the number of CUDA devices.
     - :errmsg:`Requested GPU index … is out of range for … available CUDA device(s).`
   * - ``onnx``
     - ONNX Runtime lists neither the CUDA nor the DirectML provider.
     - :errmsg:`No ONNX Runtime GPU execution provider found. Install an ONNX Runtime
       build with GPU support.`
   * - ``onnx``
     - Two builds are installed, and the one installed last has no GPU provider.
     - :errmsg:`No ONNX Runtime GPU execution provider found: … are … installed and
       share the folder 'onnxruntime'`
   * - ``onnx``
     - ONNX Runtime lists the provider but cannot create it: the CUDA or cuDNN libraries
       its build needs are missing, or the device index does not exist.
     - :errmsg:`ONNX Runtime … was asked for '…' (device '…') but could not create it`
   * - ``onnx``
     - ONNX Runtime raises while it opens the model, as some of its releases do for a
       device index that does not exist (:ref:`backends-device-index`).
     - :errmsg:`Failed to load model '…' using 'onnxruntime'. Ensure it is a valid ONNX
       model.`
   * - ``pb``
     - TensorFlow's oneDNN optimizations rewrote part of the model; raised as a
       :exc:`RuntimeError` at the first batch (`Turn off oneDNN for SavedModels`_).
     - :errmsg:`cannot run on a GPU while TensorFlow's oneDNN optimizations are on`
   * - All three
     - The workers on one GPU need more memory for their copies of the model and
       their batches than the GPU has. Lower ``batch_size``, or run fewer workers on
       that GPU (`Choose workers and a batch size`_).
     - The runtime's out-of-memory error, whose text depends on the runtime; it was not
       captured for this page.

A geo model opens the model in your own process, so these exceptions reach you
directly: a :exc:`ValueError` when its session is entered, and the oneDNN
:exc:`RuntimeError` when it runs. :ref:`Troubleshooting <troubleshooting-gpus>` lists
these messages in full.

.. versionchanged:: 1.6.0
   A GPU provider that ONNX Runtime cannot create raises an error instead of letting
   the model run on the CPU, and the ``pb`` backend raises :exc:`ValueError` where
   TensorFlow lists no GPU.

.. _gpus-check-at-start:

Check the GPU when a program starts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A service or GUI that opens a session at start-up and runs it later learns of an
unusable GPU only at its first run. One segment of silence, run right after the session
is entered, moves that moment to the start, as :ref:`the start-up check of the errors
page <errors-first-run>` shows; run it in the session you keep for the analyses, and it
costs no second start of the workers. After a run that failed, leave the ``with`` block
before you run again: to continue on the CPU, create a new session with
``device="CPU"`` (:ref:`sessions-recover`).

.. _gpus-onednn:

Turn off oneDNN for SavedModels
-------------------------------

Where TensorFlow's oneDNN optimizations are on, they rewrite part of some SavedModels,
the geo 3.0 model among them, into an operation that runs on the CPU only, and the
``pb`` backend raises :exc:`RuntimeError` on a GPU (:issue:`167`). :ref:`The backends
reference <backends-pb>` says where they are on.

Turn them off with ``TF_ENABLE_ONEDNN_OPTS=0`` in the environment of the process that
runs the model, before that process imports TensorFlow. Setting the variable when you
start the program reaches every such process:

.. code-block:: bash

   TF_ENABLE_ONEDNN_OPTS=0 python analyze.py

To set it in Python instead, write it into ``os.environ``. For an acoustic analysis,
do so before you enter the session: under ``spawn``, birdnet's default start method,
the workers start with a copy of your process's environment and import TensorFlow
themselves. A geo model imports TensorFlow into your own process, so set the variable
before anything there imports TensorFlow.

.. versionchanged:: 1.6.0
   The error is a :exc:`RuntimeError` that names ``device='CPU'`` and
   ``TF_ENABLE_ONEDNN_OPTS=0``.

.. _gpus-scores:

Compare GPU and CPU scores
--------------------------

Scores on a GPU differ slightly from those on the CPU. On NVIDIA GPUs since the Ampere
generation, TensorFlow, ONNX Runtime and PyTorch compute ``fp32`` convolutions in
TensorFloat-32 by default, which rounds their inputs. birdnet's GPU tests record, for
the BirdNET 3.0 model on an RTX 3080 Ti, up to 0.004 off the CPU's scores and up to
0.01 off its embeddings.

To compare a GPU with the CPU, start the program with ``NVIDIA_TF32_OVERRIDE=0``, which
turns TensorFloat-32 off in cuDNN and cuBLAS, also in the workers. With it, the tests
require the ``fp32`` scores of ``pb``, ``pt`` and ``onnx`` on the GPU to stay within
0.0001 of those of ``onnx`` on the CPU.

Two workers on GPUs can also differ from each other, because cuDNN and XLA choose their
algorithms once per process. On the same GPU the tests record up to 0.000005 on
BirdNET 2.4 scores on ``pb`` and up to 0.004 on Perch v2 logits with TensorFlow 2.21.
``TF_DETERMINISTIC_OPS=1``, set the same way, pins TensorFlow's choice, also in the
workers.
