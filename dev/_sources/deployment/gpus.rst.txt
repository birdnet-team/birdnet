GPUs
====

The ``pb``, ``pt`` and ``onnx`` backends run the acoustic models and the geo model,
which predicts the species expected at a location and week, on an NVIDIA GPU through
CUDA, and ``onnx`` also through DirectML on Windows. The ``tf`` backend runs on the CPU
only. A Mac's GPU takes another path (:doc:`/deployment/mac-gpu`).

.. _gpus-install:

Install a GPU runtime
---------------------

Each backend finds a GPU only through a build of its runtime with GPU support.

.. _gpus-install-pb:

TensorFlow for ``pb``
^^^^^^^^^^^^^^^^^^^^^

On Linux, or in WSL2 on Windows, with the NVIDIA driver installed:

.. code-block:: bash

   pip install "birdnet[and-cuda]"

The extra adds the CUDA libraries that TensorFlow needs. Current TensorFlow releases do
not use an NVIDIA GPU on macOS and native Windows.
`TensorFlow's install guide <https://www.tensorflow.org/install/pip>`_ lists the driver
versions and the setup in WSL2.

.. _gpus-install-onnx:

ONNX Runtime for ``onnx``
^^^^^^^^^^^^^^^^^^^^^^^^^

The GPU builds install into the same folder, ``onnxruntime``, as the CPU build, and
uninstalling one of two installed builds deletes files of both. Remove every build, then
install the one you want:

.. tab-set::

   .. tab-item:: CUDA

      .. code-block:: bash

         pip uninstall -y onnxruntime onnxruntime-gpu
         pip install onnxruntime-gpu

   .. tab-item:: DirectML (Windows)

      .. code-block:: bash

         pip uninstall -y onnxruntime onnxruntime-directml onnxruntime-gpu
         pip install onnxruntime-directml

Run them again after every ``pip install`` that installs or upgrades birdnet: pip does
not count a GPU build as ``onnxruntime``, installs the CPU build over it, and
``pip check`` reports it missing. Where two builds have damaged the install, birdnet
raises and names the command that repairs it. ``onnxruntime-gpu`` needs the CUDA and
cuDNN versions it was built for, which `ONNX Runtime's CUDA requirements
<https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements>`_
list per release.

.. versionchanged:: 1.7.0
   The ``onnx`` backend names the command that repairs an install with two ONNX
   Runtime builds.

.. _gpus-install-pt:

PyTorch for ``pt``
^^^^^^^^^^^^^^^^^^

Install PyTorch first, with the command that
`PyTorch's install selector <https://pytorch.org/get-started/locally/>`_ gives for your
system and CUDA version and ``"torch<2.16"`` in place of ``torch``, then birdnet,
which keeps it. For CUDA 12.8:

.. code-block:: bash

   pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cu128
   pip install "birdnet[pt]"

``birdnet[pt]`` alone leaves the build to pip: the PyTorch wheels on PyPI have no CUDA
support on Windows, and on Linux they are built for one CUDA version, which the driver
must support.

.. versionchanged:: 1.8.0
   birdnet needs PyTorch older than 2.16: PyTorch 2.16 has no ``torch.jit.load``.
   pip replaces a newer PyTorch with a build from PyPI.

.. _gpus-install-check:

Check what the runtimes see
^^^^^^^^^^^^^^^^^^^^^^^^^^^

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

Each runtime must find a GPU, ONNX Runtime as ``CUDAExecutionProvider`` or, on
Windows, ``DmlExecutionProvider``. A listed CUDA provider can still fail to load its
libraries when the model opens.

.. _gpus-run:

Run an analysis on a GPU
------------------------

Pass ``device="GPU"`` and set ``n_workers`` and ``batch_size`` yourself:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", device="GPU", n_workers=1, batch_size=64)
     result.to_csv("results/detections.csv")

``"GPU"`` is the first GPU and ``"GPU:N"`` the GPU with index ``N``
(:ref:`backends-device`). :func:`birdnet.load` takes no device, so one model runs on
the CPU or a GPU as each analysis asks. These official models run on a GPU:

.. bn-support-matrix::
   :backend: pb, pt, onnx
   :columns: model-type, version, backend, precisions, batch, devices

.. _gpus-workers:

Choose workers and a batch size
-------------------------------

Start with one worker per GPU: each worker holds its own copy of the model on its
device, and ``n_workers=None`` does not look at the GPU, so it can start a worker per
CPU core (:ref:`performance-default-workers`). A second worker on the same GPU can keep
it busy while the first works on the CPU: measure it (:ref:`benchmarking-gpus`).

Raise ``batch_size``: its default is 1 outside a Mac, and a GPU runs the whole batch in
one call (:ref:`backends-batches`). A batch too large for the GPU's memory fails the
worker. The BirdNET 3.0 SavedModel (``pb``) takes one segment per batch.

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
"GPU:1"]``. A list may also mix GPUs and the CPU, as in ``["GPU:0", "CPU", "CPU"]``.

.. _gpus-geo-perch:

Run geo models and Perch v2 on a GPU
------------------------------------

A geo model runs in your own process and takes one ``device`` string; a
``predict_session(device="GPU")`` keeps it on the GPU for many queries. In a program
that also runs acoustic analyses on a GPU, run the geo model on ``onnx`` or ``pt``. On
``pb`` it sets ``CUDA_VISIBLE_DEVICES`` in your process and leaves it set
(:ref:`environment-set`), so acoustic workers started later can miss their GPU.

For Perch v2, ``birdnet.load_perch_v2(device="GPU")`` loads the GPU build, which the
first such call downloads. The model does not keep that choice, so pass ``device="GPU"``
to the analysis as well (:doc:`/guides/perch`).

.. _gpus-errors:

Recognize a GPU that cannot be used
-----------------------------------

Where a backend cannot use its GPU, the analysis raises instead of running on the CPU.
An acoustic session raises at its first run, a :exc:`RuntimeError` that carries the
worker's exception (:ref:`errors-failed-run`); a geo model raises :exc:`ValueError`
when its session is entered. The usual causes:

* ``pb``: TensorFlow lists no GPU, or ``N`` of ``"GPU:N"`` is no GPU's index
  (:ref:`backends-device-index`).
* ``pt``: ``torch.cuda.is_available()`` is ``False``, or ``N`` is out of range.
* ``onnx``: no GPU provider, two builds installed, or missing CUDA or cuDNN libraries.
* ``pb``: oneDNN rewrote the model (`Turn off oneDNN for SavedModels`_).
* Any: the GPU's memory is too small. Lower ``batch_size`` or run fewer workers.

:ref:`Troubleshooting <troubleshooting-gpus>` lists the messages. A service can run one
segment of silence right after entering its session to find out at start-up
(:ref:`errors-first-run`). After a failed run, leave the ``with`` block; to continue on
the CPU, create a session with ``device="CPU"`` (:ref:`sessions-recover`).

.. versionchanged:: 1.6.0
   A GPU provider that ONNX Runtime cannot create raises an error instead of letting
   the model run on the CPU, and the ``pb`` backend raises :exc:`ValueError` where
   TensorFlow lists no GPU.

.. _gpus-onednn:

Turn off oneDNN for SavedModels
-------------------------------

Where TensorFlow's oneDNN optimizations are on (:ref:`backends-pb`), they rewrite part
of some SavedModels, the geo 3.0 model among them, into an operation that runs on the
CPU only, and the ``pb`` backend raises :exc:`RuntimeError` on a GPU (:issue:`167`).
Turn them off before the process imports TensorFlow:

.. code-block:: bash

   TF_ENABLE_ONEDNN_OPTS=0 python analyze.py

To set it in :data:`os.environ` instead, do so before you enter an acoustic session,
whose workers inherit it, or, for a geo model, before anything in your process imports
TensorFlow.

.. versionchanged:: 1.6.0
   The error is a :exc:`RuntimeError` that names ``device='CPU'`` and
   ``TF_ENABLE_ONEDNN_OPTS=0``.

.. _gpus-scores:

Compare GPU and CPU scores
--------------------------

On NVIDIA GPUs since the Ampere generation, the runtimes compute ``fp32`` convolutions
in TensorFloat-32 by default: BirdNET 3.0 scores can be up to 0.004 off the CPU's, and
embeddings up to 0.01. Start the program with ``NVIDIA_TF32_OVERRIDE=0`` to compare:
the GPU's ``fp32`` scores then stay within 0.0001 of the CPU's. Two GPU workers can also
differ, because cuDNN and XLA choose their algorithms once per process;
``TF_DETERMINISTIC_OPS=1`` pins TensorFlow's choice.
