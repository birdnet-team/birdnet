Backends and devices
====================

A backend is a model's file format together with the runtime that runs it, chosen by
the third argument of :func:`birdnet.load` and :func:`birdnet.load_custom`. The
``device`` argument of each analysis chooses the hardware.
:doc:`/reference/support-matrix` lists the combinations and their limits.

.. _backends-overview:

The four backends
-----------------

.. list-table::
   :header-rows: 1
   :widths: 10 24 28 38

   * - Backend
     - Model file
     - Runtime
     - Devices
   * - ``tf``
     - a TFLite file (``.tflite``)
     - TensorFlow's TFLite interpreter, or LiteRT
     - the CPU
   * - ``pb``
     - a TensorFlow SavedModel folder
     - TensorFlow
     - the CPU, or a GPU that TensorFlow lists
   * - ``pt``
     - a TorchScript file (``.pt``)
     - PyTorch
     - the CPU, or a CUDA GPU
   * - ``onnx``
     - an ONNX file (``.onnx``)
     - ONNX Runtime
     - the CPU, or a GPU through CUDA or DirectML; on a Mac with Apple silicon, the
       GPU through CoreML for one model

An acoustic analysis runs the model in its worker processes, the geo model, which
predicts the species expected at a location and week, in your own process
(:ref:`processes-your-process`).

.. _backends-tf:

``tf``: TFLite and the ``library`` argument
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``library``, accepted with ``backend="tf"`` only and also by
:func:`~birdnet.load_custom` and :func:`birdnet.inspect_custom_tflite`, chooses the
interpreter: ``"tflite"``, the default, is part of TensorFlow (``birdnet[tf]``);
``"litert"`` is the ``ai-edge-litert`` package of the base install
(:ref:`installation-runtimes`), which does not import TensorFlow.

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     # LiteRT runs the file, so this needs no TensorFlow.
     model = birdnet.load("acoustic", "2.4", "tf", library="litert")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv")

.. bn-support-matrix::
   :backend: tf
   :columns: model-type, version, precisions, library, runtime

Both interpreters run on the CPU only, with one thread. The XNNPACK delegate runs the
acoustic ``fp32`` files and the BirdNET 2.4 ``fp16`` files, the builtin kernels the
others; their scores differ by float noise. XNNPACK costs each worker an extra copy of
the weights (:ref:`performance-backends`).

.. versionchanged:: 1.6.0
   XNNPACK runs the files listed above.

.. _backends-pb:

``pb``: TensorFlow SavedModels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

TensorFlow (``birdnet[tf]``) loads a SavedModel folder. Perch v2 and the Raven exports
of custom classifiers run here too.

.. bn-support-matrix::
   :backend: pb
   :columns: model-type, version, precisions

birdnet sets ``CUDA_VISIBLE_DEVICES`` in the process that opens the model (empty on
the CPU, ``N`` on ``"GPU:N"``), replacing an inherited value, and leaves it set
(:ref:`environment-set`). On a GPU it turns on TensorFlow's memory growth. Where
TensorFlow lists no GPU, as when it cannot load CUDA, opening the model raises
:exc:`ValueError` (:ref:`gpus-install`).

The geo 3.0 model raises :exc:`RuntimeError` on a GPU while TensorFlow's oneDNN
optimizations are on, their default under Linux on CPUs with VNNI, AVX-512 BF16 or AMX.
Set ``TF_ENABLE_ONEDNN_OPTS=0`` before TensorFlow is imported (:ref:`gpus-onednn`).

.. _backends-pt:

``pt``: TorchScript
^^^^^^^^^^^^^^^^^^^

PyTorch (``birdnet[pt]``) loads a TorchScript file onto the CPU or a CUDA GPU and runs
it in inference mode.

.. bn-support-matrix::
   :backend: pt
   :columns: model-type, version, precisions

A GPU device raises :exc:`ValueError` when PyTorch reports no CUDA. birdnet never uses
Apple's MPS, so on a Mac every GPU device raises.

On the CPU, an acoustic 3.0 model, a custom one too, is frozen with
``torch.jit.freeze`` when it loads, which adds about 0.2 s to the load and makes a
worker faster; scores and embeddings move by float noise. A model that cannot be
frozen runs as loaded, and the session log records
:errmsg:`could not be frozen and runs as exported` (:ref:`logging-session-logs`).

.. versionchanged:: 1.7.0
   An acoustic 3.0 model is frozen when it loads on the CPU.

.. _backends-onnx:

``onnx``: ONNX Runtime
^^^^^^^^^^^^^^^^^^^^^^

ONNX Runtime opens an ONNX file with the execution providers that the device selects.

.. bn-support-matrix::
   :backend: onnx
   :columns: model-type, version, precisions

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Device
     - Providers
   * - ``"CPU"``, ``"CPU:N"``
     - ``CPUExecutionProvider``
   * - ``"GPU"``, ``"GPU:N"``
     - ``CUDAExecutionProvider`` with ``device_id`` ``N`` if the installed ONNX
       Runtime lists it, else ``DmlExecutionProvider`` (DirectML); each followed by
       ``CPUExecutionProvider``
   * - ``"GPU"``, ``"GPU:0"`` on a Mac with Apple silicon
     - ``CoreMLExecutionProvider``, then ``CPUExecutionProvider``, for the official
       acoustic 3.0 model in ``fp32`` only (:ref:`mac-gpu-requirements`)

A GPU device raises :exc:`ValueError` when ONNX Runtime lists neither GPU provider
(:errmsg:`No ONNX Runtime GPU execution provider found`) or cannot create the one asked
for. The base install's ``onnxruntime`` has neither; install a build such as
``onnxruntime-gpu`` (:ref:`gpus-install-onnx`).
:doc:`/deployment/mac-gpu` describes the :bdg-warning:`experimental` CoreML path.

.. versionchanged:: 1.6.0
   A GPU provider that ONNX Runtime cannot create raises an error.

.. versionadded:: 1.7.0
   ``device="GPU"`` on a Mac with Apple silicon runs the official acoustic 3.0 ``onnx``
   model in ``fp32`` through CoreML.

.. _backends-device:

The ``device`` argument
-----------------------

Every analysis method of the acoustic and geo models takes ``device``, ``"CPU"`` by
default:

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Form
     - Accepted by
     - Meaning
   * - ``"CPU"``
     - every backend
     - the CPU
   * - ``"CPU:N"``
     - ``pb``, ``pt``, ``onnx``
     - the CPU; ``N`` is not read
   * - ``"GPU"``
     - ``pb``, ``pt``, ``onnx``
     - the first GPU, the same as ``"GPU:0"``
   * - ``"GPU:N"``
     - ``pb``, ``pt``, ``onnx``
     - the GPU with index ``N``; on a Mac's GPU, ``N`` must be 0
   * - a list of these
     - acoustic models
     - entry *i* is the device of worker *i*

Names are case-sensitive: ``"cpu"``, ``"cuda:0"`` and ``"mps"`` raise :exc:`ValueError`
(:errmsg:`device must contain 'CPU' or 'GPU'`). Any other type than a string or a list
of strings raises :exc:`TypeError`.

.. _backends-device-checks:

When the device is checked
^^^^^^^^^^^^^^^^^^^^^^^^^^

The form, the ``tf`` backend's CPU-only rule, the length of a list and, on a Mac, the
conditions of the CoreML path are checked when the session is created, before any
process starts. Whether a GPU can be used shows when the model is opened:

* acoustic: in each worker, after the session is entered without waiting for it; the
  first run raises :exc:`RuntimeError` with the worker's error
  (:ref:`errors-first-run`);
* acoustic on a Mac's GPU: on entering the session, which starts the model in a process
  of its own (:ref:`mac-gpu-failures`);
* geo: on entering the session, in your process.

.. versionchanged:: 1.6.0
   The form of ``device``, the ``tf`` backend's CPU-only rule and the length of a
   device list are checked when the session is created.

.. _backends-device-index:

What the index selects
^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 18 82

   * - Backend
     - ``"GPU:N"``
   * - ``pb``
     - ``CUDA_VISIBLE_DEVICES=N``. birdnet does not check ``N``: an index with no GPU
       raises the :exc:`ValueError` of a missing GPU, whose install advice does not
       apply.
   * - ``pt``
     - ``cuda:N``. An index out of range raises :exc:`ValueError`
       (:errmsg:`Requested GPU index … is out of range for … available CUDA
       device(s).`).
   * - ``onnx``
     - The provider's ``device_id``. birdnet does not check ``N``: with CUDA, an index
       with no GPU raises :exc:`ValueError`, possibly one that names the model file
       instead of the device.

.. _backends-device-list:

Several workers and devices
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A list gives each worker its own device: several GPUs, or a GPU and the CPU, in one
session. A repeated entry puts several workers, each with its own copy of the model, on
one device. The list needs one entry per worker; with ``n_workers=None`` the session
starts one per entry (:ref:`gpus-several`).

.. _backends-device-geo-perch:

Geo models and Perch v2
^^^^^^^^^^^^^^^^^^^^^^^

A geo model takes a single string; a list raises :exc:`TypeError`. It has no CoreML
path.

.. versionchanged:: 1.7.0
   A geo model on the ``tf`` backend raises :exc:`ValueError` for a device other than
   ``"CPU"`` when the session is created.

The ``device`` of :func:`birdnet.load_perch_v2`, ``"CPU"`` or ``"GPU"``, only chooses
which of two builds is downloaded. Its analysis methods take their own ``device``,
``"CPU"`` by default: pass the same to both (:ref:`perch-load`).

.. _backends-threads:

Threads
-------

Threads of a worker on the CPU; on a GPU, birdnet sets none:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Backend
     - Threads
   * - ``tf``
     - one interpreter thread
   * - ``onnx``
     - its share of the cores, as ONNX Runtime's ``intra_op_num_threads``
   * - ``pt``
     - its share of the cores, through ``torch.set_num_threads``
   * - ``pb``
     - its share of the cores, as the size of TensorFlow's intra-op and inter-op
       thread pools

The share is ``max(1, cores // n)``, where ``n`` is the number of workers whose device
is a CPU: on 8 physical cores, 3 CPU workers get 2 threads each, and 5 get one each
and leave 3 cores idle, which the default worker count of ``onnx`` avoids
(:ref:`performance-default-workers`).
``cores`` is ``psutil.cpu_count(logical=False)``, or 1 if psutil cannot tell,
efficiency cores included. CPU affinity and container quotas are not read
(:ref:`clusters-size`).

A geo model in your process gets none either, except the one thread of a ``tf``
interpreter. Processes started with ``spawn`` get ``OPENBLAS_NUM_THREADS=1`` unless you
set it (:ref:`environment-set`).

.. versionchanged:: 1.3.1
   CPU workers of the ``onnx``, ``pt`` and ``pb`` backends use their share of the
   cores instead of one thread per core each.

.. _backends-batches:

Batches
-------

``batch_size`` is the number of segments in a batch, which a worker passes to its
backend at once. It defaults to ``1`` for BirdNET 2.4 and Perch v2, and to ``None`` for
BirdNET 3.0: 1, or
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` when a
``device`` entry names a GPU on a Mac (at most the export's static batch).

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - Backend
     - On the CPU
     - On a GPU
   * - ``tf``
     - one segment at a time
     - –
   * - ``onnx``
     - with one thread, one segment at a time; with several, one segment on each
       thread, from the first batch that has a segment for every thread
     - the whole batch, filled up to the largest batch so far
   * - ``pt``
     - with one thread, one segment at a time; with several, one segment on each
       thread
     - the whole batch
   * - ``pb``
     - the whole batch
     - the whole batch

``onnx`` on a GPU pads a short batch with copies of its last segment and drops their
results, because the CUDA provider sets the model up again for every new input shape.
On a Mac's GPU every batch runs at the ``batch_size`` the model was prepared for.

An export with a static batch dimension of 1 refuses a larger ``batch_size`` with
:exc:`ValueError` when the session is created (:ref:`support-matrix-official-limits`,
:ref:`support-matrix-custom-limits`). :ref:`performance-batch-size` says which sizes
pay off.

.. versionchanged:: 1.6.0
   The ``tf`` backends and single-threaded ``onnx`` workers run a batch one segment at
   a time on the CPU, and ``onnx`` fills short batches on a GPU.

.. versionchanged:: 1.7.0
   The BirdNET 3.0 methods default to ``batch_size=None``, and an ``onnx`` worker with
   several threads runs the segments of a batch in parallel, where it ran the batch as
   one. So does a ``pt`` worker on the CPU, and one with a single thread runs them one
   at a time.
