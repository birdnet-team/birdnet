Backends and devices
====================

A backend is a model's file format together with the runtime that runs it. You choose
the backend with the third argument of :func:`birdnet.load` and
:func:`birdnet.load_custom`, and the hardware it runs on with the ``device`` argument of
each analysis. This page states what each backend runs on, the full grammar of
``device``, and how a worker uses threads and batches; :doc:`/reference/support-matrix`
lists which combinations exist and their limits.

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

An acoustic analysis runs the model in its worker processes. The geo model, which
predicts the species expected at a location and week, runs in your own process.
:ref:`Processes and the main guard <processes-your-process>` says which process imports
which runtime.

Where the sections below say that opening the model raises an error, such as the
:exc:`ValueError` of a GPU the backend cannot use, an acoustic analysis reports that
error inside the :exc:`RuntimeError` of its run (:ref:`backends-device-checks`).
:ref:`The GPU guide <gpus-install>` has the install commands for each GPU path.

.. _backends-tf:

``tf``: TFLite and the ``library`` argument
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The keyword argument ``library`` chooses the interpreter that runs a ``tf`` file. It is
accepted with ``backend="tf"`` only:

``"tflite"`` (the default)
   The TFLite interpreter that is part of TensorFlow. It needs TensorFlow
   (``birdnet[tf]``).

``"litert"``
   The interpreter of the ``ai-edge-litert`` package, which the base install brings on
   the platforms and Python versions that
   :ref:`the installation page <installation-runtimes>` lists. It does not import
   TensorFlow.

This script runs BirdNET 2.4 with LiteRT. Create a folder ``results`` before you run it:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     # LiteRT runs the file, so this needs no TensorFlow.
     model = birdnet.load("acoustic", "2.4", "tf", library="litert")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv")

The official models on this backend, and the runtime each library needs:

.. bn-support-matrix::
   :backend: tf
   :columns: model-type, version, precisions, library, runtime

:func:`~birdnet.load_custom` takes the same models and libraries, and
:func:`birdnet.inspect_custom_tflite` the same ``library`` argument with the same
default. :ref:`The support matrix <support-matrix-geo-3-0-tf>` explains the TensorFlow
versions of the geo 3.0 model.

Both interpreters run on the CPU only, so every ``device`` entry must be ``"CPU"``
exactly. birdnet creates every interpreter with one thread.

The interpreter runs a file with one of two kinds of kernels:

* its XNNPACK delegate: the acoustic ``fp32`` files (BirdNET 2.4, BirdNET 3.0 and custom
  classifiers) and the BirdNET 2.4 ``fp16`` files;
* its builtin kernels: the BirdNET 2.4 ``int8`` files, the BirdNET 3.0 ``fp16`` files
  and the geo models.

Scores from the two kinds of kernels differ by float noise. XNNPACK lets an analysis
read only the outputs of a file, so where an analysis reads another tensor, such as the
embeddings of a BirdNET 2.4 file, birdnet opens the file again without it. Each worker
holds an extra copy of the weights for XNNPACK (:ref:`performance-backends`).

.. versionchanged:: 1.6.0
   XNNPACK runs the files listed above.

.. _backends-pb:

``pb``: TensorFlow SavedModels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``pb`` backend loads a SavedModel folder with TensorFlow, which needs
``birdnet[tf]``, and places it on the device. The official models on this backend:

.. bn-support-matrix::
   :backend: pb
   :columns: model-type, version, precisions

:func:`~birdnet.load_custom` takes the same models, the Raven exports of custom
classifiers included, and :func:`~birdnet.load_perch_v2` loads Perch v2 on this backend
(:doc:`/reference/support-matrix`).

birdnet chooses the device through ``CUDA_VISIBLE_DEVICES`` in the process that opens
the model, replacing any value that process inherited:

* On the CPU it sets the variable to an empty string, so that TensorFlow does not take
  a GPU it finds.
* On ``"GPU:N"`` it sets the variable to ``N`` before TensorFlow looks for GPUs, runs on
  the GPU that TensorFlow then lists, and turns on TensorFlow's memory growth for it.
  If TensorFlow lists no GPU, which is also the case when it cannot load its CUDA
  libraries, opening the model raises :exc:`ValueError`. Outside macOS its message ends
  with :errmsg:`Also ensure that birdnet is installed with GPU support (pip install
  birdnet[and-cuda]).`

The variable stays set in that process, which for a geo model is your own
(:ref:`environment-set`).

On a GPU, TensorFlow's oneDNN optimizations can rewrite part of a SavedModel into an
operation that has no GPU kernel. They do so with the geo 3.0 model wherever they are
on, which is TensorFlow's default under Linux on CPUs with VNNI, AVX-512 BF16 or AMX.
Running the model then raises :exc:`RuntimeError` (:errmsg:`SavedModel '…' cannot run
on a GPU while TensorFlow's oneDNN optimizations are on`). Run the model on the CPU, or
turn the optimizations off with ``TF_ENABLE_ONEDNN_OPTS=0`` before the process that
runs the model imports TensorFlow (:ref:`the GPU guide <gpus-onednn>` says where to set
it).

.. _backends-pt:

``pt``: TorchScript
^^^^^^^^^^^^^^^^^^^

The ``pt`` backend loads a TorchScript file with PyTorch (``birdnet[pt]``), onto the CPU
or a CUDA GPU, and runs it in inference mode. The official models on this backend:

.. bn-support-matrix::
   :backend: pt
   :columns: model-type, version, precisions

:func:`~birdnet.load_custom` takes the same models.

``"GPU:N"`` selects the PyTorch device ``cuda:N``. Opening the model raises
:exc:`ValueError` if PyTorch reports no CUDA, or if ``N`` is not below its count of CUDA
devices (:errmsg:`Requested GPU index … is out of range for … available CUDA
device(s).`). birdnet never uses Apple's MPS, so on a Mac every GPU device raises
:exc:`ValueError` when the model is opened.

.. _backends-onnx:

``onnx``: ONNX Runtime
^^^^^^^^^^^^^^^^^^^^^^

The ``onnx`` backend opens an ONNX file in an ONNX Runtime session. The official models
on this backend:

.. bn-support-matrix::
   :backend: onnx
   :columns: model-type, version, precisions

:func:`~birdnet.load_custom` takes the same models. The device decides which execution
providers birdnet asks ONNX Runtime for:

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
       Runtime lists it, else ``DmlExecutionProvider`` (DirectML) with ``device_id``
       ``N`` if it lists that; each followed by ``CPUExecutionProvider``
   * - ``"GPU"``, ``"GPU:0"`` on a Mac with Apple silicon
     - ``CoreMLExecutionProvider``, followed by ``CPUExecutionProvider``, for the
       official acoustic 3.0 model in ``fp32``, under the conditions that
       :ref:`the support matrix <support-matrix-devices>` lists. Any other ``onnx``
       model raises :exc:`ValueError`.

With a GPU device, opening the model raises :exc:`ValueError` in two cases:

* The installed ONNX Runtime lists neither the CUDA nor the DirectML provider. Outside
  macOS the message begins with :errmsg:`No ONNX Runtime GPU execution provider found`.
* ONNX Runtime cannot create the provider it is asked for. ONNX Runtime does not fail
  then: it builds the session on the CPU. birdnet checks which provider the session got
  and raises instead of running the analysis on the CPU.

The CUDA and DirectML providers come with other ONNX Runtime builds than the
``onnxruntime`` of the base install, such as ``onnxruntime-gpu``;
:ref:`the GPU guide <gpus-install-onnx>` shows how to install one.
:doc:`/deployment/mac-gpu` describes the CoreML path, which is
:bdg-warning:`experimental`.

.. versionchanged:: 1.6.0
   A GPU provider that ONNX Runtime cannot create raises an error.

.. versionadded:: next
   ``device="GPU"`` on a Mac with Apple silicon runs the official acoustic 3.0 ``onnx``
   model in ``fp32`` through CoreML.

.. _backends-device:

The ``device`` argument
-----------------------

Every analysis method of the acoustic and geo models takes ``device``, and every one
defaults to ``"CPU"``. The acoustic models also take a list, with one entry per worker:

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

Names are case-sensitive: birdnet tests whether a name contains ``CPU`` or ``GPU``, so
``"cpu"``, ``"cuda:0"`` and ``"mps"`` raise :exc:`ValueError`
(:errmsg:`device must contain 'CPU' or 'GPU'`). A value that is neither a string nor a
list of strings, a tuple included, raises :exc:`TypeError`. The ``tf`` backend accepts
``"CPU"`` exactly, also in every entry of a list.

.. _backends-device-checks:

When the device is checked
^^^^^^^^^^^^^^^^^^^^^^^^^^

The checks above run when the session is created, before any process starts: at the
start of ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays``, and in
``predict_session`` and ``encode_session``. This script tries four values without
running an analysis:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     for device in ("CPU", "CPU:0", "cpu", ["CPU", "CPU"]):
       try:
         model.predict_session(device=device, n_workers=1)
       except (TypeError, ValueError) as error:
         print(f"{device!r}: {error}")
       else:
         print(f"{device!r}: accepted")

.. code-block:: text

   'CPU': accepted
   'CPU:0': accepted
   'cpu': device must contain 'CPU' or 'GPU'
   ['CPU', 'CPU']: length of device list (2) must match number of workers (1)

On a Mac, an acoustic model on the ``onnx`` backend also refuses at that moment, with
:exc:`ValueError`, a GPU request that CoreML cannot run;
:ref:`the support matrix <support-matrix-devices>` lists the conditions.

Otherwise, whether a GPU can be used shows only when the runtime opens the model, which
raises the errors the backend sections name:

* An acoustic session starts its workers when you enter it, and each worker opens the
  model in its own process; entering does not wait for them. A worker that fails ends
  the session's first run, which raises :exc:`RuntimeError` with the worker's error in
  its message; :ref:`Error handling <errors-first-run>` describes that error.
* On a Mac's GPU, entering the session first starts the model in a process of its own
  and raises :exc:`RuntimeError` there if it does not start (:ref:`mac-gpu-failures`).
* A geo model opens the model in your process when you enter its session, and the error
  is raised there.

The support matrix lists what fails at each of these moments
(:ref:`support-matrix-checks`).

.. versionchanged:: 1.6.0
   The form of ``device``, the ``tf`` backend's CPU-only rule and the length of a
   device list are checked when the session is created.

.. _backends-device-index:

What the index selects
^^^^^^^^^^^^^^^^^^^^^^

The ``N`` of ``"GPU:N"`` goes to the runtime:

* ``pb``: ``CUDA_VISIBLE_DEVICES`` is set to ``N`` in the process that opens the model,
  replacing an inherited value (:ref:`pb <backends-pb>`). birdnet does not check the
  index itself: on a machine with CUDA GPUs, where ``N`` is not the index of one of
  them, TensorFlow lists no GPU, and opening the model raises the :exc:`ValueError` of
  a missing GPU (:errmsg:`No GPU found! Please check your TensorFlow installation`),
  whose advice to install birdnet with GPU support does not apply. This case follows
  from the code and was not run.
* ``pt``: the PyTorch device ``cuda:N``.
* ``onnx``: the ``device_id`` option of the CUDA or DirectML provider. birdnet does not
  check the index itself. With the CUDA provider, an index that does not exist makes
  ONNX Runtime either build the session on the CPU, which raises
  (:ref:`onnx <backends-onnx>`), or fail to build it, which raises :exc:`ValueError`
  with :errmsg:`Failed to load model '…' using 'onnxruntime'. Ensure it is a valid ONNX
  model.`: a message that names the file, not the device.
* ``onnx`` on a Mac's GPU: only ``"GPU"`` and ``"GPU:0"`` are accepted
  (:errmsg:`a Mac has one GPU, device 'GPU'.`).

.. _backends-device-list:

Several workers and devices
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A list gives each worker its own device, so one session can use several GPUs, or a GPU
and the CPU. Repeat an entry to run several workers on one device; on a GPU, each of
them loads its own copy of the model. The list must have as many entries as
``n_workers``, or :exc:`ValueError` is raised (:errmsg:`length of device list (…) must
match number of workers (…)`); with ``n_workers=None`` the session starts one worker
per entry. :ref:`The GPU guide <gpus-several>` shows a session on two GPUs.

.. _backends-device-geo-perch:

Geo models and Perch v2
^^^^^^^^^^^^^^^^^^^^^^^

A geo model runs in your process, so its ``predict`` and ``predict_session`` take a
single string: a list raises :exc:`TypeError` (:errmsg:`device must be a string`), a
name without ``CPU`` or ``GPU`` raises :exc:`ValueError` (:errmsg:`device name must
contain 'CPU' or 'GPU'`). The ``tf`` backend accepts ``"CPU"`` exactly. A GPU that the
backend cannot use raises :exc:`ValueError` when you enter the session, which
``predict`` does at its start. A geo model has no CoreML path, so on a Mac the ``onnx``
and ``pt`` backends raise for every GPU device.

.. versionchanged:: next
   A geo model on the ``tf`` backend raises :exc:`ValueError` for a device other than
   ``"CPU"`` when the session is created.

:func:`birdnet.load_perch_v2` has a ``device`` argument of its own, ``"CPU"`` or
``"GPU"``, which chooses which of two builds of the model is downloaded and loaded. The
model does not keep that choice: its analysis methods take ``device`` as the other
acoustic models do, ``"CPU"`` by default, and do not compare it with the build. Pass
the same device to both, as :ref:`the Perch v2 guide <perch-load>` does.

.. _backends-threads:

Threads
-------

Each worker is a process of its own, and birdnet sets the threads of its runtime when
the worker runs on the CPU:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Backend
     - Threads of a worker on the CPU
   * - ``tf``
     - one interpreter thread
   * - ``onnx``
     - its share of the cores, as ONNX Runtime's ``intra_op_num_threads``
   * - ``pt``
     - its share of the cores, through ``torch.set_num_threads``
   * - ``pb``
     - its share of the cores, as the size of TensorFlow's intra-op and inter-op
       thread pools

On a GPU, birdnet sets no thread count, so the runtime uses its default.

On the ``tf`` backend, a session runs as many models at once as it has workers. On the
other backends, a CPU worker's share is ``max(1, cores // n)``, where ``n`` is the
number of workers whose device is a CPU. On 8 physical cores:

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 30 14 14 14 14 14

   * - CPU workers
     - 1
     - 2
     - 3
     - 4
     - 8
   * - Threads each
     - 8
     - 4
     - 2
     - 2
     - 1

A worker has one thread as soon as there are more CPU workers than half the cores.

The cores are counted with ``psutil.cpu_count(logical=False)``, or 1 if psutil cannot
tell: every physical core of the machine, efficiency cores included (8 on an Apple M1).
birdnet does not read the process's CPU affinity or a container's CPU quota here, so on
part of a node the ``onnx``, ``pt`` and ``pb`` workers can run more threads than the
job has cores (:ref:`clusters-size`). Under the ``fork`` start method, a ``pb`` worker
whose TensorFlow your process had already started keeps the thread pools TensorFlow
started with.

A geo model runs in your process, where birdnet sets no thread count, except the one
thread of a ``tf`` interpreter.

Processes that birdnet starts with ``spawn``, its default start method, also start with
``OPENBLAS_NUM_THREADS=1`` unless you set the variable yourself
(:ref:`environment-set`).

.. versionchanged:: 1.3.1
   CPU workers of the ``onnx``, ``pt`` and ``pb`` backends use their share of the
   cores instead of one thread per core each.

.. _backends-batches:

Batches
-------

``batch_size`` sets how many segments the producers put into one batch; a worker takes
one batch at a time and passes it to its backend. The BirdNET 2.4 and Perch v2 methods
default to ``1``. The BirdNET 3.0 methods default to ``None``, which means 1, or
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` when a
``device`` entry names a GPU on a Mac (at most the export's static batch).

What a backend does with a batch depends on the device:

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
     - one segment at a time when the worker has one thread, else the whole batch
     - the whole batch, filled up to the largest batch so far
   * - ``pt``, ``pb``
     - the whole batch
     - the whole batch

The ``tf`` backends and a single-threaded ``onnx`` worker run a batch one segment at a
time. On one thread a model gains nothing from a batch, and with a worker on every core
the larger activations of a batch fall out of the caches the workers share.

On a GPU, the ``onnx`` backend fills a batch that is shorter than the largest one the
worker has run so far with copies of its last segment, and drops the results of the
copies. The padding keeps the input shape the same: the CUDA provider sets the model's
convolutions up again whenever the input shape changes, and a run ends with one short
batch per producer. A session on a Mac's GPU runs every batch at the ``batch_size`` it
prepared the model for.

Some exports have a static batch dimension of 1, and a larger ``batch_size`` raises
:exc:`ValueError` when the session is created. The Batch size columns of
:ref:`support-matrix-official-limits` and :ref:`support-matrix-custom-limits` list
them. :ref:`The performance guide <performance-batch-size>` says which batch sizes pay
off.

.. versionchanged:: 1.6.0
   The ``tf`` backends and single-threaded ``onnx`` workers run a batch one segment at
   a time on the CPU, and ``onnx`` fills short batches on a GPU.

.. versionchanged:: next
   The BirdNET 3.0 methods default to ``batch_size=None``.
