Mac GPU
=======

On a Mac with Apple silicon, ``device="GPU"`` runs one model on the GPU through CoreML:
the official acoustic BirdNET 3.0 model on the ``onnx`` backend in ``fp32``. The path
is :bdg-warning:`experimental` and tested on one machine, an Apple M1 with macOS 15.1.
This page covers its requirements, what each session costs and what to do when the
model does not start.

.. versionadded:: next
   ``device="GPU"`` on a Mac with Apple silicon.

.. _mac-gpu-run:

Run an analysis on the GPU
--------------------------

Pass ``device="GPU"`` and leave ``n_workers`` and ``batch_size`` at their defaults. The
scripts on this page that save a file write it into the folder ``results``, which
must exist:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", device="GPU")
     result.to_csv("results/detections.csv")

``encode`` and ``encode_session`` run on the GPU too. Both defaults differ from those on
the CPU:

* ``n_workers=None`` starts one worker, whatever the memory
  (:ref:`performance-default-workers`): the changelog records that a second one ran
  12 % faster on an M1 for twice the memory. A ``device`` list starts one worker per
  entry, and its GPU entries share the one GPU.
* ``batch_size=None`` means
  :bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` segments per
  batch, the fastest of 1, 8 and 16 on an M1 (a comment in
  ``birdnet.acoustic.inference.memory``). Each batch size gets a conversion of its own
  (`Plan the disk space`_).

birdnet's tests record, on the M1 with ONNX Runtime 1.27, scores up to 0.000023 and
embeddings up to 0.000092 off those of the CPU. To benchmark what ``predict`` runs,
pass ``-w 1 -s 8`` to ``birdnet-benchmark`` (:ref:`benchmarking-gpus`).

.. _mac-gpu-requirements:

Check the requirements
----------------------

For the ``onnx`` backend, creating a session with a GPU ``device`` on a Mac checks
these requirements in this order (:ref:`backends-device-checks`) and raises
:exc:`ValueError` for the first one unmet:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 42 58

   * - Requirement
     - Message otherwise
   * - A Mac with Apple silicon
     - :errmsg:`birdnet runs a Mac's GPU through CoreML, on Apple silicon only.`
   * - Each GPU in ``device`` is ``"GPU"`` or ``"GPU:0"``
     - :errmsg:`a Mac has one GPU, device 'GPU'.`
   * - The official model of ``birdnet.load("acoustic", "3.0", "onnx")`` in ``fp32``,
       the default precision
     - :errmsg:`with the 'onnx' backend, CoreML runs the official acoustic 3.0 model
       in 'fp32' only.`
   * - Segments of 3 s, the default ``segment_size_s``
     - :errmsg:`segment_size_s=… is not available on a Mac's GPU: CoreML runs this
       model with segments of … s only.`
   * - The ``spawn`` start method, birdnet's default (:ref:`processes-start-method`)
     - :errmsg:`on a Mac needs the 'spawn' start method, which is birdnet's default;
       the method in use is '…'.`
   * - An ONNX Runtime that lists ``CoreMLExecutionProvider``
     - :errmsg:`the installed ONNX Runtime … has no '…'.`

On Apple silicon the base install brings ``onnxruntime`` on the Python versions that
:ref:`the installation page <installation-runtimes>` lists, and it has that provider
(1.27.0 lists it), so nothing more needs to be installed. No other model or backend
runs through CoreML (:ref:`support-matrix-devices`); the providers birdnet asks for on
each device are listed in :ref:`the backends reference <backends-onnx>`.

The ``pb`` backend hands a GPU ``device`` to TensorFlow on a Mac as on other systems,
and runs the model on a GPU that TensorFlow lists, as it may with the
``tensorflow-metal`` plugin; that combination was not tested.

.. _mac-gpu-session-start:

Plan for the start of each session
----------------------------------

Entering a session, which ``predict``, ``encode`` and their ``_arrays`` variants do at
every call, first starts the model with CoreML in a process of its own, started with
``spawn``. On the M1 with macOS 15.1, the :doc:`changelog </reference/changelog>`
records how long that takes:

* 2 to 3 s in a usual session;
* about 10 s and 1 GB of disk space the first time, when birdnet converts the model;
* about 8 s once macOS has cleared its copy of the model.

A 10-minute recording took 4.4 s on the GPU there and 7.5 to 9.9 s on the CPU, so a few
minutes of audio are faster on the CPU. For many short analyses, keep one session open:
the start is paid once per ``with`` block, not at each run (:doc:`/apps/sessions`).

The start process opens the model at the session's batch size and segment length, runs
one batch of zeros and fails if CoreML runs none of the model's steps. Only after it
succeeds do the producers and workers start (:ref:`processes-calls`). An ``INFO``
record, :errmsg:`CoreML runs … of … steps of ….`, gives the count
(:ref:`logging-level`). birdnet asks CoreML for the compute units ``CPUAndGPU``, so
CoreML may still run some of its steps on the CPU.

A start fails after :bn-const:`birdnet.core.coreml._START_TIMEOUT_S | int` s. Sessions
entered at the same time start the model one after the other, under
``coreml-v1/.prepare.lock`` (:ref:`cache-locks`).

.. _mac-gpu-disk:

Plan the disk space
-------------------

birdnet converts the model with ONNX Runtime into ``coreml-v1/`` in its app data folder
(:ref:`cache-location`), and macOS builds a copy of its own from that conversion under
``~/Library/Caches``: 690 MiB and 330 MiB for the 3.0 model, by a comment in
``birdnet.core.coreml``. birdnet converts the model once for each model file, batch
size and segment length, and again when the model's path, the ONNX Runtime version or
the value of :func:`platform.version` changes, such as after a macOS update.

A new conversion needs :bn-const:`birdnet.core.coreml._MIN_FREE_BYTES | GiB` free on
the volume of ``coreml-v1`` and, when ``~/Library/Caches`` lies on another volume,
:bn-const:`birdnet.core.coreml._MIN_FREE_CACHE_BYTES | GiB` there. On the volume of
``coreml-v1`` birdnet first makes room by removing earlier conversions for the same
settings and others not used for an hour, if that frees enough. Where room is still
missing, entering the session raises :exc:`RuntimeError`, such as :errmsg:`Preparing
the model for CoreML needs … MiB of free disk space, … MiB are left at ….` An existing
conversion starts whatever space is left.

macOS deletes its copy when the disk runs low, on a nearly full disk within minutes,
and the next start builds it again. After each successful start, birdnet keeps the
three conversions used last and removes the others that have not been used for a day.
With no birdnet process running, ``coreml-v1`` can be deleted: the next session
converts the model again (:ref:`cache-clean-up`).

.. _mac-gpu-failures:

Recover from a failed start
---------------------------

A model that does not start raises :exc:`RuntimeError` when the session is entered,
before any worker starts. The message gives the reason and ends with
:errmsg:`Pass device='CPU' to run on the CPU.` What birdnet does next depends on the
case:

* **An existing conversion fails.** Once macOS's copy is damaged, every start crashes.
  After a crash or an error of the model, birdnet logs the warning :errmsg:`does not
  start; preparing it again in a new folder.` and converts the model again, which makes
  macOS build a new copy. After a kill, a time-out or another error that the start
  process reports, it keeps the conversion the first time and replaces it the second
  time in a row.
* **A new conversion fails.** After a crash birdnet tries one more. Then it refuses
  later sessions at once, for
  :bn-const:`birdnet.core.coreml._RETRY_AFTER_S["crashed"] | duration` after a crash or
  an error of the model and for
  :bn-const:`birdnet.core.coreml._RETRY_AFTER_S["elsewhere"] | duration` after a kill, a
  time-out or another reported error: :errmsg:`That was found in an earlier call and is
  tried again after …, or once the folder … is deleted.` Delete that folder to try
  again sooner.

A start that ends with exit code ``-9`` adds :errmsg:`Memory may have run out.` A worker
that crashes after a good start fails the run as a process that died, and its message
names a damaged macOS copy of the model as one cause (:ref:`errors-process-died`).
Leave the ``with`` block and enter a new session: its start detects a damaged copy and
prepares the model again.

.. _mac-gpu-fallback:

Fall back to the CPU
--------------------

The checks and the start of the model come when the session is created and entered, so
a program can try the GPU there and continue on the CPU, while the errors of its runs
still reach the caller:

.. code-block:: python

   import contextlib

   import birdnet


   def enter_session(model, stack):
     try:
       return stack.enter_context(model.predict_session(device="GPU"))
     except (ValueError, RuntimeError) as error:
       print(f"Analyzing on the CPU: {error}")
       return stack.enter_context(model.predict_session(device="CPU"))


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     with contextlib.ExitStack() as stack:
       session = enter_session(model, stack)
       result = session.run("recordings")
     result.to_csv("results/detections.csv")

After a recorded failure the fallback is immediate. Entering the session already starts
the model once, as :ref:`the start-up check <errors-first-run>` does on other GPUs.
