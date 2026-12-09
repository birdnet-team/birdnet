Mac GPU
=======

On a Mac with Apple silicon, ``device="GPU"`` runs the official acoustic BirdNET 3.0
model on the ``onnx`` backend in ``fp32`` on the GPU through CoreML
(:bdg-warning:`experimental`).

.. versionadded:: 1.7.0
   ``device="GPU"`` on a Mac with Apple silicon.

.. _mac-gpu-run:

Run an analysis on the GPU
--------------------------

Pass ``device="GPU"`` and leave ``n_workers`` and ``batch_size`` at their defaults:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", device="GPU")
     result.to_csv("results/detections.csv")

``encode`` and sessions run on the GPU too. ``n_workers=None`` starts one worker
(:ref:`performance-default-workers`), and ``batch_size=None`` means
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` segments per
batch. Scores are up to 0.000023 off the CPU's. To benchmark what ``predict`` runs,
pass ``-w 1 -s 8`` to ``birdnet-benchmark`` (:ref:`benchmarking-gpus`).

.. _mac-gpu-requirements:

Check the requirements
----------------------

Creating the session raises :exc:`ValueError` unless these hold
(:ref:`backends-device-checks`):

* a Mac with Apple silicon;
* each GPU in ``device`` is ``"GPU"`` or ``"GPU:0"``;
* the official model of ``birdnet.load("acoustic", "3.0", "onnx")`` in ``fp32``, the
  default precision;
* segments of 3 s, the default ``segment_size_s``;
* the ``spawn`` start method, birdnet's default (:ref:`processes-start-method`);
* an ONNX Runtime that lists ``CoreMLExecutionProvider``, as the ``onnxruntime`` of the
  base install does (:ref:`installation-runtimes`).

.. _mac-gpu-session-start:

Plan for the start of each session
----------------------------------

Entering a session, which ``predict`` does at every call, first starts the model in a
process of its own:

* 2 to 3 s in a usual session;
* about 10 s and 1 GB of disk space the first time, when birdnet converts the model;
* about 8 s once macOS has cleared its copy of the model.

A 10-minute recording took 4.4 s on the GPU and 7.5 to 9.9 s on the CPU, so a few
minutes of audio are faster on the CPU. For many short analyses, keep one session open
(:doc:`/apps/sessions`).

CoreML may run some of the model's steps on the CPU; an INFO record gives the count
(:ref:`logging-level`). A start fails after
:bn-const:`birdnet.core.coreml._START_TIMEOUT_S | int` s. Sessions entered at the same
time start the model one after the other (:ref:`cache-locks`).

.. _mac-gpu-disk:

Plan the disk space
-------------------

birdnet converts the model into ``coreml-v1/`` in its app data folder
(:ref:`cache-location`), and macOS builds its own copy from that under
``~/Library/Caches``: 690 MiB and 330 MiB for the 3.0 model. Each model file, batch
size and segment length gets a conversion of its own, and a new one follows a change of
the model's path, the ONNX Runtime version or macOS.

A new conversion needs :bn-const:`birdnet.core.coreml._MIN_FREE_BYTES | GiB` free on
the volume of ``coreml-v1`` and, when ``~/Library/Caches`` lies on another volume,
:bn-const:`birdnet.core.coreml._MIN_FREE_CACHE_BYTES | GiB` there. birdnet first removes
older conversions to make room; otherwise entering the session raises
:exc:`RuntimeError`. It keeps the three conversions used last. macOS deletes its copy
when the disk runs low, and the next start builds it again. With no birdnet process
running, ``coreml-v1`` can be deleted (:ref:`cache-clean-up`).

.. _mac-gpu-failures:

Recover from a failed start
---------------------------

A model that does not start raises :exc:`RuntimeError` when the session is entered,
before any worker starts. After a crash, which a damaged macOS copy causes at every
start, birdnet converts the model again in a new folder, and macOS builds a new copy.
If a new conversion fails too, birdnet refuses later sessions at once, for
:bn-const:`birdnet.core.coreml._RETRY_AFTER_S["crashed"] | duration` after a crash and
:bn-const:`birdnet.core.coreml._RETRY_AFTER_S["elsewhere"] | duration` after a kill or
a time-out; delete the folder that the message names to try again sooner. A start that
ends with exit code ``-9`` may have run out of memory.

A worker that crashes after a good start fails the run (:ref:`errors-process-died`).
Leave the ``with`` block and enter a new session: its start detects a damaged copy and
prepares the model again.

.. _mac-gpu-fallback:

Fall back to the CPU
--------------------

The checks and the start come when the session is created and entered, where a program
can fall back:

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

After a recorded failure the fallback is immediate.
