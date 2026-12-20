Throughput and memory
=====================

An acoustic analysis runs the model in worker processes. Memory decides how many
workers fit, and the workers decide how fast the analysis runs. The geo model, which
predicts the species expected at a location and week, runs in your process, so this
page does not apply to it.

.. _performance-session:

Count what a session holds
--------------------------

A session holds ``n_workers`` worker processes, each with the runtime, a copy of the
model and one batch; ``n_producers`` producer processes, planned at
:bn-const:`birdnet.acoustic.inference.memory._PRODUCER_RESERVE_BYTES | MiB` plus the
batch each builds; a ring of ``n_workers * (1 + prefetch_ratio)`` slots of
``batch_size`` segments in shared memory; and, with ``show_stats``, a tracker process.
Each worker loads the model at the start, which ``predict`` pays at every call and a
session once (:doc:`/apps/sessions`). The defaults:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: n_producers, n_workers, batch_size, prefetch_ratio

.. _performance-default-workers:

Check the default worker count
------------------------------

With ``n_workers=None``, the session picks the count when it is created:

1. A ``device`` list: one worker per entry.
2. On a Mac, a ``device`` string that names a GPU: one worker
   (:doc:`/deployment/mac-gpu`).
3. For ``onnx`` on a CPU with 2 to
   :bn-const:`birdnet.acoustic.inference.memory._ONE_WORKER_MAX_CORES | int` physical
   cores and a ``batch_size`` of
   :bn-const:`birdnet.acoustic.inference.memory._ONE_WORKER_ROWS_PER_CORE | int`
   segments per core or more: one worker, unless ``prefetch_ratio`` is 0. It has every
   core as a thread and runs a segment of the batch on each, on one copy of the model
   (:ref:`backends-batches`, :ref:`performance-batch-size`).
4. Otherwise the largest count whose estimated peak memory fits, at most the number of
   physical CPU cores and at least one, even when one does not fit.
5. For ``onnx`` on a CPU, half the number of cores in place of a count from step 4
   that is larger than that but smaller than
   :bn-const:`birdnet.acoustic.inference.memory._ONE_THREAD_SHARE` of the cores, if
   half fits too. Such a count gives every worker one thread and leaves the other
   cores idle (:ref:`backends-threads`): on 12 cores, 6 workers with 2 threads each
   start where 7, 8 or 9 fit. On a CPU with fast and slow cores, half the cores ran
   1 to 3 % slower than three quarters of them with one thread each; pass
   ``n_workers`` to choose that count yourself.

.. versionchanged:: 1.4.0
   The count fits the available memory; it was one worker per physical core.

.. versionchanged:: 1.6.0
   A ``device`` list starts one worker per entry.

.. versionchanged:: 1.7.0
   On a Mac, ``device="GPU"`` starts one worker.

.. versionchanged:: 1.8.0
   ``onnx`` on a CPU starts half the number of cores in place of a count that leaves
   more than a fifth of the cores idle.

.. versionchanged:: 1.8.0
   ``onnx`` on a CPU starts one worker for a large batch (step 3); it started the
   count that fitted.

The estimate takes the available memory, less
:bn-const:`birdnet.acoustic.inference.memory._PARENT_RESERVE_BYTES | MiB` for your
process and a reserve per producer, times
:bn-const:`birdnet.acoustic.inference.memory._PLANNING_FRACTION`, and divides it by
what one worker and its ring slots cost:

.. bn-worker-costs::
   :caption: Estimated peak memory of one worker: base + model size factor × model
      size on disk + segments in the model at once × per segment.

A worker that has fewer segments in the model at once than the batch holds
(:ref:`backends-batches`) is planned with one more ring slot. On Windows, a ``tf``
worker with ``library="tflite"`` is planned with one more copy of the model file.

.. versionchanged:: 1.7.0
   ``fp16`` models and, on Windows, TensorFlow's interpreter are planned with the
   memory their workers were measured to hold; the plan was too low before. A CPU
   worker of the ``tf``, ``onnx`` and ``pt`` backends is planned with the segments it
   has in the model at once, where the whole batch was counted, so a run with a larger
   ``batch_size`` can start more workers.

Available memory is what ``psutil.virtual_memory()`` reports or, under a tighter cgroup
memory limit, that limit minus what the cgroup uses. The session logs its choice at
INFO through the ``birdnet`` logger, once a handler is added
(:ref:`logging-see-records`):

.. code-block:: python

   import logging

   import birdnet

   if __name__ == "__main__":
     birdnet.get_package_logger().addHandler(logging.StreamHandler())
     model = birdnet.load("acoustic", "3.0", "onnx")
     # Creating the session decides n_workers; its processes start only in `with`.
     session = model.predict_session()

.. code-block:: text

   n_workers defaulted to 3 (8 would need ~4224 MiB): 2271 MiB available (host); 90 % of what is left after 256 MiB for the parent and 1 producer goes to workers of ~528 MiB each (onnx backend, 329 MiB model, batch size 1, 2 ring slots of 0.4 MiB).

.. _performance-n-workers:

Set ``n_workers`` yourself
--------------------------

A number skips the memory estimate:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # A job given 4 cores: one worker per core, whatever the machine has.
     result = model.predict("recordings", n_workers=4)
     result.to_csv("results/detections.csv")

Pass a number, from 1 to the logical CPU cores, where the estimate cannot know the
limit:

* under a scheduler, since it counts every core of the machine (:ref:`clusters-size`);
* on a GPU, whose memory it does not see (:ref:`gpus-workers`);
* for Perch v2, which was not measured;
* for sessions open at the same time (:ref:`sessions-several`);
* when workers are killed for lack of memory (:ref:`errors-process-died`), on Windows
  also with ``WinError 1455``: enlarge the page file or run fewer workers.

With more workers than physical cores, each CPU worker runs one thread
(:ref:`backends-threads`): measure whether that pays off. Your own thread pools and
other analyses compete with the workers for the cores.

.. _performance-result:

Estimate the memory of the result
---------------------------------

The result grows in your process, outside the estimate. Its arrays have one row per
input, unreadable inputs included, and every row is as long as the longest input:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Result
     - Bytes per input and segment
   * - Predictions
     - ``top_k * 7``: a class id as uint16, a score as float32 and a mask as bool
   * - Predictions, ``half_precision=True``
     - ``top_k * 5``: the scores as float16
   * - Embeddings
     - ``emb_dim * 5``: the values as float32 and a bool mask of the same width
   * - Embeddings, ``half_precision=True``
     - ``emb_dim * 3``: the values as float16

With ``top_k=None``, ``top_k`` is the number of detections in the segment that has the
most (:ref:`scores-top-k`). BirdNET 3.0 embeddings have 1,280 values
(:ref:`models-facts`). The longest input has ``ceil(duration / hop)`` segments,
with a hop of ``(segment length - overlap_duration_s) * speed`` seconds. With BirdNET
3.0 and ``top_k=5``, the predictions of 9,999 one-hour recordings take 0.39 GiB; one
24-hour recording in the same run makes every row 28,800 segments long, and the result
9.4 GiB.

The peak is higher: growing arrays are copied, so your process can hold up to twice
their final size; with ``top_k=None`` they are up to twice as wide during the run as in
the result; with ``max_audio_duration_min`` set, plan with the segments of that
duration; and each export builds a table beside the arrays.
:attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` reports the size of a
finished result. To keep it small:

* Save each file in ``on_file_complete`` and pass ``keep_result=False``: the run
  then builds no combined result (:ref:`per-file-results-only`).
* Pass the inputs to one session in chunks, save each result and ``del`` it before the
  next run, as ``analyze.py`` of :ref:`the cluster guide <clusters-job>` does.
* Group recordings by duration, keep ``top_k`` small, or set ``half_precision=True``,
  which also changes the values (:ref:`choose-a-model-precision`).

``on_file_complete`` alone does not make the result smaller: each file's result is a
copy on top of it (:doc:`/apps/per-file-results`).

.. _performance-batch-size:

Choose a batch size
-------------------

``batch_size`` is the number of segments a worker passes to its backend at once
(:ref:`backends-batches`). For BirdNET 3.0, ``None`` means 1, or
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a Mac's GPU.

.. versionchanged:: 1.7.0
   The BirdNET 3.0 methods default to ``batch_size=None``.

On the CPU a larger batch does not speed up a ``tf`` worker or a single-thread
``onnx`` or ``pt`` worker; for the others, measure. On a GPU raise it and measure
(:ref:`gpus-workers`). Each segment of a batch adds memory to every ring slot, 384,000
bytes per 3 s segment of BirdNET 3.0, and to every worker that has the whole batch in
the model at once, so a larger batch can lower the default worker count.

To save memory on ``onnx``, run one worker on all cores: it holds one copy of the
model and runs a segment of the batch on every core (:ref:`backends-batches`). At the
end of every batch it waits for its slowest segment, which costs less the larger the
batch: against a worker per core it ran 6 % slower with a ``batch_size`` of four times
the core count and 3 % slower with eight times, on 4 cores. From
:bn-const:`birdnet.acoustic.inference.memory._ONE_WORKER_ROWS_PER_CORE | int` segments
per core on, ``n_workers=None`` starts that one worker by itself on up to
:bn-const:`birdnet.acoustic.inference.memory._ONE_WORKER_MAX_CORES | int` cores
(:ref:`performance-default-workers`); with a smaller batch, or on more cores, where it
was not measured, pass ``n_workers=1``. In a session that is reused, an input of a
single segment runs on one thread once such a batch has run: 84 ms instead of 26 ms on
12 cores.

.. versionadded:: 1.7.0

.. versionchanged:: 1.8.0
   ``n_workers=None`` starts the one worker by itself.

.. _performance-producers:

Balance producers and workers
-----------------------------

A long ``P-WAIT``, the producers' wait for a free ring slot, means the workers limit the
run, a long ``W-WAIT`` the producers (:ref:`benchmarking-bottleneck`,
:ref:`api-progress-fields`). More producers help only with several inputs: each input
goes to one producer, which reads it front to back (:ref:`segments-cut`). With one
input, or files on a slow disk or network share, read from a faster disk. The ring has
``1 + prefetch_ratio`` slots per worker; more slots do not make slow producers faster.

.. _performance-shared-memory:

Size the shared memory
^^^^^^^^^^^^^^^^^^^^^^

The ring's audio takes ``slots * batch_size * samples per segment * 4`` bytes
(:ref:`pipeline-shared-memory`). With BirdNET 3.0, eight workers and the default
``prefetch_ratio`` it holds 16 slots: 5.9 MiB at ``batch_size=1``, 375 MiB at
``batch_size=64``. On Linux it lives in ``/dev/shm``, which a container may limit
(:ref:`clusters-shared-memory`).

.. _performance-backends:

Compare backends by memory
--------------------------

Peak memory of one worker of the official ``fp32`` models, at batch size 1:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Backend
     - BirdNET 2.4
     - BirdNET 3.0
   * - ``tf``, ``library="tflite"``
     - 304 MiB
     - 579 MiB
   * - ``tf``, ``library="litert"``
     - 99 MiB
     - 374 MiB
   * - ``onnx``
     - –
     - 544 MiB
   * - ``pt``
     - –
     - 730 MiB
   * - ``pb``
     - about 700 MiB
     - about 1,800 MiB

The ``tf`` figures include XNNPACK's copy of the weights, about 60 MiB for BirdNET 2.4
and 300 MiB for BirdNET 3.0. Which backend runs fastest depends on the machine
(:ref:`benchmarking-compare`).

.. _performance-work:

Know the settings that add work
-------------------------------

``overlap_duration_s=1.5`` on 3 s segments doubles the segments the model scores, and
so the run time and the result, as does ``speed=0.5`` (:doc:`/guides/segments`);
``top_k=None`` with ``default_confidence_threshold=None`` keeps every class of every
segment.
