Throughput and memory
=====================

An acoustic analysis runs the model in worker processes, each with its own copy of the
runtime and the model. The memory of the machine decides how many workers fit, and the
workers decide how fast the analysis runs. This page explains how birdnet picks the
worker count, how to size workers, batches and producers for a machine, and how much
memory the result takes in your own process. Change one setting at a time and measure
each change (:ref:`benchmarking-compare`).

The geo model, which predicts the species expected at a location and week, starts no
process and runs in yours (:doc:`/apps/processes`), so nothing on this page applies to
it.

.. _performance-session:

Count what a session holds
--------------------------

``predict``, ``encode`` and their ``_arrays`` variants open a session for one call;
``predict_session`` and ``encode_session`` keep one open for many runs. Either way, a
session takes memory in these places:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 36 64

   * - Part
     - Memory
   * - ``n_workers`` workers, a process each
     - The runtime, a copy of the model and one batch (`Check the default worker
       count`_).
   * - ``n_producers`` producers, a process each
     - Planned at
       :bn-const:`birdnet.acoustic.inference.memory._PRODUCER_RESERVE_BYTES | MiB`
       plus the batch it builds.
   * - The ring, in shared memory
     - ``n_workers * (1 + prefetch_ratio)`` slots of ``batch_size`` segments
       (`Balance producers and workers`_).
   * - The result, in your process
     - One row per input, as long as the longest input (`Estimate the memory of the
       result`_).
   * - The performance tracker, a process
     - Started with ``show_stats="progress"`` or ``"benchmark"``. Counted in the
       reserve for your process.

Under the default ``spawn`` start method, each worker loads its own copy of the model
as it starts, when the session is entered: ``predict`` pays that start at every call, a
session once for all its runs (:doc:`/apps/sessions`). :doc:`The pipeline reference
</reference/pipeline>` describes the processes and the ring in full.

The settings that size a session have the same defaults in all six analysis methods of
a model:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: n_producers, n_workers, batch_size, prefetch_ratio

.. _performance-default-workers:

Check the default worker count
------------------------------

With ``n_workers=None``, the default, the session decides the worker count when it is
created, in this order:

1. A ``device`` list: one worker per entry.
2. On a Mac, a ``device`` string that names a GPU: one worker
   (:doc:`/deployment/mac-gpu`).
3. Otherwise the largest count whose estimated peak memory fits, at most the number of
   physical CPU cores and at least one, even when one does not fit.

.. versionchanged:: 1.4.0
   The count fits the available memory; it was one worker per physical core.

.. versionchanged:: 1.6.0
   A ``device`` list starts one worker per entry.

.. versionchanged:: next
   On a Mac, ``device="GPU"`` starts one worker.

``predict`` and the other one-call methods decide again at every call. A session decides
once, when ``predict_session`` or ``encode_session`` creates it, and keeps the count for
all its runs.

The estimate behind the third rule, in bytes:

.. code-block:: text

   slot       = batch_size * samples per segment * 4
   worker     = base + factor * model size on disk + batch_size * per segment
   per worker = worker + (1 + prefetch_ratio) * slot
   reserve    = parent + n_producers * (producer + producer slots * slot)
   n_workers  = fraction * (available - reserve) // per worker

Its terms:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 72

   * - Term
     - Value
   * - ``parent``
     - :bn-const:`birdnet.acoustic.inference.memory._PARENT_RESERVE_BYTES | MiB`, for
       your process and the performance tracker
   * - ``producer``
     - :bn-const:`birdnet.acoustic.inference.memory._PRODUCER_RESERVE_BYTES | MiB` per
       producer
   * - ``producer slots``
     - :bn-const:`birdnet.acoustic.inference.memory._PRODUCER_SLOTS`: the batch a
       producer builds before it writes it into a slot
   * - ``fraction``
     - :bn-const:`birdnet.acoustic.inference.memory._PLANNING_FRACTION`
   * - ``available``
     - The memory that ``psutil.virtual_memory()`` reports as available, or, when a
       cgroup memory limit (v1 or v2) of the process is tighter, that limit minus what
       the cgroup uses. In the cgroup, page cache counts as free and shared memory as
       used. The value is read once, when the session is created.
   * - ``model size on disk``
     - The size of the model file, or of every file of a SavedModel folder

``base``, ``factor`` and ``per segment`` are the costs of the backend:

.. bn-worker-costs::
   :caption: Estimated peak memory of one worker: base + model size factor × model
      size on disk + batch size × per segment.

The ``tf``, ``pb`` and ``onnx`` costs come from the peak memory of one worker among 12
workers on 12 cores at batch size 1 (`Compare backends by memory`_ lists the peaks and
the setup); a batch of 8 added 12 to 18 MiB per segment. The estimates fall 3 to 5 %
below the largest worker measured, and a worker with more threads, when fewer workers
share the cores, needs more: the fraction leaves room for both. The Mac GPU row comes
from one worker on an Apple M1 and only sizes the log record, since ``n_workers=None``
gives a Mac's GPU one worker whatever the estimate says.

The estimate does not know:

* the memory of a GPU: with a GPU ``device`` string outside a Mac, the count fits the
  memory and cores of the computer, and every worker loads its own copy of the model
  onto the GPU;
* the memory of the result in your process beyond the reserve (`Estimate the memory of
  the result`_);
* the cores a scheduler gave your job: the cap is ``psutil.cpu_count(logical=False)``,
  every core of the machine, whatever CPU affinity or CPU quota the process has;
* memory that other programs take after the session is created;
* what was not measured: the ``pt`` backend, Perch v2, and ``fp16`` and ``int8`` files,
  which are smaller on disk, so the estimate plans less for them, although a runtime
  may widen them to ``fp32`` in memory.

The session logs its decision at INFO through the ``birdnet`` logger, which shows
nothing until a handler is added to it (:ref:`logging-see-records`). Creating a session
is enough to see it:

.. code-block:: python

   import logging

   import birdnet

   if __name__ == "__main__":
     birdnet.get_package_logger().addHandler(logging.StreamHandler())
     model = birdnet.load("acoustic", "3.0", "onnx")
     # Creating the session decides n_workers; its processes start only in `with`.
     session = model.predict_session()

On an Apple M1 with 8 physical cores, at a moment when 2.2 GiB of its memory were
available, it printed:

.. code-block:: text

   n_workers defaulted to 3 (8 would need ~4200 MiB): 2271 MiB available (host); 90 % of what is left after 256 MiB for the parent and 1 producer goes to workers of ~525 MiB each (onnx backend, 329 MiB model, batch size 1, 2 ring slots of 0.4 MiB).

Of the 2,271 MiB available, 256 MiB stay with your process and the producer, and 90 %
of the remaining 2,015 MiB holds three workers of 525 MiB; eight would need 4,200 MiB.

.. _performance-n-workers:

Set ``n_workers`` yourself
--------------------------

A number skips the estimate: birdnet starts that many workers without looking at the
memory. This script saves into the folder ``results``, which must exist:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # A job given 4 cores: one worker per core, whatever the machine has.
     result = model.predict("recordings", n_workers=4)
     result.to_csv("results/detections.csv")

Pass a number where the estimate cannot know the limit:

* on a shared machine or under a scheduler, for the cores and memory your job was
  given (:ref:`clusters-size`);
* on a GPU, for as many copies of the model as its memory holds (:ref:`gpus-workers`);
* for the ``pt`` backend, ``fp16`` and ``int8`` files and Perch v2, whose memory was not
  measured;
* for sessions that are open at the same time (:ref:`sessions-several`);
* when workers are killed for lack of memory.

**Workers killed for lack of memory.** On Linux and macOS the run raises
:exc:`RuntimeError`, whose message names the process and its exit code, says
:errmsg:`Reducing 'n_workers' or 'batch_size' lowers the memory needed per run.` and
ends with the path of the session log (:ref:`errors-process-died`). On Windows a
process can also fail at the commit limit, the memory plus the page file, which the
estimate does not read; its error names ``WinError 1455`` and suggests a larger page
file or fewer workers.

The number must be a Python ``int`` from 1 to the number of logical CPU cores
(``psutil.cpu_count(logical=True)``), or the session is not created:

* another type raises :exc:`TypeError` with :errmsg:`n_workers must be an integer`;
* 0 or less raises :exc:`ValueError` with :errmsg:`n_workers must be >= 1`;
* more than the logical cores raises :exc:`ValueError` with
  :errmsg:`n_workers must be <= …`.

With a ``device`` list, the list must have ``n_workers`` entries
(:ref:`backends-device-list`). With more workers than physical cores, the workers share
the cores and every CPU worker runs on one thread (:ref:`backends-threads`): measure
whether the extra workers pay off on your machine.

**Threads of your own compete with the workers.** birdnet sizes the default worker
count and the threads of each worker for the cores of the whole machine, as if the
session ran alone. A thread pool of your own that keeps cores busy, or a second
analysis at the same time, competes with the workers for the same cores.

.. _performance-result:

Estimate the memory of the result
---------------------------------

The thread that called ``predict`` or ``run`` writes the workers' outputs into one
result, which grows in your process. The estimate of the worker count does not plan for
it beyond the fixed
:bn-const:`birdnet.acoustic.inference.memory._PARENT_RESERVE_BYTES | MiB` it keeps for
your process. The result's arrays have one row for every input, including inputs that
could not be read, and every row is as long as the longest input of the run. Per input
and segment they take:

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

``top_k=None`` sets ``top_k`` to the model's number of classes, 11,725 for BirdNET 3.0.
The class ids take one byte instead of two for a classifier with at most 256 classes.
BirdNET 3.0's embeddings have 1,280 values (:ref:`models-facts`).

The longest input has ``ceil(duration / hop)`` segments, where the hop is ``(segment
length - overlap_duration_s) * speed`` seconds. Take 9,999 recordings of one hour and
one of 24 hours, analyzed with BirdNET 3.0 at the default 3 s segments and
``top_k=5``. The 24-hour recording sets 28,800 segments for every row:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Run
     - Result arrays
   * - Predictions, all 10,000 recordings in one run
     - 10,080,000,000 bytes (9.4 GiB)
   * - Predictions, the 9,999 one-hour recordings
     - 419,958,000 bytes (0.39 GiB)
   * - Predictions, the 24-hour recording alone
     - 1,008,000 bytes (0.96 MiB)
   * - Embeddings, the 9,999 one-hour recordings
     - 76,792,320,000 bytes (71.5 GiB)

Three more things raise the peak in your process:

* **Growth.** The arrays start with the segments counted when the run begins and grow
  when a longer input is found. birdnet allocates larger arrays and copies the old ones
  into them, so while they grow, your process can hold up to twice their final size.
* **A maximum duration.** With ``max_audio_duration_min`` set, plan with the segments
  of that duration: the arrays can be allocated for it before the lengths of the
  inputs are known, and the result keeps that width. Two files of 120 s with
  ``max_audio_duration_min=10`` gave rows of 200 segments, not 40, in every run tried;
  with audio passed as arrays, rows of 40 and of 200 segments both occurred.
* **Exports.** Each export builds a new table of the unmasked rows beside the arrays
  (:ref:`result-formats-exports`).

A finished result reports the size of its arrays, the input paths included, in
:attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB`, which also counts the
label list, and in :attr:`~birdnet.AcousticEncodingResultBase.memory_size_MiB` for
embeddings.

To estimate a run before you start it, read the duration of the longest file. The
script checks the estimate against a real result:

.. code-block:: python

   import math
   from pathlib import Path

   import soundfile

   import birdnet


   def prediction_bytes(n_inputs, longest_s, top_k=5, hop_s=3.0, half_precision=False):
     # Per slot: a uint16 class id, a float32 score (float16 with half_precision)
     # and a bool mask.
     segments = math.ceil(longest_s / hop_s)
     return n_inputs * segments * top_k * (5 if half_precision else 7)


   if __name__ == "__main__":
     # The recordings of one run; birdnet reads other formats than WAV too.
     files = sorted(Path("recordings").rglob("*.wav"))
     longest_s = max(soundfile.info(path).duration for path in files)
     print("estimate:", prediction_bytes(len(files), longest_s), "bytes")

     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(files)
     arrays = (result.species_ids, result.species_probs, result.species_masked)
     print("result:", sum(array.nbytes for array in arrays), "bytes")

With two recordings of 120 s:

.. code-block:: text

   estimate: 2800 bytes
   result: 2800 bytes

To keep the result small:

* **Run in chunks.** Pass the inputs to one session in chunks, and save each result
  and release it with ``del result`` before the next run, so that only one chunk's
  result is in memory at a time, as ``analyze.py`` of :ref:`the cluster guide
  <clusters-job>` does. :ref:`The script of the large-dataset guide
  <large-datasets-script>` saves each recording through ``on_file_complete`` instead
  and discards the result of each chunk.
* **Group recordings by duration.** One long recording makes every row of its run as
  long as itself.
* **Keep** ``top_k`` **small**, and use ``top_k=None`` on small runs only.
* **Use half precision.** ``half_precision=True`` stores the scores or embeddings as
  float16, which also changes the values (:doc:`/guides/scores`).

``on_file_complete`` does not make the result smaller: the combined result grows as
before, and each file's result is a copy on top of it. The copies wait in a queue
without a limit, so a slow callback lets them pile up (:doc:`/apps/per-file-results`).

.. _performance-batch-size:

Choose a batch size
-------------------

``batch_size`` is the number of segments a worker passes to its backend at once.
``None``, the default of the BirdNET 3.0 methods, means 1, or
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a Mac's
GPU. :ref:`The backends reference <backends-batches>` gives every default, the exports
that take one segment per batch, and what each backend does with a batch on the CPU and
on a GPU.

.. versionchanged:: next
   The BirdNET 3.0 methods default to ``batch_size=None``.

For sizing a machine:

* **On the CPU**, a larger batch does not make a worker faster that runs it one segment
  at a time: a ``tf`` worker, and an ``onnx`` worker with one thread, as with one
  worker per core (:ref:`backends-threads`). For ``pt`` and ``pb`` workers, and
  ``onnx`` workers with more threads, measure whether a larger one pays off.
* **On a GPU**, which size runs fastest depends on the GPU and the model: measure it
  (:ref:`gpus-workers`).
* **Memory.** Every ring slot holds ``batch_size`` segments of float32 samples, 384,000
  bytes per 3 s segment for BirdNET 3.0, and every worker's estimate grows by the
  per-segment cost. A larger batch can therefore lower the default worker count.

.. _performance-producers:

Balance producers and workers
-----------------------------

Producers read and cut the audio, workers run the model, and a ring of slots in shared
memory carries the batches between them. A producer waits while no slot is free, a
worker while no slot is filled, so long waits on one side show that the other side
limits the run:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 36 28 36

   * - Measure
     - When it is high
     - What can help
   * - The producers' wait for a free slot: ``P-WAIT``,
       :attr:`~birdnet.acoustic.inference.core.perf_tracker.ProducerStats.wait_ms`
     - the workers limit the run
     - more workers, where memory and cores allow; another backend
   * - The workers' wait for a filled slot: ``W-WAIT``,
       :attr:`~birdnet.acoustic.inference.core.perf_tracker.WorkerStats.wait_ms`
     - the producers limit the run
     - more producers, when the run has several inputs; with one input, or with files
       on a slow disk or network share, reading the files from a faster disk

``birdnet-benchmark`` prints ``P-WAIT`` and ``W-WAIT`` about once a second in its
:ref:`status line <cli-status-line>`. A ``progress_callback`` receives the same medians
in ``stats.producer_stats.wait_ms`` and ``stats.worker_stats.wait_ms``, and the use of
the slots in ``stats.buffer_stats``; ``worker_stats`` is ``None`` until a worker has
finished a batch (:ref:`api-progress-fields`).

**Producers.** More producers help only when a run has several inputs: each input goes
to one producer, which reads it front to back, so one long recording is read by one
producer whatever ``n_producers`` is. A producer decodes the file, resamples each
segment on its own when the file's sample rate differs from the model's, and applies a
band-pass filter when one is set (:ref:`segments-cut`). ``n_producers`` is a Python
``int`` from 1 to ``multiprocessing.cpu_count()``, and the worker estimate keeps a
reserve back for each producer (`Check the default worker count`_).

**Prefetch.** The ring has ``1 + prefetch_ratio`` slots per worker: two with the
default ``prefetch_ratio=1``, one with ``0``. More slots let the producers read further
ahead of the workers; they do not make slow producers faster.

.. _performance-shared-memory:

Size the shared memory
^^^^^^^^^^^^^^^^^^^^^^

The ring lives in shared memory. Its audio takes ``slots * batch_size * samples per
segment * 4`` bytes, and its index arrays a few bytes per segment
(:ref:`pipeline-shared-memory`). With BirdNET 3.0, eight workers and the default
``prefetch_ratio`` it holds 16 slots:

* at ``batch_size=1``, 6,144,000 bytes (5.9 MiB);
* at ``batch_size=64``, 393,216,000 bytes (375 MiB).

On Linux the ring is a set of files in ``/dev/shm``, which a container may limit to
less than a large ring needs (:ref:`clusters-shared-memory`). The default worker count
already includes the ring, and counts shared memory as used under a cgroup limit.

.. _performance-backends:

Compare backends by memory
--------------------------

The backend and the model file decide a worker's memory. The cost table rests on these
peaks of one worker of the official ``fp32`` models, measured as the maximum
``RssAnon`` on Linux x86_64 with ``spawn``, Python 3.13, 12 workers on 12 cores and
batch size 1, with TensorFlow 2.21, LiteRT 2.4 and ONNX Runtime 1.32 (``pb`` in an
earlier run, with ONNX Runtime 1.24):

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
   * - ``pb``
     - about 700 MiB
     - about 1,800 MiB

* The ``tf`` workers of these files hold the XNNPACK delegate's own copy of the
  weights, about 60 MiB for BirdNET 2.4 and 300 MiB for BirdNET 3.0, which the peaks
  include. The BirdNET 2.4 ``int8`` and BirdNET 3.0 ``fp16`` files, and the embeddings
  of BirdNET 2.4, run without it (:ref:`backends-tf`).
* ``library="litert"`` runs the same files without importing TensorFlow, which gives
  the smallest workers measured (:ref:`the installation page <installation-runtimes>`
  says where LiteRT installs).
* Which backend runs fastest depends on the processor, the runtime versions and the
  settings: measure it on your machine (:ref:`benchmarking-compare`).

.. _performance-work:

Know the settings that add work
-------------------------------

Some settings change how many segments the model scores, and so the time a run takes
and the size of its result (:doc:`/guides/segments`):

* ``overlap_duration_s`` shortens the hop between segments: 1.5 s on 3 s segments
  doubles the segments, the inference and the result.
* ``speed`` below 1 shortens the hop too: 0.5 doubles the segments.
* ``segment_size_s`` of BirdNET 3.0 sets the samples of each segment, and so the size
  of every ring slot, as well as how many segments a recording has.
* ``top_k=None`` makes every segment hold all classes in the result.

:attr:`~birdnet.AcousticProgressStats.speed_xrt` and the xRT speeds of
``birdnet-benchmark`` count every segment at its full length, so with an overlap or a
speed below 1 they are higher than the seconds of recording analyzed per second: twice
as high with 1.5 s of overlap on 3 s segments. Compare runs with the same settings, or
divide the duration of the recordings by the wall time.
