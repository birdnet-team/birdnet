Pipeline
========

An acoustic analysis runs in processes and threads that birdnet starts and connects
through queues and shared memory. This page describes them for reading errors and logs
and for sizing machines: their names, the steps of a run, the shared memory, the time
and size limits, what the pipeline guarantees about order, and the files a session
writes. The memory a session needs is on :doc:`/deployment/performance`; start methods
and the main guard are on :doc:`/apps/processes`.

.. _pipeline-stages:

Processes and threads
---------------------

Every run of an acoustic session moves the audio along this path, whether ``predict``
opened the session for one call or you opened it yourself (`Life of a session`_).
``<h>`` is the session's hash (`Names in errors and logs`_) and ``<i>`` a number from
0; a process or thread drawn dashed runs only with the setting that the tables below
name for it:

.. raw:: html
   :file: ../_figures/pipeline-stages.html

Because the inputs travel through a queue, each array of ``run_arrays`` is copied into
the producer that reads it. The results come back through a queue as well and never
pass through shared memory. The figure leaves out the side channels, such as the log
records, the timings that producers and workers send to the tracker, and the
producers' per-file markers and reports of unreadable inputs: the tracker reads the
timings, and the threads in the second table read the rest.

The processes birdnet starts for a session:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 26 18 56

   * - Process
     - How many
     - What it does
   * - ``<h>-Producer-<i>``
     - ``n_producers`` (1 by default)
     - Takes one input at a time from the input queue and reads it from front to
       back, one segment at a time: cuts the segments, mixes their channels to
       mono, stretches them for ``speed``, resamples them to the model's sample
       rate, pads those that reach past the end with silence, applies the band-pass
       where one is set and writes batches of up to ``batch_size`` segments into
       free slots. :ref:`The segments guide <segments-cut>` describes the cutting.
   * - ``<h>-Worker-<i>``
     - ``n_workers``
     - Imports the runtime and loads its own copy of the model as soon as it starts,
       unless it inherits one from your process under ``fork``. Takes a filled slot,
       runs the model on the batch and frees the slot. A prediction worker then
       applies the sigmoid or softmax where the settings ask for one, the
       thresholds, the species list and ``top_k``. Sends one block per batch to
       your process.
   * - ``<h>-PerformanceTracker``
     - one, with ``show_stats="progress"`` or ``"benchmark"``
     - Collects the timings of producers and workers, the memory and CPU use and how
       full the ring is, about once a second. Sends a progress update to the
       dispatcher when there is a ``progress_callback``, and a summary at the end of
       each run.

The threads that work in your process:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 22 48

   * - Thread
     - When
     - What it does
   * - ``<h>-FileAnalyzer``
     - while the session is open
     - Reads the header of every file of a run, or the length of every array, while
       the producers work. From them it takes the input durations and the total
       number of segments, and it fails the run when an input has more segments than
       the segment index holds.
   * - consumer
     - during a run, in the thread that called ``run``
     - Writes each block into the result arrays at the input and segment index it
       carries, and passes every finished file on for ``on_file_complete``.
   * - ``<h>-ResultsReader``
     - during a run
     - Reads the workers' blocks for the consumer and holds at most
       :bn-const:`birdnet.acoustic.inference.core.sync.ThreadedQueueReader._BUFFER_MAX_ITEMS | int`
       of them; more wait in the queue.
   * - ``<h>-MarkerReader``
     - during a run with ``on_file_complete``
     - Reads the producers' markers that say how many segments each file has.
   * - ``<h>-ProgressDispatcher``
     - with ``progress_callback``, which needs the tracker
     - Calls ``progress_callback`` with the newest update it has received.
   * - ``<h>-FileCompletionDispatcher``
     - with ``on_file_complete``
     - Builds the result of each finished file and calls ``on_file_complete``.
   * - ``<h>-QueueFileWriter``
     - while the session is open
     - Writes the log records of every process of the session to the session log.
   * - ``<h>-Promised``
     - at the end of a run
     - Reads the last messages of processes that have finished: the producers' reports
       of inputs they could not read and the tracker's summary.
   * - ``<h>-CancelDrain-<i>``
     - while a session is left after a failed or cancelled run
     - Empty the queues that the processes write to, so that the processes can exit.

.. _pipeline-names:

Names in errors and logs
------------------------

Each process and thread that birdnet starts for a session is named ``<h>-<role>``, such
as ``28120-Worker-0``: the session's hash, then the role from the tables under
`Processes and threads`_. birdnet derives the hash and the tag from the session ID:

Session ID
   Made when the session object is created, from the process ID, the thread ID, the
   time in nanoseconds and a counter.

Hash (``<h>``)
   The first five hexadecimal digits of the SHA-256 of the session ID. Two sessions
   can share a hash.

Tag (``<tag>``)
   The first 16 digits of the same SHA-256, 64 bits. It names the shared memory, the
   session log and the benchmark folder, and makes it unlikely that two sessions open
   at the same time get the same names.

Entering the same session object again keeps its hash and tag.

The names appear in four places:

* in errors: :errmsg:`Pipeline process '…' failed: …` names a process whose own
  exception ended the run, and :errmsg:`Pipeline process '…' exited unexpectedly with
  exit code … before it finished its work.` one that died (:ref:`Error handling
  <errors-failed-run>` explains every shape of a failed run);
* in the session log, where each line carries the name of the process that wrote it
  (``MainProcess`` for your process);
* in the warnings of a session that is left with a process still running, such as
  :errmsg:`Process '…' did not exit within the teardown budget; terminating`;
* in tools that list the threads of a process, such as :func:`threading.enumerate`.

Entering a session on a Mac's GPU starts two more that carry no hash: the process that
starts the model with CoreML, and the thread ``birdnet-lock-heartbeat`` of your
process. The same thread also runs while birdnet downloads and unpacks a zip
(:ref:`cache-locks`).

The operating system does not know these names. Under ``spawn``, ``ps`` on macOS lists
a session's processes as children of your process that run Python with
``from multiprocessing.spawn import spawn_main`` on their command line. One more child
runs Python's resource tracker, which Python starts once for your process.

To see the names of a running session, collect them in a ``progress_callback``, which
runs on a thread of your process:

.. code-block:: python

   import multiprocessing
   import threading

   import birdnet

   names = set()


   def collect_names(stats: birdnet.AcousticProgressStats) -> None:
     # Called on a thread of your process, about once a second.
     names.update(p.name for p in multiprocessing.active_children())
     names.update(t.name for t in threading.enumerate())


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     model.predict(
       "soundscape.wav",
       n_workers=1,
       show_stats="progress",
       progress_callback=collect_names,
     )
     # birdnet's names start with the session hash and a dash.
     for name in sorted(n for n in names if "-" in n):
       print(name)

``show_stats="progress"`` prints a summary when the run ends. After it, the script
prints the names, with another hash on every run:

.. code-block:: text

   28120-FileAnalyzer
   28120-PerformanceTracker
   28120-Producer-0
   28120-ProgressDispatcher
   28120-QueueFileWriter
   28120-ResultsReader
   28120-Worker-0

.. _pipeline-session:

Life of a session
-----------------

``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` check their inputs,
create a session sized for them, enter it, run it once and leave it, also when the run
raises. ``predict_session`` and ``encode_session`` return the session instead, an
:class:`~birdnet.AcousticPredictionSession` or
:class:`~birdnet.AcousticEncodingSession`, and you take it through the same steps with
``with`` and ``run``.

Creating a session
^^^^^^^^^^^^^^^^^^

Creating a session starts no process. It checks every setting and raises for an
invalid one, resolves the start method, and fills in ``batch_size`` and ``n_workers``
where they are ``None`` (:ref:`performance-batch-size`,
:ref:`performance-default-workers`).

Entering a session
^^^^^^^^^^^^^^^^^^

``with session:`` starts the pipeline in this order:

1. It raises :exc:`RuntimeError` when the session is already open, and, unless the
   session's start method is ``fork``, in a process that is still importing your main
   script (:ref:`processes-main-guard`).
2. On a Mac's GPU, it starts the model once with CoreML in a process of its own
   (:ref:`mac-gpu-session-start`).
3. It creates the queues and signals, and with ``show_stats="benchmark"`` the session's
   benchmark folder, printing :errmsg:`Writing logs to: …`.
4. It starts the log writer thread and creates the shared memory.
5. It starts the input analyzer thread, the producers, the workers and, as the settings
   ask for them, the performance tracker and the two dispatcher threads.

The block is entered without waiting for the workers: each loads its model as it
starts, and the first run waits for them. :ref:`Processes and the main guard
<processes-start-method>` says which start method the processes use and when your
process loads the model itself.

.. _pipeline-each-run:

Each run
^^^^^^^^

:meth:`~birdnet.AcousticPredictionSession.run` and
:meth:`~birdnet.AcousticPredictionSession.run_arrays` of either session class go
through these steps:

1. They check the inputs: files are made absolute and sorted, and folders are searched
   recursively. An error raised here leaves the session ready for the next call.
2. They reset the ring and, once a run of the same ``with`` block has returned its
   result, the run's signals, and write :errmsg:`Got … inputs for analysis.` to the
   session log.
3. They hand the list of inputs to the input analyzer, let the producers start, put
   every input with its index on the input queue, followed by one end marker per
   producer, and let the workers, the tracker and the progress dispatcher start.
4. They allocate the result arrays, and the consumer reads blocks until every worker
   has sent its end-of-work marker. A worker sends it when the producers are done and
   no filled slot is left.
5. They wait until every process and thread has signalled the end of the run, until
   ``progress_callback`` has returned from the last update, and until every
   ``on_file_complete`` call has returned.
6. They collect the input durations, the producers' reports of inputs they could not
   read and the tracker's summary, build the result, and print or write the
   statistics that ``show_stats`` asks for.

A failure in any process or thread ends the run with a :exc:`RuntimeError`
(:ref:`errors-failed-run`). So does a cancel, unless it comes after the run's last
check for one: the run then returns its result. Either way the session must be left
before it runs again (:ref:`sessions-recover`).

.. _pipeline-leaving:

Leaving a session
^^^^^^^^^^^^^^^^^

Leaving the ``with`` block takes these steps, and its waits share the teardown budget
(`Time and size limits`_):

1. It calls :meth:`~birdnet.AcousticSessionBase.end`, which sets the end flag and wakes
   every process and thread that waits for a run, so that it exits at once.
2. It waits for the input analyzer, then for the processes. After a failed or cancelled
   run, threads empty the queues meanwhile, because a process cannot exit while it
   still has data to send.
3. It waits for the dispatcher threads.
4. It removes the shared memory.
5. It stops the log writer and closes the queues.
6. It copies the session log to its second file (`Session logs`_).

Leaving does not suppress an exception raised inside the block.

.. _pipeline-shared-memory:

Shared memory
-------------

Entering a session creates five shared memory segments, named after the session's
tag; its processes attach them by name, and leaving the session removes them:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - Name
     - Holds, for each slot
   * - ``bn_samples_<tag>``
     - Room for the audio of a batch: ``batch_size`` segments of float32 samples.
   * - ``bn_file_idx_<tag>``
     - The input index of each segment of the batch.
   * - ``bn_seg_idx_<tag>``
     - The segment index of each segment of the batch.
   * - ``bn_bs_<tag>``
     - The number of segments in the batch.
   * - ``bn_flags_<tag>``
     - Whether the slot is free, being written, filled or being read.

.. versionchanged:: 1.5.0
   The names carry the session's tag, 64 bits, where they carried the 20 bits of its
   hash, so that two sessions open at once are unlikely to get the same name.

The ring has ``n_workers × (1 + prefetch_ratio)`` slots, two for each worker with the
default ``prefetch_ratio=1``. A producer takes a free slot, writes a batch into it and
marks it filled; a worker takes a filled slot, copies the batch to its device, runs the
model and marks the slot free again, before it sends the outputs. Producers wait while
no slot is free, so the ring also limits how far reading runs ahead of the model.

``bn_samples_<tag>`` takes ``slots × batch_size × samples per segment × 4`` bytes; the
other four segments take a few bytes for each slot or each segment of a slot. With
BirdNET 3.0, whose segment has 96,000 samples (:ref:`models-facts`), one worker and
``batch_size=1``, that is 768,000 bytes. The example under `Names in errors and logs`_
prints the five segments together, in MiB, as ``Buffer: 0.73 M (shared memory)`` in
its summary.

:ref:`Throughput and memory <performance-shared-memory>` counts the ring into the
memory of a session, and :ref:`Clusters and containers <clusters-shared-memory>` covers
containers with little shared memory.

Where the segments live depends on the system:

* On Linux they are files in ``/dev/shm``.
* On macOS they are POSIX shared memory, with no file to see.
* On Windows they are named mappings, which Windows removes once no process has them
  open; :meth:`~multiprocessing.shared_memory.SharedMemory.unlink` has no effect there.

.. _pipeline-shared-memory-cleanup:

After a killed process
^^^^^^^^^^^^^^^^^^^^^^

When your process is killed, it cannot leave the session, and the session's processes
exit within a few seconds (:ref:`processes-exit`). On Linux and macOS, Python's
resource tracker, the process Python starts beside yours, then removes the segments.
It reports them on standard error, observed on macOS with Python 3.13 and ``spawn`` as
:extmsg:`UserWarning: resource_tracker: There appear to be 5 leaked shared_memory
objects to clean up at shutdown`, with a similar line for the semaphores of the
session. A session that is left removes its segments itself: in the same conditions,
analyses that ended normally made the tracker print nothing.

On Linux, a segment that the tracker did not remove, because it was killed as well,
stays in ``/dev/shm`` until it is deleted. Delete the files of a tag that no running
session uses; the tag is in the name of the session's log file or benchmark folder
(`Files a session writes`_):

.. code-block:: bash

   rm /dev/shm/bn_*_<tag>

.. _pipeline-limits:

Time and size limits
--------------------

A run has no time limit while every process of the session lives: it takes as long as
its audio needs. The limits below bound the waits that could otherwise last forever: on
a process that died, on a message a dead process left unsent, and on leaving the
session.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 20 12 68

   * - Limit
     - Value
     - What it bounds
   * - Teardown budget
     - :bn-const:`birdnet.acoustic.inference.process_manager.TEARDOWN_BUDGET_S | int` s
     - Leaving the ``with`` block: every wait of it takes what is left of this one
       budget. A process that has not exited when
       :bn-const:`birdnet.acoustic.inference.process_manager._KILL_RESERVE_S | int` s
       are left is terminated (:meth:`~multiprocessing.Process.terminate`), and one
       still alive when
       :bn-const:`birdnet.acoustic.inference.process_manager._TAIL_RESERVE_S | int` s
       are left is killed (:meth:`~multiprocessing.Process.kill`). Only a killed
       process that the system has not yet cleared up holds the exit longer.
   * - Log writer
     - :bn-const:`birdnet.acoustic.inference.process_manager._LOG_WRITER_STOP_TIMEOUT_S | int` s
     - The wait for the log writer at the end of leaving, or what is left of the
       budget if that is less. A writer that has not stopped by then is left behind
       with a warning, and the session log may lack its last lines.
   * - Queue readers
     - :bn-const:`birdnet.acoustic.inference.core.sync.READER_CLOSE_TIMEOUT_S | int` s
     - The wait for a queue reader thread to stop, at the start of the next run and
       when the session is left. One that does not is left behind with a warning, and
       its queue stays open.
   * - Queue drainers
     - :bn-const:`birdnet.acoustic.inference.process_manager._DRAIN_STOP_TIMEOUT_S | int` s
     - The wait for each ``<h>-CancelDrain-<i>`` thread after the processes, when a
       session is left after a failed or cancelled run. One that does not stop is
       left behind with a warning, and its queue stays open.
   * - Last log records
     - :bn-const:`birdnet.acoustic.inference.core.logs._LOG_DRAIN_TIMEOUT_S | int` s
     - How long a process that exits waits for its last log records to be sent to
       your process.
   * - Last messages
     - :bn-const:`birdnet.acoustic.inference.core.sync.PROMISED_MESSAGE_DEADLINE_S | int` s
     - The wait for the last message of a process that has signalled that it
       finished: a worker's end-of-work marker, a producer's report of unreadable
       inputs and its per-file markers, the tracker's summary and its last progress
       update. A message that does not arrive fails the run. The wait for the last
       progress update starts again while ``progress_callback`` runs.
   * - Liveness checks
     - after :bn-const:`birdnet.acoustic.inference.process_manager._LIVENESS_POLL_INTERVAL_S | int` s
     - How long your process waits during a run, for the workers' output or for a
       process to signal the end of its work, before it checks that every process of
       the session is alive. While the other workers keep delivering, a dead process
       is noticed when their output pauses, at the latest at the end of the run. One
       that died before it signalled the end of its work fails the run with an error
       that names it; for one that died after, the last messages limit applies.
   * - Lock checks
     - every :bn-const:`birdnet.acoustic.inference.core.sync.LOCK_POLL_INTERVAL_S | int` s
     - How often a process that waits for a lock of the ring checks whether the run
       was cancelled and whether your process is alive. A process killed while it
       holds a lock therefore cannot keep the others waiting for good.
   * - CoreML start
     - :bn-const:`birdnet.core.coreml._START_TIMEOUT_S | int` s
     - Starting the model once with CoreML when a session on a Mac's GPU is entered
       (:ref:`mac-gpu-session-start`).

.. versionchanged:: 1.4.0
   Leaving a session takes at most the teardown budget, also when a worker never
   finishes loading its model.

The processes of a session wait for their next task in steps of about a second, and at
each step they look for a cancel, the end of the session and the death of your
process. A worker also looks between two batches, but not during one. So the processes
notice a cancel or the death of your process within about a second, or once the batch
in progress is done.

Two more limits are sizes:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 20 16 64

   * - Limit
     - Value
     - What it bounds
   * - Error text
     - :bn-const:`birdnet.acoustic.inference.core.sync.FAILURE_SLOT_BYTES | int` bytes
     - The room for the type and message of a process's own exception: the text that
       reaches your error is cut to one byte less, in UTF-8.
   * - Log records
     - :bn-const:`birdnet.acoustic.inference.core.logs._MAX_RECORD_BYTES | int` bytes
     - A larger record, from any process of the session, yours included, keeps its
       first
       :bn-const:`birdnet.acoustic.inference.core.logs._TRUNCATED_HEAD_BYTES | int` and
       its last
       :bn-const:`birdnet.acoustic.inference.core.logs._TRUNCATED_TAIL_BYTES | int`
       bytes, with :errmsg:`[log record truncated; … bytes dropped]` between them.

.. _pipeline-ordering:

Ordering and repeatability
--------------------------

The pipeline guarantees an order where it matters and leaves it to timing elsewhere:

* **Inputs.** A run numbers its inputs before it starts: files in the sorted order of
  their absolute paths, arrays in the order given (:ref:`analyze-recordings-order`).
  The rows of the result follow that numbering.
* **Placement.** Each block carries the input and segment index of every row, and the
  consumer writes it there. Which worker ran a batch and when its block arrived do not
  change where its values land.
* **Producers.** Each input goes whole to one producer, in the order of the numbering.
  With several producers, which producer reads which input depends on timing.
* **Batches.** A producer fills its batches with consecutive segments of the inputs it
  reads, across the end of a file: the last segments of one file and the first of the
  next can share a batch.
* **Callbacks.** ``on_file_complete`` is called in the order the files finish, not in
  the order of the inputs. Progress updates that arrive together are merged into the
  newest, so the number of ``progress_callback`` calls varies (:ref:`progress-threads`).
* **Top-k.** The ``top_k`` slots of a segment are in no particular order
  (:ref:`results-arrays`).
  :meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` sorts the rows of
  each segment by descending score (:ref:`results-rows`).

birdnet adds no randomness to the scores, but whether they repeat to the last digit
depends on the arithmetic of the runtime. For scores that repeat on the CPU of one
machine, pass ``n_workers`` and keep ``n_producers=1``. Two things change that
arithmetic without showing in the call:

* With more than one producer, which segments share a batch depends on timing.
* On the ``onnx``, ``pt`` and ``pb`` backends the thread count of a CPU worker follows
  from the number of CPU workers (:ref:`backends-threads`), and ``n_workers=None``
  picks that number from the memory available when the session is created.
  :ref:`birdnet 1.3.1 <changelog-v1-3-1>` reports scores moving by at most 1.5e-6
  when it changed the thread counts.

Measured on an Apple M1 with BirdNET 3.0 on the ``onnx`` backend (ONNX Runtime 1.27.0)
on the CPU, with one worker, ``top_k=None`` and the example recording: two runs in one
session and a run in a second session gave equal scores, while ``batch_size=4`` instead
of 1 moved them by up to 1.55e-6.

.. _pipeline-files:

Files a session writes
----------------------

A session writes two log files, and with ``show_stats="benchmark"`` a folder of
statistics and results. A session on a Mac's GPU also prepares the model for CoreML in
birdnet's app data folder, and macOS keeps a copy of its own of the converted model
(:ref:`mac-gpu-disk`). Nothing else: outside the benchmark folder, a result
reaches a file only through its own export methods.

.. _pipeline-session-logs:

Session logs
^^^^^^^^^^^^

* ``birdnet_session_<tag>.log`` in the temporary folder that
  :func:`tempfile.gettempdir` names, written while the session is open. With
  ``show_stats="benchmark"`` this log is ``<h>.log`` in the session's benchmark folder
  instead. The error of a failed run usually names this file.
* ``birdnet_session_<session ID>.log`` in the same temporary folder, a copy made when
  the session is left. The session ID starts with the process ID of your process.

Entering the same session object again overwrites both files, since its tag and its
session ID stay the same. With ``show_stats="benchmark"`` the first file of each entry
goes into a folder named after the time of that entry, to the second
(`Benchmark folder`_), so only the copy is replaced, unless the session is entered
again within the same second: that entry uses the same folder and overwrites the first
file too.

birdnet deletes neither. :ref:`The logging guide <logging-session-logs>` describes what
they contain and how to see more.

.. _pipeline-benchmark-folder:

Benchmark folder
^^^^^^^^^^^^^^^^

With ``show_stats="benchmark"``, entering a session creates a folder for it, and each
run writes its statistics and its result into a subfolder:

.. code-block:: text

   <app data>/acoustic-benchmarks/lib-v<version>/
     predictions/                        encoding/ for an encoding session
       runs.csv                          a row for each run of every session
       <time>-session-<tag>/             a folder each time a session is entered
         <h>.log                         the session log
         <h>-runs.csv                    a row for each run in this folder
         run-1/                          a folder for each run
           <h>-run-1-stats.json
           <h>-run-1-stats.txt
           <h>-run-1-result.npz
           <h>-run-1-result.csv          predictions only
         run-2/
           ...

``<app data>``
   The folder that ``BIRDNET_APP_DATA`` names, or the default for the platform
   (:ref:`model cache <cache-location>`).

``<version>``
   The version of the installed birdnet distribution, as
   :func:`importlib.metadata.version` reports it. An editable install reports the
   version it was installed with.

``<time>``
   The local time at which the ``with`` block was entered, as ``YYYYmmddTHHMMSS``. A
   session entered again within the same second gets the same folder: the new entry
   empties ``<h>.log``, and each of its runs overwrites the files of the earlier run
   with the same number.

``<tag>``, ``<h>``
   The session's tag and hash (`Names in errors and logs`_).

``run-<n>``
   The runs since the session was entered, counted from 1.

The files of a run:

* ``-stats.json`` holds every statistic of the run; both ``runs.csv`` files add the
  same fields as a row, and write a header when they are new. :ref:`The command
  reference <cli-run-statistics>` describes the fields.
* ``-stats.txt`` holds the benchmark summary that the run prints, without the list of
  files that follows it on the console.
* ``-result.npz`` is the result as :meth:`~birdnet.AcousticPredictionResultBase.save`
  writes it; read it back with the ``load`` method of the result's class, such as
  :meth:`~birdnet.AcousticPredictionResultBase.load`.
* ``-result.csv`` is the result as
  :meth:`~birdnet.AcousticPredictionResultBase.to_csv` writes it in UTF-8
  (:ref:`result-formats-csv`).

``birdnet-benchmark`` writes two more files next to the ``runs.csv`` in
``predictions/``, which :ref:`the command reference <cli-files>` describes.

.. _pipeline-geo:

Geo models
----------

The geo model, which predicts the species expected at a location and week, has no
pipeline. A :class:`~birdnet.GeoPredictionSession` loads the model into your process
when it is entered and runs each prediction in the thread that calls it: birdnet starts
no process or thread for it, creates no shared memory and writes no log file.
:ref:`The geo guide <geo-sessions>` shows its use.
