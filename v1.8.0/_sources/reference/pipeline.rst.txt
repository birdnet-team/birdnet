Pipeline
========

An acoustic analysis runs in processes and threads that birdnet starts and connects
through queues and shared memory. :doc:`/deployment/performance` covers the memory a
session needs, :doc:`/apps/processes` the start methods and the main guard.

.. _pipeline-stages:

Processes and threads
---------------------

Every run of an acoustic session moves the audio along this path. ``<h>`` is the
session's hash (`Names in errors and logs`_) and ``<i>`` a number from 0; a part drawn
dashed runs only with the setting the tables name:

.. raw:: html
   :file: ../_figures/pipeline-stages.html

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 26 18 56

   * - Process
     - How many
     - What it does
   * - ``<h>-Producer-<i>``
     - ``n_producers`` (1 by default)
     - Reads one input at a time, segment by segment: cuts, mixes to mono, stretches
       for ``speed``, resamples, pads the last segment with silence, applies the
       band-pass and writes batches of up to ``batch_size`` segments into free slots
       (:ref:`segments-cut`).
   * - ``<h>-Worker-<i>``
     - ``n_workers``
     - Loads its own copy of the model as it starts, unless it inherits one under
       ``fork``. Runs the model on a filled slot and frees it; a prediction worker
       then applies the sigmoid or softmax, the thresholds, the species list and
       ``top_k``. Sends one block per batch to your process.
   * - ``<h>-PerformanceTracker``
     - one, with ``show_stats="progress"`` or ``"benchmark"``
     - Collects the timings, memory and CPU use and ring fill about once a second, and
       sends progress updates and a summary per run.

The threads in your process:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 22 48

   * - Thread
     - When
     - What it does
   * - ``<h>-FileAnalyzer``
     - session open
     - Reads the header of every file, or the length of every array, for the input
       durations and the number of segments; fails the run when an input has more
       segments than the segment index holds.
   * - consumer
     - during a run, in the thread that called ``run``
     - Writes each block into the result arrays at the indices it carries, and passes
       finished files on for ``on_file_complete``.
   * - ``<h>-ResultsReader``
     - during a run
     - Reads the workers' blocks, at most
       :bn-const:`birdnet.acoustic.inference.core.sync.ThreadedQueueReader._BUFFER_MAX_ITEMS | int`
       at a time.
   * - ``<h>-MarkerReader``
     - during a run with ``on_file_complete``
     - Reads how many segments each file has.
   * - ``<h>-ProgressDispatcher``
     - with ``progress_callback`` and the tracker
     - Calls ``progress_callback`` with the newest update.
   * - ``<h>-FileCompletionDispatcher``
     - with ``on_file_complete``
     - Builds the result of each finished file and calls ``on_file_complete``.
   * - ``<h>-QueueFileWriter``
     - session open
     - Writes the log records of every process to the session log.
   * - ``<h>-Promised``
     - at the end of a run
     - Reads the last messages of finished processes.
   * - ``<h>-CancelDrain-<i>``
     - leaving after a failed or cancelled run
     - Empty the queues so that the processes can exit.

.. _pipeline-names:

Names in errors and logs
------------------------

Each process and thread is named ``<h>-<role>``, such as ``28120-Worker-0``, in errors
(:ref:`errors-failed-run`), on each line of the session log (``MainProcess`` for your
process), in teardown warnings and in :func:`threading.enumerate`. The operating system
does not know these names.

Hash (``<h>``)
   The first five hexadecimal digits of the SHA-256 of the session ID, which is made
   with the session object. Two sessions can share a hash.

Tag (``<tag>``)
   The first 16 digits of the same SHA-256. It names the shared memory, the session
   log and the benchmark folder.

Entering the same session object again keeps its hash and tag. On a Mac's GPU, entering
also starts a process for the CoreML start and the thread ``birdnet-lock-heartbeat``,
neither with a hash.

.. _pipeline-session:

Life of a session
-----------------

``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` create a session sized
for their inputs, enter it, run it once and leave it, also when the run raises.
``predict_session`` and ``encode_session`` return the session for you to take through
the same steps.

Creating a session starts no process: it checks every setting and fills in
``batch_size`` and ``n_workers`` where they are ``None`` (:ref:`performance-batch-size`,
:ref:`performance-default-workers`).

Entering it (``with session:``) raises :exc:`RuntimeError` when the session is already
open, and, unless the start method is ``fork``, in a process that is still importing
your main script (:ref:`processes-main-guard`). On a Mac's GPU it first starts the model
once with CoreML (:ref:`mac-gpu-session-start`). It then creates the queues and the
shared memory and starts the processes and threads, without waiting for the workers to
load their models: the first run does.

.. _pipeline-each-run:

Each run
^^^^^^^^

:meth:`~birdnet.AcousticPredictionSession.run` and
:meth:`~birdnet.AcousticPredictionSession.run_arrays` first check the inputs; an error
there leaves the session ready for the next call. A run returns once every process
and thread, ``progress_callback`` and ``on_file_complete`` have finished their part.

A failure in any process or thread ends the run with a :exc:`RuntimeError`
(:ref:`errors-failed-run`). So does a cancel, unless it comes after the run's last check
for one: the run then returns its result. Either way the session must be left before it
runs again (:ref:`sessions-recover`).

.. _pipeline-leaving:

Leaving a session
^^^^^^^^^^^^^^^^^

Leaving the ``with`` block calls :meth:`~birdnet.AcousticSessionBase.end`, which wakes
every waiting process and thread so that it exits, and waits for them within the
teardown budget (`Time and size limits`_). It then removes the shared memory, stops the
log writer and copies the session log (`Session logs`_). It does not suppress an
exception raised inside the block.

.. _pipeline-shared-memory:

Shared memory
-------------

Entering a session creates five shared memory segments named after its tag; leaving
removes them.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - Name
     - Holds, for each slot
   * - ``bn_samples_<tag>``
     - The audio of a batch: ``batch_size`` segments of float32 samples.
   * - ``bn_file_idx_<tag>``
     - The input index of each segment of the batch.
   * - ``bn_seg_idx_<tag>``
     - The segment index of each segment of the batch.
   * - ``bn_bs_<tag>``
     - The number of segments in the batch.
   * - ``bn_flags_<tag>``
     - Whether the slot is free, being written, filled or being read.

.. versionchanged:: 1.5.0
   The names carry the session's 64-bit tag instead of the 20 bits of its hash.

The ring has ``n_workers × (1 + prefetch_ratio)`` slots, two per worker with the
default ``prefetch_ratio=1``. Producers wait while no slot is free, so the ring limits
how far reading runs ahead of the model. ``bn_samples_<tag>`` takes
``slots × batch_size × samples per segment × 4`` bytes, the others a few bytes per
slot: 768,000 bytes for BirdNET 3.0 (:ref:`models-facts`) with one worker and
``batch_size=1`` (:ref:`performance-shared-memory`, :ref:`clusters-shared-memory`).

On Linux the segments are files in ``/dev/shm``. Windows removes them once no process
has them open.

.. _pipeline-shared-memory-cleanup:

After a killed process
^^^^^^^^^^^^^^^^^^^^^^

When your process is killed, the session's processes exit within a few seconds
(:ref:`processes-exit`). On Linux and macOS, Python's resource tracker then removes the
segments and reports them on standard error (:extmsg:`UserWarning: resource_tracker:
There appear to be 5 leaked shared_memory objects to clean up at shutdown`).

On Linux, a segment that the tracker did not remove, because it was killed as well,
stays in ``/dev/shm``. Delete the files of a tag that no running session uses; the tag
is in the name of the session log or benchmark folder:

.. code-block:: bash

   rm /dev/shm/bn_*_<tag>

.. _pipeline-limits:

Time and size limits
--------------------

A run has no time limit while every process of the session lives. These limits bound
the waits on a process that died, on a message it left unsent, and on leaving:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 20 12 68

   * - Limit
     - Value
     - What it bounds
   * - Teardown budget
     - :bn-const:`birdnet.acoustic.inference.process_manager.TEARDOWN_BUDGET_S | int` s
     - Leaving the ``with`` block. A process still running when
       :bn-const:`birdnet.acoustic.inference.process_manager._KILL_RESERVE_S | int` s
       are left is terminated, at
       :bn-const:`birdnet.acoustic.inference.process_manager._TAIL_RESERVE_S | int` s
       killed (:errmsg:`Process '…' did not exit within the teardown budget;
       terminating`).
   * - Log writer
     - :bn-const:`birdnet.acoustic.inference.process_manager._LOG_WRITER_STOP_TIMEOUT_S | int` s
     - The wait for the log writer when leaving. A writer still running is left
       behind with a warning, and the session log may lack its last lines.
   * - Queue readers
     - :bn-const:`birdnet.acoustic.inference.core.sync.READER_CLOSE_TIMEOUT_S | int` s
     - The wait for a queue reader thread at the next run and when leaving. One still
       running is left behind with a warning.
   * - Queue drainers
     - :bn-const:`birdnet.acoustic.inference.process_manager._DRAIN_STOP_TIMEOUT_S | int` s
     - The wait for each ``<h>-CancelDrain-<i>`` thread.
   * - Last messages
     - :bn-const:`birdnet.acoustic.inference.core.sync.PROMISED_MESSAGE_DEADLINE_S | int` s
     - The wait for the last message of a process that has signalled that it finished,
       such as the tracker's summary. A message that does not arrive fails the run.
   * - Liveness checks
     - after :bn-const:`birdnet.acoustic.inference.process_manager._LIVENESS_POLL_INTERVAL_S | int` s
     - How long your process waits for output before it checks that every process
       lives. A dead process is noticed when the output pauses, at the latest at the
       end of the run.
   * - CoreML start
     - :bn-const:`birdnet.core.coreml._START_TIMEOUT_S | int` s
     - Starting the model with CoreML when a session on a Mac's GPU is entered.

.. versionchanged:: 1.4.0
   Leaving a session takes at most the teardown budget, also when a worker never
   finishes loading its model.

The processes notice a cancel or the death of your process within about a second, or,
for a worker, once the batch in progress is done.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 20 16 64

   * - Size limit
     - Value
     - What it bounds
   * - Error text
     - :bn-const:`birdnet.acoustic.inference.core.sync.FAILURE_SLOT_BYTES | int` bytes
     - The type and message of a process's own exception, cut to one byte less in
       UTF-8.
   * - Log records
     - :bn-const:`birdnet.acoustic.inference.core.logs._MAX_RECORD_BYTES | int` bytes
     - A larger record keeps its first
       :bn-const:`birdnet.acoustic.inference.core.logs._TRUNCATED_HEAD_BYTES | int` and
       last
       :bn-const:`birdnet.acoustic.inference.core.logs._TRUNCATED_TAIL_BYTES | int`
       bytes, with :errmsg:`[log record truncated; … bytes dropped]` between them.

.. _pipeline-ordering:

Ordering and repeatability
--------------------------

The rows of a result follow the inputs, files by their sorted absolute paths, arrays
in the order given (:ref:`analyze-recordings-order`), whichever worker ran a batch.
``on_file_complete`` runs in the order the files finish, and the ``top_k`` slots of a
segment are in no particular order (:ref:`results-arrays`).

birdnet adds no randomness, but whether scores repeat to the last digit depends on the
runtime's arithmetic. For scores that repeat on the CPU of one machine, pass
``n_workers`` and keep ``n_producers=1``: with several producers, which segments share
a batch depends on timing, and the thread count of an ``onnx``, ``pt`` or ``pb`` CPU
worker depends on the number of workers (:ref:`backends-threads`).

.. _pipeline-files:

Files a session writes
----------------------

A session writes two log files, with ``show_stats="benchmark"`` a folder of
statistics and results, and on a Mac's GPU the model prepared for CoreML
(:ref:`mac-gpu-disk`). A result reaches a file only through its export methods.

.. _pipeline-session-logs:

Session logs
^^^^^^^^^^^^

* ``birdnet_session_<tag>.log`` in the folder :func:`tempfile.gettempdir` names, while
  the session is open; with ``show_stats="benchmark"``, ``<h>.log`` in the benchmark
  folder instead. The error of a failed run usually names this file.
* ``birdnet_session_<session ID>.log`` in the same temporary folder, a copy made when
  the session is left. The session ID starts with the process ID of your process.

Entering the same session object again overwrites both, except that with
``show_stats="benchmark"`` the first lands in a new folder. birdnet deletes neither
(:ref:`logging-session-logs`).

.. _pipeline-benchmark-folder:

Benchmark folder
^^^^^^^^^^^^^^^^

With ``show_stats="benchmark"``, entering a session creates a folder, and each run
writes its statistics and result into a subfolder:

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

``<app data>`` is ``BIRDNET_APP_DATA`` or the platform default (:ref:`cache-location`),
``<version>`` the installed birdnet distribution's version, and ``<time>`` the local
time of entering, as ``YYYYmmddTHHMMSS``; an entry within the same second reuses the
folder and overwrites it.

The ``-stats`` files hold the statistics of the run (:ref:`cli-run-statistics`), which
both ``runs.csv`` files add as a row. ``-result.npz`` is the result as
:meth:`~birdnet.AcousticPredictionResultBase.save` writes it, ``-result.csv`` as
:meth:`~birdnet.AcousticPredictionResultBase.to_csv` does (:ref:`result-formats-csv`).
``birdnet-benchmark`` adds two files next to ``runs.csv`` (:ref:`cli-files`).

.. _pipeline-geo:

Geo models
----------

The geo model, which predicts the species expected at a location and week, has no
pipeline. A :class:`~birdnet.GeoPredictionSession` loads the model into your process
when it is entered and predicts in the calling thread, with no process, thread, shared
memory or log file (:ref:`geo-sessions`).
