Progress and cancellation
=========================

An acoustic analysis can call a function of yours with a progress update about once a
second, and a running session can be cancelled from any thread. This page shows how to
drive a progress bar or a job monitor with the updates, hand them to a user interface
and stop an analysis cleanly.

.. _progress-turn-on:

Turn on progress updates
------------------------

Pass a ``progress_callback`` and set ``show_stats="progress"``. This script drives a
console progress bar with `tqdm <https://tqdm.github.io/>`_, a dependency of birdnet:

.. code-block:: python

   from tqdm import tqdm

   import birdnet


   class ProgressBar:
     """A console progress bar over the segments of one run."""

     def __init__(self) -> None:
       self.bar = tqdm(unit="seg")

     def __call__(self, stats: birdnet.AcousticProgressStats) -> None:
       if stats.total_segments is not None:
         self.bar.total = stats.total_segments
         self.bar.update(stats.processed_segments - self.bar.n)
       if stats.finished:
         self.bar.close()


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     model.predict(
       "recordings", show_stats="progress", progress_callback=ProgressBar()
     )

With one worker on an Apple M1, the bar ended on this line, followed by the summary
that ``show_stats="progress"`` prints:

.. code-block:: text

   100%|██████████| 80/80 [00:08<00:00,  9.28seg/s]

Every analysis method of an acoustic model takes the two arguments, ``predict_session``
and ``encode_session`` included; the geo models report no progress. The callback needs
``show_stats`` set to ``"progress"`` or ``"benchmark"``. Otherwise the call raises
:exc:`ValueError` before any process starts: :errmsg:`Progress callback can only be
used when 'show_stats' is set to 'progress' or 'benchmark'.`

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 78

   * - ``show_stats``
     - What it adds to the analysis
   * - ``None``, the default
     - Nothing.
   * - ``"minimal"``
     - Prints a summary after each run that completes.
   * - ``"progress"``
     - Prints the same summary, and starts a performance tracker process that samples
       the run for the callback. birdnet prints nothing during the run.
   * - ``"benchmark"``
     - Starts the tracker, as ``"progress"`` does. Writes the session log, and the
       statistics and the result of each run, to a folder of the session
       (:ref:`pipeline-benchmark-folder`), and prints a longer summary that names
       those files in place of the short one.

.. _progress-fields:

Read an update
--------------

Each update is a new :class:`~birdnet.AcousticProgressStats` that birdnet does not
change afterwards, so the callback may keep it. These fields serve a progress display
or a job monitor:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 36 64

   * - Field
     - Use
   * - :attr:`~birdnet.AcousticProgressStats.progress_pct`
     - A bar from 0 to 100.
   * - :attr:`~birdnet.AcousticProgressStats.processed_segments`,
       :attr:`~birdnet.AcousticProgressStats.total_segments`
     - A bar by count, as in the script above.
   * - :attr:`~birdnet.AcousticProgressStats.est_remaining_time_s`,
       :attr:`~birdnet.AcousticProgressStats.est_remaining_time_hhmmss`
     - The time left, in seconds or as text such as ``0:02:05``, extrapolated from the
       average speed of the run so far. The first run of a session, which is every run
       of ``predict``, can also wait for the workers to load the model, so its first
       estimates can be high.
   * - :attr:`~birdnet.AcousticProgressStats.speed_xrt`
     - The speed as a multiple of real time.
   * - :attr:`~birdnet.AcousticProgressStats.memory_usage_MiB`,
       :attr:`~birdnet.AcousticProgressStats.memory_usage_max_MiB`
     - The memory of your process and all its descendant processes, and its highest
       sample in this run.
   * - :attr:`~birdnet.AcousticProgressStats.cpu_usage_pct`
     - The CPU usage of the whole system, every process included, not of the run
       alone.
   * - :attr:`~birdnet.AcousticProgressStats.wall_time_s`
     - The seconds since the run started.
   * - :attr:`~birdnet.AcousticProgressStats.finished`
     - ``True`` on the update that closes a completed run.

Until birdnet knows the length of every input and a worker has finished a batch,
``total_segments``, ``est_remaining_time_s`` and ``speed_xrt`` are ``None`` and
``progress_pct`` is 0.0 (:ref:`api-progress-fields`).

Close the display on ``finished``, not on ``progress_pct``: a run without segments,
such as one whose only input cannot be read, sends a single update, with ``finished``
set and ``progress_pct`` at 0.0. A cancelled or failed run can end without that update
and raises instead: close the display then too.

.. _progress-threads:

Pass updates to an interface
----------------------------

Hand each update to the interface thread and return, for example through a
:class:`queue.Queue` that its event loop reads (`Add a stop button`_). Change no
widgets from the callback: birdnet calls it in your process, never in a worker, but on
a thread of its own:

* **Thread.** A daemon thread named ``<h>-ProgressDispatcher`` after the session's hash
  (:ref:`pipeline-names`), not the thread that called ``run`` or ``predict``.
* **Context.** A copy of the :mod:`contextvars` of the thread that entered the session,
  taken as it entered; ``predict`` enters during the call. A value set later is not
  seen.
* **Timing.** The first update comes once a worker has finished its first batch, then
  about one a second. Updates that arrive while the callback still runs reach it as
  the newest one only. When the run completes, one more update has ``finished`` set.
* **End of a run.** ``run`` and the analysis methods return only after the callback
  has returned from that closing update, with no time limit.

So a callback that blocks holds the run, and a slow one misses updates. Never make it
wait for a thread that waits for ``run``, and run the analysis itself on a thread of
its own (:ref:`processes-gui`). ``on_file_complete`` also runs on a thread of its own
(:ref:`per-file-results-when`): hand its results to the interface the same way.

.. versionchanged:: 1.0.0
   The callback runs on a background thread, with a copy of the contextvars.

.. versionchanged:: 1.4.0
   Updates reach the callback as the tracker sends them, about once a second, each
   with the counts of the moment it was sent.

.. _progress-cancel:

Cancel a run
------------

Call :meth:`~birdnet.AcousticSessionBase.cancel` on the session while a run is in
progress, from any thread, the progress callback included. ``predict``, ``encode`` and
their ``_arrays`` variants give you no session to cancel: use ``predict_session`` or
``encode_session``, or raise from the callback (`Stop a run from the callback`_).

``cancel()`` sets a flag that the session's processes watch and returns at once.
Within about a second the run raises :exc:`RuntimeError` without a ``__cause__``:
:errmsg:`Analysis was cancelled. Please check the logs: …`, followed by the path of the
session log.

* **Cancel or failure.** birdnet has no exception type of its own for a cancel, and a
  failure that records no cause ends with the same message: keep a flag that says your
  code called ``cancel()``.
* **A late cancel.** A ``cancel()`` that comes as the run ends can let it return its
  result, or make it raise :errmsg:`The run was cancelled while collecting …`
  (:ref:`errors-failed-run`).
* **Leaving the block.** It waits for the processes. A worker first finishes loading
  its model or the batch it is running, and the teardown budget of
  :bn-const:`birdnet.acoustic.inference.process_manager.TEARDOWN_BUDGET_S | int` s
  bounds the wait (:ref:`pipeline-limits`).
* **The next run.** Leave the block and enter the session again first, also after a
  ``cancel()`` that found no run in progress (:ref:`sessions-recover`). Outside the
  block, ``cancel()`` raises :exc:`RuntimeError` (:ref:`api-sessions-state-errors`).

birdnet sets no signal handlers. What a run does on :kbd:`Ctrl+C` and ``SIGTERM``, and
how a signal handler calls ``cancel()``, is on :ref:`processes-interrupt`.

.. _progress-stop-button:

Add a stop button
-----------------

In an application, the analysis runs on a thread of its own, and the stop button calls
``cancel()`` from the interface thread. This script plays both parts without a GUI
toolkit: its main thread stands in for the interface, prints each update and presses
"Stop" at 25 %.

.. code-block:: python

   import queue
   import threading

   import birdnet

   updates: queue.Queue[birdnet.AcousticProgressStats] = queue.Queue()


   def on_progress(stats: birdnet.AcousticProgressStats) -> None:
     # birdnet's dispatcher thread: hand the update over and return at once.
     updates.put(stats)


   def analyze(session: birdnet.AcousticPredictionSession, outcome: dict) -> None:
     # One run per with block, so a cancel never meets a later run.
     try:
       with session:
         outcome["result"] = session.run("recordings")
     except Exception as error:
       outcome["error"] = error


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     session = model.predict_session(
       show_stats="progress", progress_callback=on_progress
     )
     outcome: dict = {}
     worker = threading.Thread(target=analyze, args=(session, outcome))
     worker.start()

     stop_pressed = False
     # This loop stands in for the event loop of the interface.
     while worker.is_alive() or not updates.empty():
       try:
         stats = updates.get(timeout=0.1)
       except queue.Empty:
         continue
       print(f"{stats.progress_pct:5.1f} %  {stats.est_remaining_time_hhmmss} left")
       if stats.progress_pct >= 25 and not stop_pressed:
         stop_pressed = True  # The user presses "Stop".
         try:
           session.cancel()
         except RuntimeError:
           pass  # The session has closed already: the run is over.
     worker.join()

     if "result" in outcome:
       print("Done:", outcome["result"].n_inputs, "files")
     elif stop_pressed:
       print("Stopped by the user")
     else:
       raise outcome["error"]

With one worker on an Apple M1, it printed:

.. code-block:: text

     6.2 %  0:00:16 left
    23.8 %  0:00:07 left
    40.0 %  0:00:05 left
   Stopped by the user

What makes it work:

* ``on_progress`` only puts each update on a queue for the event loop.
* ``analyze`` enters, runs and leaves the session on the worker thread, so the
  interface never waits for the processes to stop. The next analysis enters the
  session again, with new processes, as a cancelled session requires.
* ``cancel()`` comes in answer to an update, so the session has been entered; a press
  before the first update has to wait for it. The ``try`` covers a press after the
  block was left.
* ``stop_pressed`` tells a stop from a failure.

.. _progress-callback-errors:

Stop a run from the callback
----------------------------

To stop ``predict`` or another method that gives you no session, raise an exception in
the progress callback: that cancels the run, and the callback gets no more updates.
The run raises :exc:`RuntimeError` whose message starts with the class name and the
message of your exception and whose ``__cause__`` is that exception
(:ref:`errors-failed-run`). This holds for any exception, :exc:`SystemExit` included,
and also on the closing update. An exception class of your own tells the stop from a
failure:

.. code-block:: python

   import threading

   import birdnet


   class StopRequested(Exception):
     """Raised by the progress callback to stop the analysis."""


   stop = threading.Event()


   def on_progress(stats: birdnet.AcousticProgressStats) -> None:
     if stop.is_set():
       raise StopRequested("stopped by the user")


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # Any thread can set the event; here a timer does it after 3 s.
     threading.Timer(3.0, stop.set).start()
     try:
       result = model.predict(
         "recordings", show_stats="progress", progress_callback=on_progress
       )
     except RuntimeError as error:
       if not isinstance(error.__cause__, StopRequested):
         raise
       print("Stopped:", error.__cause__)
     else:
       print("Done:", result.n_inputs, "files")

With one worker on an Apple M1, it printed ``Stopped: stopped by the user``.

The callback acts only when it is called, at the next update, and the first update
comes once a worker has finished a batch. So a raise cannot stop a run while the
workers start; ``cancel()`` can, within about a second.

.. versionchanged:: 1.4.0
   The error starts with the type and the message of the callback's exception and has
   it as its cause, and an exception that is not an :exc:`Exception` fails the run at
   once.
