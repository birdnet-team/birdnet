Progress and cancellation
=========================

An acoustic analysis can call a function of yours with a progress update about once a
second, and a running session can be cancelled from any thread.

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

.. code-block:: text

   100%|██████████| 80/80 [00:08<00:00,  9.28seg/s]

Every analysis method of an acoustic model and its sessions take the two arguments;
the geo models report no progress. The callback needs ``show_stats`` set to
``"progress"``, which starts a performance tracker process and prints a summary after
each run, or ``"benchmark"``, which also writes the statistics of each run to a folder
(:ref:`pipeline-benchmark-folder`). Otherwise the call raises :exc:`ValueError`.

.. _progress-fields:

Read an update
--------------

Each update is a new :class:`~birdnet.AcousticProgressStats`, which the callback may
keep. :attr:`~birdnet.AcousticProgressStats.progress_pct` drives a bar from 0 to 100,
:attr:`~birdnet.AcousticProgressStats.est_remaining_time_hhmmss` shows the time left,
and :attr:`~birdnet.AcousticProgressStats.finished` is ``True`` on the update that
closes a completed run (:ref:`api-progress-fields`). Until birdnet knows the length of
every input and a worker has finished a batch, ``total_segments`` and the estimates are
``None`` and ``progress_pct`` is 0.0.

Close the display on ``finished``, not on ``progress_pct``: a run without segments sends
a single update with ``progress_pct`` at 0.0, and a run closes below 100 when a file
has fewer segments than its length gives (:ref:`analyze-recordings-unreadable`). A
cancelled or failed run raises without that update: close the display then too.

.. _progress-threads:

Pass updates to an interface
----------------------------

birdnet calls the callback in your process, on a thread of its own
(:ref:`pipeline-names`), with a copy of the :mod:`contextvars` of the thread that
entered the session. Change no widgets from it: hand each update to the interface
thread, for example through a :class:`queue.Queue`, and return. Updates that arrive
while the callback still runs reach it as the newest one only, and ``run`` returns only
after the callback has returned from the closing update: a callback that blocks holds
the run, so never make it wait for a thread that waits for ``run``. ``on_file_complete``
runs on a thread of its own as well (:ref:`per-file-results-when`).

.. versionchanged:: 1.0.0
   The callback runs on a background thread, with a copy of the contextvars.

.. versionchanged:: 1.4.0
   Updates reach the callback as the tracker sends them, about once a second, each
   with the counts of the moment it was sent.

.. _progress-cancel:

Cancel a run
------------

Call :meth:`~birdnet.AcousticSessionBase.cancel` on the session from any thread, the
progress callback included. It returns at once, and within about a second the run
raises :exc:`RuntimeError` without a ``__cause__`` (:ref:`errors-failed-run`). A
failure that records no cause raises the same message, so keep a flag that says your
code called ``cancel()``; a ``cancel()`` that comes as the run ends can let it return
its result. Before the next run, leave the block and enter the session again
(:ref:`sessions-recover`).

``predict`` and the other analysis methods give you no session to cancel: raise an
exception in the progress callback instead, and the run raises :exc:`RuntimeError` with
your exception as its ``__cause__``. The callback acts only at the next update, so it
cannot stop a run while the workers start. Signals are on :ref:`processes-interrupt`.

.. versionchanged:: 1.4.0
   The error starts with the type and the message of the callback's exception and has
   it as its cause, and an exception that is not an :exc:`Exception` fails the run at
   once.

.. _progress-stop-button:

Add a stop button
-----------------

The analysis runs on a thread of its own, and the stop button calls ``cancel()`` from
the interface thread, for which the main thread of this script stands in:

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

.. code-block:: text

     6.2 %  0:00:16 left
    23.8 %  0:00:07 left
    40.0 %  0:00:05 left
   Stopped by the user

``cancel()`` comes in answer to an update, so the session has been entered: a press
before the first update has to wait for it.
