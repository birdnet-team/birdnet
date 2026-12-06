Per-file results
================

``on_file_complete`` hands the result of each audio file to your code as soon as the
file is analyzed, while the run goes on with the others. Use it to save each file as it
finishes or to show detections during a long run. This page states the contract of the
callback; :doc:`/guides/large-datasets` builds a resumable batch script on it.

.. _per-file-results-receive:

Receive each file's result
--------------------------

Pass a function of one argument as ``on_file_complete`` to ``predict``, ``encode``,
``predict_session`` or ``encode_session`` of an acoustic model. In a run that completes,
birdnet calls it once for each file. This script writes one CSV file per recording,
named after it, into the folder ``results``, which must exist. Recordings whose names
differ only in their folder or suffix overwrite each other's file:

.. code-block:: python

   from pathlib import Path

   import birdnet


   def save(result):
     path = Path(result.inputs[0])
     # silent: no progress bar for every file
     result.to_csv(f"results/{path.stem}.csv", silent=True)
     print(path.name, result.max_n_segments, "segments")


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings", on_file_complete=save)
     print("combined result:", result.n_inputs, "files")

With a folder of two 120-second recordings, one run printed:

.. code-block:: text

   site-a.wav 40 segments
   site-b.wav 40 segments
   combined result: 2 files

birdnet ignores the function's return value. A value that is not callable raises
:exc:`TypeError` when the session is created, before any process starts:
:errmsg:`on_file_complete must be callable`.

.. versionadded:: 1.0.0

.. _per-file-results-contents:

What each result holds
----------------------

Each call receives the result of one file (:ref:`api-results-classes`): an
:class:`~birdnet.AcousticFilePredictionResult` from ``predict`` and prediction
sessions, an :class:`~birdnet.AcousticFileEncodingResult` from ``encode`` and encoding
sessions.

* ``n_inputs`` is 1, and ``inputs[0]`` is the absolute path of the file, as a string.
* The arrays are copies of the file's rows of the combined result, with the same
  settings and model metadata, cut to exactly the file's segments: ``max_n_segments``
  is its segment count, and no position lies past the end of the file.
* A file that could not be opened gets a call too, with no segments and a duration of
  0.0, marked unprocessable:
  :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs` holds ``0`` (a
  method on encoding results), and on a prediction result
  :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files` returns its path.
  A file that opens but holds no audio has no segments either, but is not marked.
* ``input_durations`` is float32 (:ref:`result-formats-times`).

.. _per-file-results-when:

When and where it runs
----------------------

* **On a thread of your process.** birdnet calls the function on the daemon thread
  ``<h>-FileCompletionDispatcher``, ``<h>`` being the session's hash
  (:ref:`pipeline-stages`), one call after another. The processes of the session never
  call it, so a function defined in a notebook works (:ref:`processes-notebooks`). It
  is not the thread of a GUI's event loop: hand the data to that thread
  (:ref:`progress-threads`).
* **With your context variables.** The thread starts when the session is entered, with
  a copy of the ``contextvars`` of the thread that entered it; ``predict`` and
  ``encode`` enter their session inside the call.
* **In the order the files finish**, not in the order of the inputs: in one run with
  ``n_producers=2``, ``site-b.wav`` came before ``site-a.wav``. The thread that called
  the run looks for finished files whenever a worker's output arrives and once at the
  end, so a call can wait for the next output.
* **Before the run returns.** ``run``, ``predict`` and ``encode`` return only after
  every call has returned. No time limit applies to your function, so a slow one delays
  the return.
* **Without holding up the run.** Your process copies the arrays of each finished file
  into a queue and goes on without waiting for the callback. The queue has no limit:
  while the callback is slower than the files finish, the copies pile up in your
  process, on top of the combined result (:ref:`performance-result`).

Import pyarrow on the main thread before a callback writes Parquet or Arrow: each
entry of a session starts a new callback thread, and with pyarrow 25.0.0 on Python 3.13
on macOS, a first import on one such thread crashed the process when a later one used
pyarrow (:ref:`large-datasets-script`,
:ref:`known limitation <known-limitations-pyarrow-callback>`).

.. _per-file-results-errors:

When the callback raises
------------------------

An :exc:`Exception` that the callback raises cancels the run: no later file gets a
call, and the run raises a :exc:`RuntimeError` with your exception as its
``__cause__`` (:ref:`errors-failed-run`).

.. warning::

   An exception that is not an :exc:`Exception`, such as :exc:`SystemExit` from
   :func:`sys.exit`, is not caught: the callback's thread ends, and the run waits until
   another thread cancels its session. ``predict`` and ``encode``, which give you no
   session to cancel, wait forever
   (:ref:`known limitation <known-limitations-callback-exit>`).

A run that fails for any other reason, or is cancelled, raises without waiting for the
callback. Calls for files that had finished before can come after it raised; leaving
the session waits for them within the teardown budget (:ref:`pipeline-leaving`), and
``predict`` and ``encode`` leave theirs before they raise. What the callback saved
stays saved, also when a later file fails the run, for example with audio that cannot
be decoded (:ref:`errors-unreadable-files`).

.. _per-file-results-limits:

What it does not do
-------------------

* **It does not make the result smaller.** The run still builds and returns the
  combined result of all its files. To bound the memory, pass the files to one session
  in chunks (:ref:`performance-result`).
* **It does not resume a run.** birdnet records nothing about which files were done:
  skipping the files your callback saved is up to your script
  (:ref:`large-datasets-resume`).
* **It does not take arrays.** ``predict_arrays`` and ``encode_arrays`` have no
  ``on_file_complete``, and ``run_arrays`` of a session created with it raises
  :exc:`RuntimeError` before it checks its inputs:
  :errmsg:`on_file_complete is only supported for file inputs (run), not run_arrays.`
  The session can run files afterwards.
