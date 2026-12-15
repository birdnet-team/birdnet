Per-file results
================

``on_file_complete`` hands the result of each audio file to your code as soon as the
file is analyzed, while the run goes on with the others. :doc:`/guides/large-datasets`
builds a resumable batch script on it.

.. _per-file-results-receive:
.. _per-file-results-contents:

Receive each file's result
--------------------------

Pass a function of one argument as ``on_file_complete`` to ``predict``, ``encode``,
``predict_session`` or ``encode_session`` of an acoustic model. This script writes one
CSV file per recording into the folder ``results``, which must exist; recordings whose
names differ only in folder or suffix overwrite each other's file:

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

.. code-block:: text

   site-a.wav 40 segments
   site-b.wav 40 segments
   combined result: 2 files

Each call receives the result of one file, of the class the run returns
(:ref:`api-results-classes`), cut to exactly that file's segments: ``inputs[0]`` is its
absolute path. A file that could not be opened gets a call too, with no segments and
marked unprocessable (:ref:`errors-unreadable-files`). birdnet ignores the return
value.

.. versionadded:: 1.0.0

.. _per-file-results-only:

Do without the combined result
------------------------------

Pass ``keep_result=False`` with ``on_file_complete`` when the calls save all you
need. The segments of a file then exist only in the result its call receives:

.. code-block:: python

   result = model.predict("recordings", on_file_complete=save, keep_result=False)
   print(result.n_inputs, "files,", result.max_n_segments, "segments")

.. code-block:: text

   site-a.wav 40 segments
   site-b.wav 40 segments
   2 files, 0 segments

The returned result still names the files, their durations and the unprocessable
ones, and its exports have no rows. The run holds the files in progress in memory,
where it otherwise holds every file, each as long as the longest one
(:ref:`performance-result`). Without ``on_file_complete`` it raises a
:exc:`ValueError` (:errmsg:`keep_result=False needs on_file_complete`).
A run still takes no more files than ``max_n_files``
(:ref:`acoustic-models-parameters`).

.. versionadded:: 1.7.0

.. _per-file-results-when:

When and where it runs
----------------------

* **On a thread of your process**, one call after another, never in the processes of
  the session (:ref:`pipeline-stages`). Hand data for a GUI to its event loop
  (:ref:`progress-threads`). The thread gets a copy of the ``contextvars`` of the
  thread that entered the session.
* **In the order the files finish**, not in the order of the inputs.
* **Before the run returns.** ``run``, ``predict`` and ``encode`` return only after
  every call has returned, so a slow callback delays the return.
* **Without holding up the run, until 256 MiB of results wait.** While the callback
  is slower than the files finish, the results waiting for it pile up in your
  process, on top of the combined result if the run keeps one
  (:ref:`performance-result`). At 256 MiB the session reads no further audio until
  the callback has brought them down to half of that; what it has read by then
  still arrives.

  .. versionchanged:: next
     The waiting results have a bound; they grew for as long as the callback was
     the slower one.

Import pyarrow on the main thread before a callback writes Parquet or Arrow: a first
import on a callback thread can crash the process later.

.. _per-file-results-errors:

When the callback raises
------------------------

An :exc:`Exception` from the callback cancels the run, which raises a
:exc:`RuntimeError` with your exception as its ``__cause__`` (:ref:`errors-failed-run`).
A :exc:`SystemExit` or another exception that is not an :exc:`Exception` makes the run
wait forever: catch :exc:`BaseException` in the callback and raise a
:exc:`RuntimeError` from it. A run that fails for another
reason raises without waiting for the callback, and calls for files that finished
before can still come until the session is left. What the callback saved stays saved.

.. _per-file-results-limits:

What it does not do
-------------------

* **It does not make the result smaller.** The run still returns the combined result of
  all its files, unless you pass ``keep_result=False`` (:ref:`per-file-results-only`).
* **It does not resume a run.** Skipping the files your callback saved is up to your
  script (:ref:`large-datasets-resume`).
* **It does not take arrays.** ``predict_arrays`` and ``encode_arrays`` have no
  ``on_file_complete``, and ``run_arrays`` of a session created with it raises
  :exc:`RuntimeError`.
