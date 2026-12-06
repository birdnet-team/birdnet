Progress, downloads and logging
===============================

birdnet reports on its work to your code in three ways. A running acoustic analysis
passes :class:`~birdnet.AcousticProgressStats` updates to its ``progress_callback``, a
model download passes :class:`~birdnet.DownloadProgress` events to the callback you
register for the process, and birdnet's log records go to the logger that
:func:`~birdnet.get_package_logger` returns.

.. currentmodule:: birdnet

.. _api-progress-analysis:

Progress of an analysis
-----------------------

The six analysis methods of every acoustic model, ``predict``, ``predict_arrays``,
``encode``, ``encode_arrays``, ``predict_session`` and ``encode_session``, take a
``progress_callback``. birdnet calls it with an :class:`AcousticProgressStats` while a
run goes on and once more when the run completes. :doc:`/apps/progress` shows how to
drive a progress bar with it and how to cancel a run from it.

The callback needs ``show_stats`` set to ``"progress"`` or ``"benchmark"``. Otherwise
the call raises :exc:`ValueError` before any process starts:
:errmsg:`Progress callback can only be used when 'show_stats' is set to 'progress' or
'benchmark'.`

.. code-block:: python

   import birdnet


   def report(stats: birdnet.AcousticProgressStats) -> None:
     if stats.total_segments is None:
       print(f"{stats.processed_batches} batches, total not known yet")
     else:
       print(
         f"{stats.progress_pct:5.1f} %  {stats.processed_segments}/"
         f"{stats.total_segments} segments  {stats.est_remaining_time_hhmmss} left"
       )
     if stats.finished:
       print(f"finished after {stats.wall_time_s:.1f} s")


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     model.predict("soundscape.wav", show_stats="progress", progress_callback=report)

One run on an Apple M1 with one worker printed these lines, followed by the summary
that ``show_stats="progress"`` prints when a run ends (not shown here):

.. code-block:: text

    10.0 %  4/40 segments  0:00:10 left
    45.0 %  18/40 segments  0:00:03 left
    87.5 %  35/40 segments  0:00:01 left
   100.0 %  40/40 segments  0:00:00 left
   100.0 %  40/40 segments  0:00:00 left
   finished after 3.4 s

Tell the end of a completed run by ``finished``, not by ``progress_pct``:

* The update with ``finished`` set can repeat the figures of the update before it, as
  in the output above.
* A run without segments, such as one whose inputs cannot be read, ends with
  ``progress_pct`` at 0.0.

A run that is cancelled or fails can end without the update with ``finished`` set, and
its call raises instead. Close a progress display when the call returns or raises.

Each update is a new object that birdnet does not change afterwards, so the callback
may keep it. Annotate the callback with :class:`AcousticProgressStats`: the classes of
its three nested objects are not exported (`Statistics of the pipeline stages`_).

.. autoclass:: AcousticProgressStats
   :members: est_remaining_time_hhmmss

.. _api-progress-fields:

When the fields are set
^^^^^^^^^^^^^^^^^^^^^^^

Which fields hold a value depends on whether birdnet knows the length of every input
yet. It reads the lengths from the file headers, or the array shapes, while the
analysis runs, so with many inputs the first updates can come before it knows them all.
A completed run in which no worker finishes a batch, such as a run without segments,
sends one update only, the one with ``finished`` set:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Fields
     - Some lengths unknown
     - All lengths known
     - No batch finished
   * - ``worker_stats``
     - set
     - set
     - ``None``
   * - ``total_segments``, ``est_remaining_time_s``, ``speed_xrt``,
       ``speed_seg_per_s``
     - ``None``
     - set
     - ``None``
   * - ``processed_segments``, ``progress_pct``
     - ``0`` and ``0.0``
     - set
     - ``0`` and ``0.0``

The other fields are always set, although a median among them can be NaN, as the class
entry above explains.

.. _api-progress-stage-stats:

Statistics of the pipeline stages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The three classes below are the types of ``producer_stats``, ``buffer_stats`` and
``worker_stats``. They are not exported from ``birdnet``, so they are documented under
their module path, which a release can change: read their attributes, but do not import
them.

They describe the producers, the slots and the workers of an analysis: producer
processes read the audio and cut it into batches of segments, which travel to the
worker processes in slots of shared memory, and the workers run the model on them.
:ref:`The pipeline reference <pipeline-stages>` describes these stages in full.

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.ProducerStats
   :members:

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.BufferStats
   :members:

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.WorkerStats
   :members:

.. _api-progress-downloads:

Download progress
-----------------

:func:`load` and :func:`load_perch_v2` download the files of a model that are missing
from the model cache. A download progress callback receives a :class:`DownloadProgress`
for every event of those downloads, in place of the progress bar they print otherwise.
Register it with :func:`set_download_progress_callback` until you replace it, or with
:func:`download_progress_callback` for the duration of a ``with`` block;
:func:`get_download_progress_callback` returns the one registered.

The :doc:`download progress guide </apps/downloads>` shows how to report downloads in an
application and cancel one. :ref:`Download behavior <cache-downloads>` in the model
cache reference states the retries, the waits between them and the checksum check.

.. autofunction:: set_download_progress_callback

.. autofunction:: download_progress_callback

.. autofunction:: get_download_progress_callback

.. autodata:: DownloadProgressCallback

   The type of the ``callback`` that :func:`set_download_progress_callback` and
   :func:`download_progress_callback` take, a function of one
   :class:`DownloadProgress` whose return value is ignored.

.. autoclass:: DownloadProgress
   :members: fraction, is_terminal

.. autodata:: DownloadStatus

   The type of :attr:`DownloadProgress.status`. :class:`DownloadProgress` explains its
   five values.

.. _api-progress-logging:

Logging
-------

birdnet logs through Python's :mod:`logging` module, to loggers below the logger named
``birdnet``, which :func:`get_package_logger` returns. Its entry below says what
importing birdnet sets on that logger and how to see the records.

The :doc:`logging guide </apps/logging>` covers logging in an application, and the
pipeline reference lists the log files of an acoustic session
(:ref:`pipeline-session-logs`).

.. autofunction:: get_package_logger
