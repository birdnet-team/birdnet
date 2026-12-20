Progress, downloads and logging
===============================

A running acoustic analysis passes :class:`~birdnet.AcousticProgressStats` updates to
its ``progress_callback``, a model download passes :class:`~birdnet.DownloadProgress`
events to the callback you register, and birdnet logs to the logger that
:func:`~birdnet.get_package_logger` returns.

.. currentmodule:: birdnet

.. _api-progress-analysis:

Progress of an analysis
-----------------------

The six analysis methods of every acoustic model take a ``progress_callback``, which
needs ``show_stats`` set to ``"progress"`` or ``"benchmark"``. :doc:`/apps/progress`
shows how to drive a progress bar with it and how to cancel a run. Each update is a new
object that birdnet does not change afterwards, so the callback may keep it.

.. autoclass:: AcousticProgressStats
   :members: est_remaining_time_hhmmss

.. _api-progress-fields:

When the fields are set
^^^^^^^^^^^^^^^^^^^^^^^

Some fields hold a value only once birdnet knows the length of every input, which it
reads while the analysis runs. A completed run in which no worker finishes a batch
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

The other fields are always set, although a median among them can be NaN.

.. _api-progress-stage-stats:

Statistics of the pipeline stages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These classes are the types of ``producer_stats``, ``buffer_stats`` and
``worker_stats``. They are not exported, so a release can move them: read their
attributes, but do not import them. :ref:`pipeline-stages` describes the producers,
the slots and the workers.

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.ProducerStats
   :members:

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.BufferStats
   :members:

.. autoclass:: birdnet.acoustic.inference.core.perf_tracker.WorkerStats
   :members:

.. _api-progress-downloads:

Download progress
-----------------

A download progress callback receives a :class:`DownloadProgress` for every event of
the downloads of :func:`load` and :func:`load_perch_v2`, in place of their progress
bar. :doc:`/apps/downloads` shows how to report and cancel downloads, and
:ref:`cache-downloads` states the retries and the checksum check.

.. autofunction:: set_download_progress_callback

.. autofunction:: download_progress_callback

.. autofunction:: get_download_progress_callback

.. autodata:: DownloadProgressCallback

   The type of a download progress callback, a function of one
   :class:`DownloadProgress` whose return value is ignored.

.. autoclass:: DownloadProgress
   :members: fraction, is_terminal

.. autodata:: DownloadStatus

   The type of :attr:`DownloadProgress.status`, whose five values
   :class:`DownloadProgress` explains.

.. _api-progress-logging:

Logging
-------

birdnet logs to loggers below the logger named ``birdnet``. :doc:`/apps/logging` covers
logging in an application, and :ref:`pipeline-session-logs` lists the log files of an
acoustic session.

.. autofunction:: get_package_logger
