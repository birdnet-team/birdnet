birdnet-benchmark
=================

``birdnet-benchmark`` runs one acoustic prediction over audio files and folders and
reports how fast it ran and how much memory it used. It prints a status line about once
a second while the run goes on and a summary when it ends, and writes two statistics
files. Every install of birdnet adds the command. This page specifies its options, exit
codes, output and files; :doc:`/deployment/benchmarking` shows how to measure with it.

.. _cli-run:

What a run does
---------------

This command analyzes the folder ``recordings/`` with BirdNET 3.0 on the ``onnx``
backend and one worker:

.. code-block:: bash

   birdnet-benchmark recordings/ -m 3.0 -b onnx -w 1

The command runs the official BirdNET models and Perch v2 only, and it only predicts: it
loads no custom classifier and computes no embeddings. A run takes these steps, in this
order:

1. The command sets ``TF_CPP_MIN_LOG_LEVEL`` to ``3`` and raises the ``birdnet``
   logger to ``DEBUG`` (`Logging and environment`_).
2. It reads the options. An option error ends it with exit code 2 before anything
   loads.
3. It loads the model with :func:`~birdnet.load`: ``"acoustic"``, the version from
   ``-m``, the backend from ``-b``, ``precision`` from ``--precision`` and, on the
   ``tf`` backend, ``library`` from ``--tf-library``. With ``--use-perch`` it calls
   :func:`~birdnet.load_perch_v2` with the first ``-d`` value instead. A model that is
   not in the cache yet is downloaded now (:ref:`cache-downloads`).
4. It calls ``predict`` of the model once, on all inputs, with the arguments listed
   under `Arguments passed to predict`_. ``predict`` checks the inputs and the values
   of the options at this point, after the model has loaded.
5. While the run goes on, it prints the `Status line`_. When the run ends, birdnet
   prints its summary and, with ``--show-stats benchmark``, writes the statistics and
   the result of the run into the session's benchmark folder (`Summaries and
   clocks`_).
6. It writes ``benchmark_stats.json`` and ``benchmark_stats.txt`` and prints their
   paths (`Files`_). After a run in which no worker finished a batch it writes neither
   file and ends with exit code 1 (`Errors after the options are read`_).

.. _cli-options:

Usage and options
-----------------

The list below comes from the command's own parser and reads like
``birdnet-benchmark --help`` of this release: the help text of each option that takes a
value ends with its default. A note after a help text gives the limit that ``predict``
checks once the model has loaded. A long option can be shortened to any prefix that
names only that option, such as ``--work`` for ``--workers``.

.. argparse::
   :module: birdnet_benchmark.cli
   :func: build_parser
   :prog: birdnet-benchmark
   :nodefault:

   FILE_OR_FOLDER : @after
      A folder is searched recursively for files with a suffix birdnet reads, and a
      file named here must have such a suffix (:ref:`analyze-recordings-formats`). A
      path given twice is analyzed once.

   -m --model-version : @after
      .. versionchanged:: 1.6.0
         ``3.0`` runs on the ``onnx`` and ``pt`` backends.

   -p --producers : @after
      At most ``multiprocessing.cpu_count()``.

   -w --workers : @after
      At most the number of logical cores.

   -k --top-k : @after
      At most the number of classes of the model.

   -s --batch-size : @after
      At most the largest batch size of the backend, which
      :ref:`the support matrix <support-matrix-official-limits>` lists.

   -d --devices : @after
      Each value must contain ``CPU`` or ``GPU``; :ref:`the backends reference
      <backends-device>` gives the grammar of a device. ``-d`` takes every value up to
      the next option, so write the inputs before it: in
      ``birdnet-benchmark -d GPU:0 GPU:1 recordings/`` the parser takes ``recordings/``
      for a device and finds no input.

   -o --overlap : @after
      From 0 up to, not including, the segment length of the model.

   -c --confidence : @after
      Any number; :ref:`the scores guide <scores-thresholds>` explains thresholds.

   --speed : @after
      From 0.01 to 100; :ref:`the segments guide <segments-speed>` explains the
      factor.

   --show-stats : @after
      .. versionchanged:: next
         The choices ``no`` and ``minimal`` are removed: with either, the run failed
         once the model had loaded.

   --use-perch : @after
      .. versionchanged:: 1.6.0
         The command runs the model; it loaded Perch v2 and exited before.

.. _cli-predict-arguments:

Arguments passed to predict
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The command passes these arguments to ``predict`` of the model, such as
:meth:`~birdnet.AcousticModelV3_0.predict`. Pass the same ones to reproduce a run in
your own code:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Argument
     - Value
   * - ``inp``
     - the ``FILE_OR_FOLDER`` paths, as a set
   * - ``top_k``, ``n_producers``, ``n_workers``, ``batch_size``
     - ``-k``, ``-p``, ``-w``, ``-s``
   * - ``overlap_duration_s``, ``speed``, ``prefetch_ratio``
     - ``-o``, ``--speed``, ``--prefetch-ratio``
   * - ``default_confidence_threshold``, ``half_precision``
     - ``-c``, ``--half-precision``
   * - ``device``
     - one ``-d`` value as a string, several as a list
   * - ``show_stats``
     - ``--show-stats``
   * - ``progress_callback``
     - the function that prints the status line
   * - ``apply_sigmoid``, ``sigmoid_sensitivity``
     - ``True`` and ``1.0``; ``False`` and ``None`` with ``--use-perch``
   * - ``bandpass_fmin``, ``bandpass_fmax``
     - the model's whole range, from ``get_sig_fmin()`` and ``get_sig_fmax()``
   * - ``custom_species_list``, ``custom_confidence_thresholds``,
       ``max_audio_duration_min``
     - ``None``

The other arguments, ``apply_softmax``, ``on_file_complete`` and, for BirdNET 3.0,
``segment_size_s``, keep the defaults of ``predict``, so a 3.0 model analyzes segments
of 3 s.

``-w`` and ``-s`` always reach ``predict``, so ``predict`` never chooses a worker count
or a batch size itself. Neither the worker count fitted to the memory
(:ref:`performance-default-workers`) nor the defaults on a Mac's GPU
(:ref:`mac-gpu-run`) apply to the command.

.. _cli-exit-codes:

Exit codes and errors
---------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 12 88

   * - Code
     - When
   * - ``0``
     - The run finished and both statistics files were written, or ``-h``
       (``--help``) printed the help without a run.
   * - ``2``
     - The parser refused an option or a value. The command prints its usage and a line
       ``birdnet-benchmark: error: …`` to standard error, before it loads anything.
   * - ``1``
     - Any other error: the exception ends the command, with a Python traceback on
       standard error. A run in which no worker finished a batch ends with one line
       there instead (`Errors after the options are read`_).

.. _cli-option-errors:

Option errors
^^^^^^^^^^^^^

The parser checks each value and names the option before its message. For example,
``birdnet-benchmark soundscape.wav -w 0`` prints its usage and ends with:

.. code-block:: text

   birdnet-benchmark: error: argument -w/--workers: Value needs to be greater than zero!

The command's own checks give these messages:

* :errmsg:`Value needs to be greater than zero!`: a ``0`` in ``-p``, ``-w``, ``-k`` or
  ``-s``, or a ``--speed`` of 0 or less, or ``nan``;
* :errmsg:`Value needs to be an integer!`: anything but digits in ``-p``, ``-w``,
  ``-k``, ``-s`` or ``--prefetch-ratio``, a sign included, so ``-w -1`` and ``-w +2``
  get this message;
* :errmsg:`Value needs to be a decimal number!`: a value of ``-o``, ``-c`` or
  ``--speed`` that is not a number;
* :errmsg:`Value must not be empty or whitespace!`: an empty ``-d`` value, or one of
  whitespace only.

Other messages come from :mod:`argparse` itself, such as :extmsg:`the following
arguments are required: FILE_OR_FOLDER`, :extmsg:`unrecognized arguments: -f` and
:extmsg:`argument --show-stats: invalid choice: 'no'`.

.. _cli-run-errors:

Errors after the options are read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These end the command with exit code 1:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 44 34

   * - When
     - Cause
     - Exception
   * - Before the model loads
     - ``--use-perch`` without ``-b pb``, or with a ``--precision`` other than
       ``fp32``
     - :exc:`ValueError`: :errmsg:`The Perch v2 model is only available with the
       Protobuf backend.`, :errmsg:`The Perch v2 model only supports 'fp32'
       precision.`
   * - While the model loads
     - a combination of ``-m``, ``-b`` and ``--precision`` that
       :func:`~birdnet.load` does not accept, a missing runtime, a download that
       fails or is refused
     - those of :func:`~birdnet.load` and :func:`~birdnet.load_perch_v2`
       (:doc:`/reference/api/loading`)
   * - When ``predict`` starts
     - an input that does not exist, a file with a suffix birdnet does not read, no
       audio file in any of the inputs, a value outside the limits in
       `Usage and options`_, a device list whose length differs from ``-w``, a device
       other than ``CPU`` on the ``tf`` backend
     - :exc:`ValueError`, with the messages :doc:`/help/troubleshooting` lists
   * - During the run
     - a process of the analysis failed or died
     - :exc:`RuntimeError`: the cause where birdnet knows it, then
       :errmsg:`Analysis was cancelled. …` with the path of the session log
       (:ref:`errors-failed-run`)

A run in which no worker finished a batch, such as one whose inputs could not be read or
hold no audio, also ends with exit code 1, after birdnet's summary, but without a
traceback. The command writes no statistics file then, so the files of the run before
stay in place, and prints one line to standard error:
:errmsg:`birdnet-benchmark: no segment was analyzed, most likely because no input could
be read as audio, so no benchmark statistics were written.`

.. versionchanged:: next
   Such a run ended with an :exc:`AssertionError` without a message.

A path that does not exist fails only after the model has loaded. With TensorFlow
installed, ``birdnet-benchmark missing.wav`` loads the default model, BirdNET 2.4 on the
``tf`` backend with ``tflite``, then ends with :errmsg:`Input path '…' was not found.`
Without TensorFlow, loading that model fails first, with :errmsg:`requires TensorFlow,
which is not installed.`

.. _cli-status-line:

Status line
-----------

The command prints one line for each progress update to standard output. On an Apple M1
the command under `What a run does`_ ended with this line, printed as one line and
split here into groups of fields:

.. code-block:: text

   MEM: 424 M; BUF: 2.0/2;
   P-SPEED: 42 xRT [14 seg/s]; P-WAIT: 54.77 ms; P-BATCH: 4.77 ms;
   P-SEARCH: 0.02 ms; P-FLUSH: 0.17 ms;
   W-SPEED: 45 xRT [15 seg/s]; W-WAIT: 0.01 ms; W-SEARCH: 0.01 ms; W-JOB: 0.01 ms;
   W-COPY: 0.00 ms; W-INFER: 62.28 ms; W-ADD: 0.35 ms; BUSY: 1.0/1;
   PROG: 100.0 %; ETA: 0:00:00; Status: True

The first line comes once a worker has finished its first batch, the next ones about
once a second, and a last one with ``Status: True`` when the run ends. Updates that
arrive together are printed as the newest one only.

Each field prints a value of the :class:`~birdnet.AcousticProgressStats` the update
carries. A median covers either the last 5 samples, taken about once a second, or the
last 10 batches of all producers or of all workers together:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 60 26

   * - Field
     - Value
     - Taken as
   * - ``MEM``
     - Memory of the command's process and of all processes it started, in MiB
       (printed as ``M``): the unique set size of each process where the system
       allows reading it, the resident set size otherwise
       (:attr:`~birdnet.AcousticProgressStats.memory_usage_MiB`). Neither the line
       nor the statistics files record which of the two was counted.
     - median of 5 samples
   * - ``BUF``
     - Slots that are not free, over the number of slots,
       ``-w × (1 + --prefetch-ratio)``
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.BufferStats.filled_slots`)
     - median of 5 samples
   * - ``P-SPEED``
     - Segments the producers delivered, times the segment length, over the mean time
       from the start of the run to each producer's latest batch; then segments per
       second
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.ProducerStats.speed_xrt`)
     - last sample
   * - ``P-WAIT``
     - Time a producer waited for a free slot
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.ProducerStats.wait_ms`)
     - median of 10 batches
   * - ``P-BATCH``
     - Time a producer took to read and cut a batch of audio
     - median of 10 batches
   * - ``P-SEARCH``
     - Time a producer took to claim a free slot
     - median of 10 batches
   * - ``P-FLUSH``
     - Time a producer took to write a batch into its slot
     - median of 10 batches
   * - ``W-SPEED``
     - Segments the workers analyzed, times the segment length, over the mean time the
       workers have spent on the run, which starts for each once its model has loaded;
       then segments per second
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.WorkerStats.speed_xrt`)
     - last sample
   * - ``W-WAIT``
     - Time a worker waited for a filled slot
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.WorkerStats.wait_ms`)
     - median of 10 batches
   * - ``W-SEARCH``
     - Time a worker took to claim a filled slot
     - median of 10 batches
   * - ``W-JOB``
     - Time a worker took to read the indices of a batch from its slot
     - median of 10 batches
   * - ``W-COPY``
     - Time a worker took to copy a batch to the device
     - median of 10 batches
   * - ``W-INFER``
     - Time the model took for a batch
     - median of 10 batches
   * - ``W-ADD``
     - Time a worker took to turn the model's output into a result block and send it
       to the command's process
     - median of 10 batches
   * - ``BUSY``
     - Workers holding a batch at the moment of the sample, over ``-w``
       (:attr:`~birdnet.acoustic.inference.core.perf_tracker.WorkerStats.busy`)
     - median of 5 samples
   * - ``PROG``
     - Segments analyzed as a percentage of all segments of the run, 0.0 until the
       length of every input is known
       (:attr:`~birdnet.AcousticProgressStats.progress_pct`)
     - current
   * - ``ETA``
     - Estimated time left, from the speed so far, as ``H:MM:SS``; ``...`` while it is
       not known (:attr:`~birdnet.AcousticProgressStats.est_remaining_time_hhmmss`)
     - current
   * - ``Status``
     - ``True`` on the last line of the run, ``False`` before
       (:attr:`~birdnet.AcousticProgressStats.finished`)
     - current

``BUF`` and ``BUSY`` print the median as a decimal, such as ``2.0/2``. A median without
a sample prints as ``nan``. `Speeds`_ defines ``xRT``.

No line is printed before a worker has finished its first batch, so only the last line
of a run in which no worker finished a batch lacks the eight fields from ``W-SPEED`` to
``BUSY``. It holds :errmsg:`W: no batch analyzed` in their place, and the command then
ends with exit code 1 (`Errors after the options are read`_).

.. versionchanged:: next
   The text in place of the eight fields read ``W: loading model...``, although no model
   is loading then.

.. _cli-summary:

Summaries and clocks
--------------------

When the run ends, birdnet prints a summary of it, then the command prints the paths of
its two files. What birdnet prints depends on ``--show-stats``:

``progress``
   A block headed ``Summary``.

``benchmark``
   A block headed ``Benchmark summary``, with more lines and the paths of the files it
   wrote. Before the block, birdnet prints :errmsg:`Saving result using internal format
   (.npz)...`, :errmsg:`Saving result using CSV format (.csv)...` and
   :errmsg:`Preparing CSV export...`, and shows a progress bar for the CSV file on
   standard error. At the start of the run it prints :errmsg:`Writing logs to: …` with
   the path of the session log.

The command under `What a run does`_ printed this block, followed by the paths:

.. code-block:: text

   -------------------------------
   ------ Benchmark summary ------
   -------------------------------
   Start time: 12/04/2026 07:39 PM
   End time:   12/04/2026 07:39 PM
   Wall time:  0:00:05.933408
   Input: 2 file(s) (WAV)
     Total duration: 0:04:00
     Average duration: 0:02:00
     Minimum duration (single file): 0:02:00
     Maximum duration (single file): 0:02:00
   Producer(s): 1
   Buffer: 1.4/2 filled slots (mean)
   Busy workers: 0.7/1 (mean)
     Average wait time for next batch: 4.414 ms
   Memory usage:
     Program: 431.31 M (total max)
     Buffer: 0.73 M (shared memory)
     Result: 2.87 M (NumPy)
   Performance:
     40 x real-time (RTF: 0.02472253)
     13 segments/s (0:00:40.448927 audio/s)
   Worker performance:
     45 x real-time (RTF: 0.02209463)
     15 segments/s (0:00:45.259866 audio/s)

The lines of the two blocks:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 52 18

   * - Line
     - Value
     - Printed with
   * - ``Start time``, ``End time``
     - Local time at the start and the end of the session clock, to the minute
     - both
   * - ``Wall time``
     - The session clock, as ``H:MM:SS.ffffff``
     - both
   * - ``Input``
     - Number of inputs and their suffixes, then their total, average, shortest and
       longest duration
     - both
   * - ``Producer(s)``
     - ``-p``
     - ``benchmark``
   * - ``Buffer``
     - Slots that were not free, as a mean over the run, over the number of slots
     - ``benchmark``
   * - ``Busy workers``
     - Workers holding a batch, as a mean of all samples, over ``-w``; below it the
       mean time a worker waited for a filled slot
     - ``benchmark``
   * - ``Memory usage: Program``
     - The highest memory sample of the run, measured as for ``MEM``
     - ``benchmark``
   * - ``Memory usage: Buffer``
     - Size of the shared memory that holds the slots
     - both
   * - ``Memory usage: Result``
     - :attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` of the result
     - both
   * - ``Performance``
     - Speed on the session clock
     - both
   * - ``Worker performance``
     - Speed on the worker clock
     - ``benchmark``

.. _cli-speeds:

Speeds
^^^^^^

Every speed has the same parts, computed from the segments analyzed and the time on one
clock:

* ``xRT``: seconds of segments analyzed per second of the clock, with every segment
  counted at the full segment length of the model whatever ``-o`` and ``--speed`` are,
  so overlapping segments count more audio than the recording holds;
* ``RTF``: 1 divided by ``xRT``;
* segments per second;
* in birdnet's summaries also the seconds of segments per second, written as a
  duration, such as ``0:00:40.448927``.

.. _cli-clocks:

Clocks
^^^^^^

The figures of one run are measured on three clocks, which start at different moments:

Session clock
   From the moment ``predict`` sets up its session, before it starts any process, to
   the moment the last result of the run has been read. It includes starting the
   processes and loading the model in the workers. In a session of your own that runs
   more than once, the clock of each later run starts with that run. ``Wall time`` and
   ``Performance`` in birdnet's summaries use it.

Tracker clock
   From the moment the performance tracker, a process the session starts next to the
   workers, receives the signal that starts the run, to its last update. The session
   gives that signal without waiting for the workers to load their model, so the
   loading that is still going on then counts too. ``ETA`` and the speed and wall time
   in the command's two files use it.

Worker clock
   For each worker, from the start of the run, after its model has loaded, to its last
   batch; the speed divides by the mean over the workers. ``W-SPEED`` and
   ``Worker performance`` use it, so they leave out start-up and model loading.

.. _cli-files:

Files
-----

The command and birdnet write into this folder, and create it when it is missing:

.. code-block:: text

   <app data>/acoustic-benchmarks/lib-v<version>/predictions/

``<app data>`` is the folder ``BIRDNET_APP_DATA`` names, or the default of the platform
(:ref:`cache-location`); ``<version>`` is the version of the installed birdnet
distribution.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 66

   * - File
     - Written
   * - ``benchmark_stats.json``, ``benchmark_stats.txt``
     - By the command at the end of each run that succeeds, with either choice of
       ``--show-stats``. Each run replaces the files of the run before.
   * - ``runs.csv`` and a folder ``<time>-session-<tag>/``
     - By birdnet, with ``--show-stats benchmark``: the session log, the statistics and
       the result of the run (:ref:`pipeline-benchmark-folder`).

With ``--show-stats progress`` the session log is written to the temporary folder
instead (:ref:`pipeline-session-logs`).

.. _cli-benchmark-stats-json:

``benchmark_stats.json``
^^^^^^^^^^^^^^^^^^^^^^^^

The file holds one object with eight sections. The values of the ``processing`` section
come from the update that the last status line prints:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Value
   * - ``input.n_files``, ``input.file_formats``
     - Number of inputs; their suffixes in upper case, separated by a comma and a space
   * - ``input.total_duration``, ``average_duration``, ``min_duration``,
       ``max_duration``
     - Durations of the inputs as text, such as ``0:02:00``
   * - ``params.n_producers``, ``n_workers``, ``batch_size``, ``overlap_duration_s``,
       ``speed``, ``half_precision``, ``devices``, ``prefetch_ratio``, ``top_k``,
       ``confidence_threshold``
     - The options ``-p``, ``-w``, ``-s``, ``-o``, ``--speed``, ``--half-precision``,
       ``-d`` (always a list), ``--prefetch-ratio``, ``-k``, ``-c``
   * - ``params.apply_sigmoid``, ``sigmoid_sensitivity``
     - ``true`` and ``1.0``; ``false`` and ``null`` with ``--use-perch``
   * - ``params.custom_species``
     - Always ``null``
   * - ``hardware.host``, ``cpu``, ``cpu_physical_cores``, ``cpu_logical_cores``,
       ``ram_GiB``
     - :func:`platform.node`, :func:`platform.processor`, the core counts psutil
       reports (``-1`` when it reports none), total memory in GiB
   * - ``software.start_method``
     - The start method of the run's session, resolved as the session resolves it,
       before the run starts (:ref:`processes-start-method`)
   * - ``software.os``, ``python_version``, ``python_implementation``,
       ``package_version``, ``tf_available``, ``litert_available``
     - The system, Python, the version of the installed birdnet distribution, and
       whether TensorFlow and ``ai-edge-litert`` are installed
   * - ``model.path``, ``type``, ``version``, ``n_species``, ``sig_fmin``,
       ``sig_fmax``, ``sample_rate``, ``segment_size_s``, ``segment_size_samples``,
       ``is_custom``
     - The loaded model
   * - ``model.sigmoid_sensitivity``
     - Always ``1.0``, also with ``--use-perch``
   * - ``backend.type``, ``precision``, ``supports_encoding``, ``custom_kwargs``
     - The backend's name, such as ``onnx``, the precision, whether it computes
       embeddings, and its load options, such as ``{"inference_library": "tflite"}``
   * - ``processing.wall_time_s``, ``wall_time_hhmmss``
     - The tracker clock, in seconds and as text
   * - ``processing.speed_xrt``, ``speed_rtf``, ``speed_seg_per_s``
     - Speed of the run on the tracker clock
   * - ``processing.cpu_usage_max_pct``
     - The highest sample of the CPU usage of the whole system, in percent
   * - ``processing.memory_usage_max_MiB``
     - The highest memory sample of the run, measured as for ``MEM``
       (:attr:`~birdnet.AcousticProgressStats.memory_usage_max_MiB`)
   * - ``processing.processed_segments``, ``processed_batches``
     - Segments and batches the workers analyzed
   * - ``processing.buffer.n_slots``, ``median_filled_slots``, ``median_busy_slots``,
       ``median_preloaded_slots``, ``median_free_slots``
     - Slots in all; median numbers of slots that are not free, that a worker reads,
       that wait for a worker, and that are free
   * - ``processing.producer.*``
     - ``speed_xrt``, ``speed_rtf``, ``speed_seg_per_s`` and the medians
       ``median_wait_ms``, ``median_batch_ms``, ``median_search_ms``,
       ``median_flush_ms``: the ``P-`` fields
   * - ``processing.worker.*``
     - ``speed_xrt``, ``speed_rtf``, ``speed_seg_per_s`` and the medians
       ``median_wait_ms``, ``median_search_ms``, ``median_job_ms``,
       ``median_copy_ms``, ``median_inference_ms``, ``median_add_ms``,
       ``median_busy``: the ``W-`` fields and ``BUSY``
   * - ``output.memory_size_MiB``
     - :attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` of the result, the
       size of its arrays in memory
   * - ``output.n_unprocessable_inputs``
     - Number of inputs that could not be read
       (:attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`)

.. versionchanged:: next
   ``processing.memory_usage_max_MiB`` holds the highest sample, not the median of the
   last line, and ``software.start_method`` the method of the session, not the global
   method of the command's process. The ``output`` section is new.

.. _cli-benchmark-stats-txt:

``benchmark_stats.txt``
^^^^^^^^^^^^^^^^^^^^^^^

The file holds the command's own summary, which it writes but does not print. It is
headed ``Benchmark summary`` like the block birdnet prints with
``--show-stats benchmark``, but its figures differ:

* ``Wall time`` and ``Performance`` are on the tracker clock;
* ``Buffer``, ``Busy workers`` and the wait time below them are the medians of the last
  line, not means over the run;
* it has no start and end time, no size of the shared memory, and no seconds of audio
  per second.

``Program`` is the highest memory sample of the run, the same figure as ``Program`` in
birdnet's block, and ``Result`` is ``output.memory_size_MiB`` of
``benchmark_stats.json``. Every line, the last one included, ends with a line break.

.. versionchanged:: next
   ``Program`` holds the highest sample; it held the median of the last line, although
   the line says ``(total max)``. ``Worker performance:`` starts a line of its own, and
   the file ends with a line break.

.. _cli-run-statistics:

Run statistics in the benchmark folder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``--show-stats benchmark``, and with ``show_stats="benchmark"`` in your own code,
birdnet writes the statistics of each run to ``run-<n>/<h>-run-<n>-stats.json`` in the
session's benchmark folder (:ref:`pipeline-benchmark-folder`), as one object with these
keys in alphabetical order. Each row of the two ``runs.csv`` files holds the same keys
as columns:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 44 56

   * - Keys
     - Value
   * - ``time_begin``, ``time_end``
     - Start and end of the session clock in local time, such as
       ``12/04/2026 07:39 PM``
   * - ``time_iso``
     - Start of the session clock, such as ``2026-12-04T19:39:50``
   * - ``time_wall_time``
     - The session clock, as ``H:MM:SS.ffffff``
   * - ``time_rampup_first_line``
     - Time from the start of the calling process to the start of the session clock
   * - ``file_count``, ``file_formats``
     - Number of inputs; their suffixes in upper case, ``N/A`` for arrays
   * - ``file_duration_sum``, ``file_duration_average``, ``file_duration_minimum``,
       ``file_duration_maximum``
     - Durations of the inputs as text
   * - ``file_segments_total``, ``file_segments_maximum``
     - Segments of all inputs; segments of the longest input
   * - ``file_batches_processed``
     - Batches the workers analyzed
   * - ``model_type``, ``model_version``, ``model_backend``, ``model_precision``,
       ``model_is_custom``, ``model_path``, ``model_species``, ``model_sample_rate``,
       ``model_segment_duration_seconds``, ``model_sig_fmin``, ``model_sig_fmax``
     - The model; ``model_species`` is its number of classes
   * - ``model_emb_dim``
     - Size of an embedding; encoding runs only
   * - ``param_producers``, ``param_workers``, ``param_batch_size``,
       ``param_prefetch_ratio``, ``param_overlap_seconds``, ``param_bandpass_fmin``,
       ``param_bandpass_fmax``, ``param_half_precision``, ``param_top_k``,
       ``param_confidence_threshold_default``
     - The arguments of the run, after the session resolved its defaults
   * - ``param_devices``
     - The device, several separated by a comma and a space
   * - ``param_inference_library``
     - ``tflite`` or ``litert`` on the ``tf`` backend, ``N/A`` otherwise
   * - ``param_sigmoid_apply``, ``param_sigmoid_sensitivity``, ``param_softmax_apply``
     - Whether birdnet applies a sigmoid to the model's outputs, with which
       sensitivity (``null`` without one), and whether a softmax. ``false`` for a
       BirdNET 3.0 model at sensitivity 1.0, whose export applies the sigmoid itself
       (:ref:`scores-per-model`)
   * - ``param_confidence_threshold_custom``, ``param_custom_species``
     - Number of per-species thresholds and of species in the species list, ``0`` for
       none
   * - ``speed_total_xrt``, ``speed_total_rtf``, ``speed_total_seg_per_second``,
       ``speed_total_audio_per_second``
     - Speed on the session clock
   * - ``speed_worker_xrt``, ``speed_worker_rtf``,
       ``speed_worker_total_seg_per_second``, ``speed_worker_total_audio_per_second``
     - Speed on the worker clock
   * - ``speed_worker_xrt_max``
     - The highest ``W-SPEED`` sample of the run
   * - ``worker_busy_average``, ``worker_wait_time_average_milliseconds``
     - Means over the run of the busy workers and of the time a worker waited for a
       filled slot
   * - ``mem_memory_usage_maximum_MiB``, ``mem_memory_usage_average_MiB``
     - Highest and mean memory sample of the run, measured as for ``MEM``
   * - ``cpu_usage_maximum_pct``, ``cpu_usage_average_pct``
     - Highest and mean sample of the CPU usage of the whole system, in percent
   * - ``mem_shm_ringsize``
     - Number of slots
   * - ``mem_shm_slots_average_free``, ``mem_shm_slots_average_busy``,
       ``mem_shm_slots_average_buffered``, ``mem_shm_slots_average_filled``
     - Means over the run of the slots that are free, that a worker reads, that wait
       for a worker, and that are not free
   * - ``mem_shm_size_audio_samples_MiB``, ``mem_shm_size_batch_sizes_MiB``,
       ``mem_shm_size_file_indices_MiB``, ``mem_shm_size_flags_MiB``,
       ``mem_shm_size_segment_indices_MiB``, ``mem_shm_size_total_MiB``
     - Size of each shared-memory array of the slots, and their sum
   * - ``mem_result_total_memory_usage_MiB``
     - :attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` of the result
   * - ``hw_host``, ``hw_cpu``, ``hw_cpu_physical_cores``, ``hw_cpu_logical_cores``,
       ``hw_ram_GiB``
     - As ``hardware`` in ``benchmark_stats.json``
   * - ``sw_os``, ``sw_python_version``, ``sw_python_implementation``,
       ``sw_package_version``, ``sw_tf_available``, ``sw_litert_available``
     - As ``software`` in ``benchmark_stats.json``
   * - ``sw_start_method``
     - The start method the session used

An encoding run, which the command does not start, has ``model_emb_dim`` and lacks the
keys of the prediction options: ``param_top_k``, ``param_confidence_threshold_default``,
``param_confidence_threshold_custom``, ``param_custom_species``,
``param_sigmoid_apply``, ``param_sigmoid_sensitivity`` and ``param_softmax_apply``. A
value that cannot be computed is stored as the text ``<error: …>``.

.. _cli-environment:

Logging and environment
-----------------------

As it starts, before it reads its options, the command changes three things in its own
process:

* It sets ``TF_CPP_MIN_LOG_LEVEL`` to ``3``, replacing a value you set, so every
  process the analysis starts inherits it (:ref:`environment-set`).
* It configures the root logger with :func:`logging.basicConfig` at level ``WARNING``.
* It sets the level of the ``birdnet`` logger to ``DEBUG``, so the session log holds
  birdnet's debug records. They do not reach the console: the ``birdnet`` logger does
  not pass records on to the root logger (:ref:`logging-see-records`).

``BIRDNET_APP_DATA``, ``BIRDNET_OFFLINE``, ``BIRDNET_START_METHOD`` and
``BIRDNET_TF_VERBOSE`` act on the command as on any analysis
(:ref:`environment-birdnet`).
