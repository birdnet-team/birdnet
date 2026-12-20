birdnet-benchmark
=================

``birdnet-benchmark`` runs one acoustic prediction over audio files and folders and
reports its speed and memory use. Every install of birdnet adds it;
:doc:`/deployment/benchmarking` shows how to measure with it.

.. _cli-run:

What a run does
---------------

.. code-block:: bash

   birdnet-benchmark recordings/ -m 3.0 -b onnx -w 1

The command loads an official BirdNET model with :func:`~birdnet.load`, or Perch v2
with :func:`~birdnet.load_perch_v2`, downloading it if it is not cached, and calls its
``predict`` once on all inputs (`Arguments passed to predict`_). It runs no custom
classifier and computes no embeddings. An option error ends it before anything loads;
``predict`` checks the inputs and the values only after the model has loaded.

.. _cli-options:

Usage and options
-----------------

A note after a help text gives the limit that ``predict`` checks once the model has
loaded.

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
      At most the largest batch size of the backend
      (:ref:`support-matrix-official-limits`).

   -d --devices : @after
      Each value must contain ``CPU`` or ``GPU`` (:ref:`backends-device`). ``-d`` takes
      every value up to the next option, so write the inputs before it.

   -o --overlap : @after
      From 0 up to, not including, the segment length of the model.

   -c --confidence : @after
      Any number (:ref:`scores-thresholds`).

   --speed : @after
      From 0.01 to 100 (:ref:`segments-speed`).

   --show-stats : @after
      .. versionchanged:: 1.7.0
         The choices ``no`` and ``minimal`` are removed: with either, the run failed
         once the model had loaded.

   --use-perch : @after
      .. versionchanged:: 1.6.0
         The command runs the model; it loaded Perch v2 and exited before.

.. _cli-predict-arguments:

Arguments passed to predict
^^^^^^^^^^^^^^^^^^^^^^^^^^^

To reproduce a run in your own code, pass these arguments to ``predict``, such as
:meth:`~birdnet.AcousticModelV3_0.predict`:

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

The other arguments keep the defaults of ``predict``, so a 3.0 model analyzes segments
of 3 s. Neither the worker count fitted to the memory
(:ref:`performance-default-workers`) nor the defaults on a Mac's GPU
(:ref:`mac-gpu-run`) apply.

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
     - The run finished and both statistics files were written, or ``-h`` printed the
       help.
   * - ``2``
     - The parser refused an option or a value: the usage and a line
       ``birdnet-benchmark: error: …`` go to standard error before anything loads.
   * - ``1``
     - Any other error, with a Python traceback on standard error, or a run in which
       no worker finished a batch (`Errors after the options are read`_).

.. _cli-option-errors:

Option errors
^^^^^^^^^^^^^

The parser names the option before the message, as in ``argument -w/--workers:``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 45 55

   * - Message
     - Value
   * - :errmsg:`Value needs to be greater than zero!`
     - ``0`` in ``-p``, ``-w``, ``-k`` or ``-s``; a ``--speed`` of 0 or less, or
       ``nan``
   * - :errmsg:`Value needs to be an integer!`
     - anything but digits, a sign included, in ``-p``, ``-w``, ``-k``, ``-s`` or
       ``--prefetch-ratio``
   * - :errmsg:`Value needs to be a decimal number!`
     - a value of ``-o``, ``-c`` or ``--speed`` that is not a number
   * - :errmsg:`Value must not be empty or whitespace!`
     - an empty ``-d`` value, or one of whitespace only

.. _cli-run-errors:

Errors after the options are read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 44 34

   * - When
     - Cause
     - Exception
   * - Before the model loads
     - ``--use-perch`` with a backend other than ``pb`` or a precision other than
       ``fp32``
     - :exc:`ValueError`
   * - While the model loads
     - a combination :func:`~birdnet.load` does not accept, a missing runtime, a
       failed or refused download
     - those of :doc:`/reference/api/loading`
   * - When ``predict`` starts
     - a missing input or suffix birdnet does not read, no audio file, a value outside
       the limits in `Usage and options`_, a device list whose length differs from
       ``-w``, a device other than ``CPU`` on ``tf``
     - :exc:`ValueError` (:doc:`/help/troubleshooting`)
   * - During the run
     - a process of the analysis failed or died
     - :exc:`RuntimeError` naming the session log (:ref:`errors-failed-run`)

A run in which no worker finished a batch, such as one without readable audio, ends
without a traceback, after birdnet's summary, with :errmsg:`birdnet-benchmark: no
segment was analyzed, most likely because no input could be read as audio, so no
benchmark statistics were written.` The files of the run before stay in place.

.. versionchanged:: 1.7.0
   Such a run ended with an :exc:`AssertionError` without a message.

.. _cli-status-line:

Status line
-----------

The command prints one line per progress update to standard output, split here:

.. code-block:: text

   MEM: 424 M; BUF: 2.0/2;
   P-SPEED: 42 xRT [14 seg/s]; P-WAIT: 54.77 ms; P-BATCH: 4.77 ms;
   P-SEARCH: 0.02 ms; P-FLUSH: 0.17 ms;
   W-SPEED: 45 xRT [15 seg/s]; W-WAIT: 0.01 ms; W-SEARCH: 0.01 ms; W-JOB: 0.01 ms;
   W-COPY: 0.00 ms; W-INFER: 62.28 ms; W-ADD: 0.35 ms; BUSY: 1.0/1;
   PROG: 100.0 %; ETA: 0:00:00; Status: True

Lines start after the first batch a worker finishes and come about once a second; the
last has ``Status: True``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 86

   * - Field
     - Value
   * - ``MEM``
     - Memory of the command's process and all processes it started, in MiB: the
       unique set size where the system allows it, else the resident set size, without
       saying which
   * - ``BUF``
     - Slots that are not free, over all slots, ``-w × (1 + --prefetch-ratio)``
   * - ``P-SPEED``
     - Segments the producers delivered, times the segment length, over the mean time
       from the start of the run to each producer's latest batch; segments per second
   * - ``P-WAIT``, ``P-BATCH``, ``P-SEARCH``, ``P-FLUSH``
     - Time a producer waited for a free slot, read and cut a batch, claimed a slot,
       wrote the batch into it
   * - ``W-SPEED``
     - As ``P-SPEED`` for the workers, over the mean time since each loaded its model
   * - ``W-WAIT``, ``W-SEARCH``, ``W-JOB``, ``W-COPY``, ``W-INFER``, ``W-ADD``
     - Time a worker waited for a filled slot, claimed it, read the batch's indices,
       copied the batch to the device, ran the model, turned the output into a result
       block and sent it on
   * - ``BUSY``
     - Workers holding a batch, over ``-w``
   * - ``PROG``, ``ETA``
     - Segments analyzed, in percent of all (0.0 until the length of every input is
       known); time left as ``H:MM:SS``, ``...`` while unknown

``MEM``, ``BUF`` and ``BUSY`` are medians of the last 5 samples, taken about once a
second, the ``P-`` and ``W-`` times medians of the last 10 batches, the speeds the last
sample; ``nan`` without a sample. The values come from
:class:`~birdnet.AcousticProgressStats`.

When no worker finished a batch, the last line holds :errmsg:`W: no batch analyzed` in
place of the fields from ``W-SPEED`` to ``BUSY``, and the command ends with exit code 1.

.. versionchanged:: 1.7.0
   The text in place of the eight fields read ``W: loading model...``, although no model
   is loading then.

.. _cli-summary:

Summaries and clocks
--------------------

At the end, birdnet prints a block headed ``Summary`` with ``--show-stats progress``,
or ``Benchmark summary`` with more lines and the paths of its files with ``benchmark``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 52 18

   * - Line
     - Value
     - Printed with
   * - ``Start time``, ``End time``, ``Wall time``
     - The session clock, in local time to the minute, and its duration
     - both
   * - ``Input``
     - Number of inputs, their suffixes and durations
     - both
   * - ``Producer(s)``, ``Buffer``, ``Busy workers``
     - ``-p``; means over the run of what ``BUF``, ``BUSY`` and ``W-WAIT`` show
     - ``benchmark``
   * - ``Memory usage: Program``
     - The highest ``MEM`` sample of the run
     - ``benchmark``
   * - ``Memory usage: Buffer``, ``Result``
     - Size of the shared memory of the slots;
       :attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` of the result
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

``xRT``
   Seconds of segments analyzed per second of the clock. Every segment counts at the
   full segment length of the model, whatever ``-o`` and ``--speed`` are, so
   overlapping segments count more audio than the recording holds.

``RTF``
   1 divided by ``xRT``.

``segments/s``, ``audio/s``
   Segments, and in birdnet's summaries seconds of segments, per second of the clock.

.. _cli-clocks:

Clocks
^^^^^^

Session clock
   From the setup of the session, before any process starts, to the reading of the last
   result, so it includes loading the model. In a session of your own, each run starts
   its own clock. Used by ``Wall time`` and ``Performance``.

Tracker clock
   From the signal that starts the run, which does not wait for the workers to load
   their model, to the last update of the performance tracker. Used by ``ETA`` and the
   speed and wall time of the command's two files.

Worker clock
   For each worker, from the start of the run after its model has loaded to its last
   batch, averaged over the workers. Used by ``W-SPEED`` and ``Worker performance``.

.. _cli-files:

Files
-----

The command and birdnet write into this folder:

.. code-block:: text

   <app data>/acoustic-benchmarks/lib-v<version>/predictions/

``<app data>`` is the app data folder (:ref:`cache-location`), ``<version>`` the
version of the installed birdnet distribution.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 66

   * - File
     - Written
   * - ``benchmark_stats.json``, ``benchmark_stats.txt``
     - By the command after each run that succeeds, replacing those of the run before.
   * - ``runs.csv`` and a folder ``<time>-session-<tag>/``
     - By birdnet, with ``--show-stats benchmark``: the session log, the statistics and
       the result of the run (:ref:`pipeline-benchmark-folder`).

With ``--show-stats progress`` the session log goes to the temporary folder instead
(:ref:`pipeline-session-logs`).

.. _cli-benchmark-stats-json:

``benchmark_stats.json``
^^^^^^^^^^^^^^^^^^^^^^^^

One object with eight sections; ``processing`` holds the values of the last status line.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Section
     - Keys
   * - ``input``
     - Number of inputs, their suffixes in upper case, their durations as text
   * - ``params``
     - The options, ``devices`` always as a list; ``apply_sigmoid`` and
       ``sigmoid_sensitivity`` as passed to ``predict``; ``custom_species`` always
       ``null``
   * - ``hardware``
     - :func:`platform.node`, :func:`platform.processor`, the core counts of psutil
       (``-1`` for none), total memory in GiB
   * - ``software``
     - The system, Python, the installed birdnet version, whether TensorFlow and
       ``ai-edge-litert`` are installed, and ``start_method``, the start method of the
       run's session (:ref:`processes-start-method`)
   * - ``model``
     - The loaded model; ``sigmoid_sensitivity`` is always ``1.0``
   * - ``backend``
     - Name, precision, whether it computes embeddings, and ``custom_kwargs``, its load
       options, such as ``{"inference_library": "tflite"}``
   * - ``processing``
     - Wall time and speed on the tracker clock, the highest samples of the system's
       CPU usage and of ``MEM``, segments and batches analyzed, and the medians of the
       status line in ``buffer``, ``producer`` and ``worker``
   * - ``output``
     - ``memory_size_MiB`` of the result, and ``n_unprocessable_inputs``

.. versionchanged:: 1.7.0
   ``processing.memory_usage_max_MiB`` holds the highest sample, not the median of the
   last line, and ``software.start_method`` the method of the session, not the global
   method of the command's process. The ``output`` section is new.

.. _cli-benchmark-stats-txt:

``benchmark_stats.txt``
^^^^^^^^^^^^^^^^^^^^^^^

The command's own summary, which it does not print. It is headed ``Benchmark summary``
like birdnet's block, but ``Wall time`` and ``Performance`` are on the tracker clock,
``Buffer``, ``Busy workers`` and the wait time are medians of the last line, and it has
no start and end time, no size of the shared memory and no audio per second.

.. versionchanged:: 1.7.0
   ``Program`` holds the highest sample; it held the median of the last line, although
   the line says ``(total max)``. ``Worker performance:`` starts a line of its own, and
   the file ends with a line break.

.. _cli-run-statistics:

Run statistics in the benchmark folder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``--show-stats benchmark``, or ``show_stats="benchmark"`` in your own code,
birdnet writes the statistics of each run to ``run-<n>/<h>-run-<n>-stats.json`` in the
session's benchmark folder (:ref:`pipeline-benchmark-folder`). The rows of the two
``runs.csv`` files hold the same keys:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 36 64

   * - Keys
     - Value
   * - ``time_*``
     - The session clock: start, end and duration; ``time_rampup_first_line`` is the
       time from the start of the calling process to the start of the clock
   * - ``file_*``
     - Number of inputs, their suffixes (``N/A`` for arrays) and durations, segments of
       all inputs and of the longest, batches analyzed
   * - ``model_*``
     - The model; ``model_species`` is its number of classes, ``model_emb_dim`` the
       size of an embedding in an encoding run
   * - ``param_*``
     - The arguments after the session resolved its defaults;
       ``param_inference_library`` is ``N/A`` off the ``tf`` backend,
       ``param_confidence_threshold_custom`` and ``param_custom_species`` are counts
   * - ``param_sigmoid_apply``, ``param_sigmoid_sensitivity``, ``param_softmax_apply``
     - Whether birdnet applies a sigmoid, its sensitivity (``null`` without), and
       whether a softmax. ``false`` for a BirdNET 3.0 model at sensitivity 1.0, whose
       export applies the sigmoid itself (:ref:`scores-per-model`)
   * - ``speed_total_*``, ``speed_worker_*``
     - Speed on the session clock and on the worker clock; ``speed_worker_xrt_max`` is
       the highest ``W-SPEED`` sample
   * - ``worker_*``, ``mem_memory_usage_*``, ``cpu_usage_*``
     - Means over the run of ``BUSY`` and of the time a worker waited; highest and mean
       samples of ``MEM`` and of the system's CPU usage
   * - ``mem_shm_*``
     - Number of slots, mean numbers of free, busy, buffered and filled slots, and the
       size of each shared-memory array
   * - ``mem_result_total_memory_usage_MiB``
     - ``memory_size_MiB`` of the result
   * - ``hw_*``, ``sw_*``
     - As ``hardware`` and ``software`` in ``benchmark_stats.json``

An encoding run lacks the keys of the prediction options. A value that cannot be
computed is stored as the text ``<error: …>``.

.. _cli-environment:

Logging and environment
-----------------------

Before it reads its options, the command sets ``TF_CPP_MIN_LOG_LEVEL`` to ``3``,
replacing your value, so every process of the analysis inherits it
(:ref:`environment-set`). It configures the root logger at ``WARNING`` and the
``birdnet`` logger at ``DEBUG``, so the session log holds birdnet's debug records,
which do not reach the console (:ref:`logging-see-records`).

birdnet's own environment variables act on the command as on any analysis
(:ref:`environment-birdnet`).
