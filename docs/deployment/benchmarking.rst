Benchmarking
============

``birdnet-benchmark`` runs one acoustic prediction over your recordings and shows, about
once a second, how fast the producers read the audio, how fast the workers run the
model and how much memory the run takes. This page shows how to run it or take the same
measurements from Python, how to read the output to find what limits a run, and how to
get numbers that can be compared. :doc:`The command reference </reference/cli>`
specifies every option, field and file of the command.

.. _benchmarking-run:

Run a benchmark
---------------

Every install of birdnet adds the command (:doc:`/get-started/installation`). Pass the
recordings to measure, as files or folders, then the options that choose the model.
Without those options the command runs BirdNET 2.4 on the ``tf`` backend with
TensorFlow Lite, which needs TensorFlow (``birdnet[tf]``), as Perch v2 does. On the
base install, choose a model and backend it runs, such as ``-m 3.0 -b onnx``;
:ref:`the installation page <installation-runtimes>` says which runtime installs where.

.. code-block:: bash

   # BirdNET 3.0 on ONNX Runtime
   birdnet-benchmark recordings -m 3.0 -b onnx
   # BirdNET 2.4 in int8 on LiteRT
   birdnet-benchmark recordings --tf-library litert --precision int8
   # BirdNET 2.4 on TensorFlow Lite, the defaults
   birdnet-benchmark recordings
   # Perch v2
   birdnet-benchmark recordings -b pb --use-perch

The command loads the model, downloading it on first use, and analyzes all inputs in
one call of ``predict``, which reads the files and folders as your code would
(:ref:`cli-run`). While the run goes on it prints a status line (`Find the
bottleneck`_), and at its end a summary (`Read the summary`_).

.. versionchanged:: 1.6.0
   ``--use-perch`` runs Perch v2, and ``-m 3.0`` takes the ``onnx`` and ``pt``
   backends.

Most options default to the values of ``predict``, and the command always passes
``-w`` and ``-s`` to it (:ref:`cli-predict-arguments`). These settings differ, so set
the first two to what your application uses:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 16 38 46

   * - Setting
     - ``birdnet-benchmark``
     - ``predict``
   * - Workers
     - ``-w``: the number of physical cores, or 4 when it cannot be read
     - ``n_workers=None``: one per entry of a device list, one on a Mac's GPU, otherwise
       as many as the memory holds, up to the physical cores
       (:ref:`performance-default-workers`)
   * - Batch size
     - ``-s``: 1
     - ``batch_size``: 1; for BirdNET 3.0 ``None``, which is 1, or
       :bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a
       Mac's GPU
   * - Statistics
     - always on: a performance tracker process samples the run
     - ``show_stats=None``: no tracker
   * - Log level
     - DEBUG: every producer and worker writes several records per batch to the
       session log
     - the level of the ``birdnet`` logger, INFO unless you change it

.. _benchmarking-errors:

When a command fails
^^^^^^^^^^^^^^^^^^^^

Try a new command on one short recording first. The parser refuses an unknown option
or a malformed value before anything loads, with exit code 2. An error after that ends
the command with a traceback and exit code 1. A combination the loader does not offer,
such as ``-m 2.4 -b onnx``, fails before any download, but what ``predict`` checks,
such as the inputs, the worker count and the device list, fails only after the model
has loaded, and on first use downloaded, for example with :errmsg:`Input path '…' was
not found.` A run in which no input could be read ends with exit code 1 too, with one
line instead of a traceback, and writes no statistics files. :ref:`The command
reference <cli-exit-codes>` lists the errors of each stage.

.. versionchanged:: next
   A run in which no input could be read ended with an :exc:`AssertionError` without a
   message.

.. _benchmarking-bottleneck:

Find the bottleneck
-------------------

The status line shows whether the producers, which read and cut the audio, or the
workers, which run the model, limit a run. The command prints it about once a second,
from the moment a worker has finished its first batch. A line from a run with
``-m 3.0 -b onnx -w 1`` on an Apple M1, broken here after some of its fields:

.. code-block:: text

   MEM: 323 M; BUF: 2.0/2;
   P-SPEED: 31 xRT [10 seg/s]; P-WAIT: 53.63 ms; P-BATCH: 4.71 ms;
   P-SEARCH: 0.02 ms; P-FLUSH: 0.13 ms;
   W-SPEED: 39 xRT [13 seg/s]; W-WAIT: 0.01 ms; W-SEARCH: 0.01 ms; W-JOB: 0.01 ms;
   W-COPY: 0.00 ms; W-INFER: 56.10 ms; W-ADD: 0.31 ms; BUSY: 1.0/1;
   PROG: 47.5 %; ETA: 0:00:03; Status: False

The ``P-`` fields describe the producers and the ``W-`` fields the workers. ``BUF``
counts the filled slots of the ring that carries batches from the producers to the
workers, out of all slots, ``BUSY`` the workers holding a batch, and ``MEM`` the memory
of your process and all its child processes, in MiB. :ref:`The command reference
<cli-status-line>` defines every field and the samples behind it.

Compare the two waits and the ring:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 40 26

   * - The line shows
     - What limits the run
     - What can help
   * - ``P-WAIT`` long, ``W-WAIT`` near 0, ``BUF`` at its total
     - the workers: every slot is filled, and the producers wait for one to come free.
       ``W-INFER`` is the time the model takes for a batch.
     - :ref:`performance-n-workers`, :ref:`performance-batch-size`
   * - ``W-WAIT`` long, ``P-WAIT`` near 0, ``BUF`` below its total
     - the producers: the workers wait for audio. ``P-BATCH`` is the time a producer
       takes to read and cut a batch.
     - :ref:`performance-producers`; with one input, or with files on a slow disk or
       network share, reading the files from a faster disk

The line above shows the first case: one worker needs 56 ms for a batch, which the
producer cuts in 5 ms, so the producer waits and the ring stays full. The other times
cover the steps around each batch, such as claiming a slot, copying the batch to the
device and turning the output into a result; in the CPU runs measured for this page
each stayed below 1 ms.

Read lines from the middle of a run. The first ones can come while other workers still
load the model, and the last one, which shows ``Status: True``, can repeat the line
before it or show the ring draining.

.. _benchmarking-summary:

Read the summary
----------------

What the run ends with depends on ``--show-stats``:

* ``benchmark``, the default: birdnet's benchmark summary, with the paths of the
  statistics, the session log and the result of the run, which birdnet writes to a
  folder of its own (:ref:`pipeline-benchmark-folder`);
* ``progress``: a shorter summary; birdnet writes no folder for the run.

Either way the command then writes its own summary to ``benchmark_stats.json`` and
``benchmark_stats.txt`` in a folder under birdnet's app data folder, replacing those of
the previous run (:ref:`cli-files`).

.. versionchanged:: next
   ``--show-stats`` takes ``progress`` or ``benchmark``. The choices ``no`` and
   ``minimal``, which failed once the model had loaded, are removed.

A summary gives each speed in ``x real-time`` (xRT), the seconds of audio analyzed per
second, in ``RTF``, its inverse, and in segments per second (:ref:`cli-speeds`). xRT
counts every segment at its full length, so an overlap or a ``speed`` below 1 raises it
above the seconds of recording analyzed per second
(:ref:`performance-work`); for that speed, divide the input's ``Total duration`` by the
``Wall time``.

``Performance`` divides by the wall time of the run. In birdnet's summary the first run
of a session is timed from entering the session, so the wall time of a ``predict``
call, and of the command, includes starting the processes and loading the model in
each worker; a later run of a session is timed from its own start.
``Worker performance`` divides by the mean time the workers spent in the run after
loading the model (:ref:`cli-clocks`).

A ``Worker performance`` far above ``Performance`` means that starting up takes a large
part of the run: measure with more audio, or in a session (`Benchmark from Python`_).
The results are written after the clock stops, so writing them does not count. The
command's own files use another clock, so their figures differ a little from birdnet's.

Of the memory lines, ``Program`` is the largest ``MEM`` sample of the run, in birdnet's
summary as in the command's ``benchmark_stats.txt``; ``Buffer`` is the shared memory of
the ring and ``Result`` the result's arrays in your process (:ref:`performance-result`).

.. versionchanged:: next
   ``Program`` in ``benchmark_stats.txt`` and ``memory_usage_max_MiB`` in
   ``benchmark_stats.json`` hold the largest sample; they held the median of the last
   five ``MEM`` samples.

.. _benchmarking-gpus:

Benchmark GPUs
--------------

Pass a GPU with ``-d``: :doc:`the GPU guide </deployment/gpus>` says which backends
run on a GPU and how to install their runtimes, and :ref:`the backends reference
<backends-device>` defines the device names. ``-d`` takes one value for all workers, or
one value for each worker:

* With one value, every worker runs on that device and loads its own copy of the model
  onto it. ``-w`` still defaults to the physical cores, so pass ``-w`` too: start with
  one worker per GPU, then change ``-w`` and ``-s`` one at a time.
* With several values, each worker gets one, in order, and their number must equal
  ``-w``.

With ``--use-perch`` the first value also chooses which build of Perch v2 is loaded, so
it must be ``CPU`` or ``GPU`` (:ref:`cli-run`). Put the inputs first: ``-d`` takes every
value up to the next option, a folder name included.

.. code-block:: bash

   # two GPUs, one worker on each
   birdnet-benchmark recordings -m 3.0 -b onnx -w 2 -d GPU:0 GPU:1 -s 16

On a Mac's GPU, ``predict`` starts one worker with batches of
:bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int`, while the
command passes its own defaults. Pass ``-w 1 -s 8`` to measure what ``predict`` runs
there (:ref:`mac-gpu-run`):

.. code-block:: bash

   birdnet-benchmark recordings -m 3.0 -b onnx -d GPU -w 1 -s 8

.. _benchmarking-python:

Benchmark from Python
---------------------

``show_stats="benchmark"`` makes every analysis method and session of an acoustic model
write the same kind of folder as the command: statistics, log and results, with a
folder for each run, in ``predictions/`` or, for embeddings, ``encoding/``
(:ref:`pipeline-benchmark-folder`). A session starts its workers once, so a second run
of the same inputs measures the analysis without the start:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     session = model.predict_session(n_workers=1, show_stats="benchmark")
     with session:
       # Run 1 also waits for the worker to start and load the model; run 2 does not.
       for _ in range(2):
         session.run("recordings")

On an Apple M1, with two recordings of 120 s, the two summaries printed:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Line of the summary
     - Run 1
     - Run 2
   * - ``Wall time``
     - 6.3 s
     - 5.6 s
   * - ``Performance``
     - 38 x real-time
     - 43 x real-time
   * - ``Worker performance``
     - 42 x real-time
     - 43 x real-time

In run 1 the overall speed stays below the worker's own; in run 2, which starts with
the worker ready, the two agree. To follow a run in your own code, a
``progress_callback`` receives the figures of the status line
(:ref:`api-progress-stage-stats`).

birdnet never deletes the benchmark folders, and each run saves its whole result there,
as ``.npz`` and, for predictions, ``.csv``. Delete them when you no longer need them
(:ref:`cache-clean-up`).

.. _benchmarking-compare:

Get numbers you can compare
---------------------------

Throughput depends on the processor, the runtime versions, the settings and the input,
so this documentation gives no reference numbers. To produce numbers that can be
compared:

* **Change one setting at a time** and keep the inputs. Their format decides what
  decoding costs the producers, and a recording at another sample rate than the
  model's is resampled.
* **Run one benchmark at a time on an otherwise idle machine.** The CPU usage in the
  statistics is that of the whole system, so another program's load shows there and
  cannot be told apart.
* **Decide whether the files come from the disk.** A second run over the same files
  reads them from the operating system's page cache, the first one possibly from the
  disk.
* **Leave the start out, or keep it in on purpose:** compare ``Performance`` with
  ``Performance`` and ``Worker performance`` with ``Worker performance``, and the
  command's figures with the command's.
* **Repeat, and alternate** the settings you compare (A, B, A, B) rather than running
  all of A first, so that a change of the machine's state during the session affects
  both.
* **Compare speeds across machines**, xRT or segments per second, rather than run
  times, and only at equal overlap, speed and segment length.
* **Use the same runtime versions** on both sides when you compare two birdnet
  releases: the runtime runs the model, so its release changes the speed as well.
* **Check that every input was read.** A recording birdnet cannot read counts in the
  summaries' file count, with a duration of 0 s, and neither summary names it.
  ``output.n_unprocessable_inputs`` in the command's ``benchmark_stats.json`` counts
  such inputs, and from Python a result lists them in
  :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`.

Publish a number only with:

* the hardware: processor model, cores, memory, GPU;
* the operating system and the versions of Python, birdnet and the runtime;
* the model, backend, precision and library;
* the producers, workers, batch size and devices;
* the inputs and the command.

The statistics files record most of these, but not the runtime versions, the model of
the processor or the GPU, the names of the inputs or the command: their ``cpu`` and
``hw_cpu`` fields hold what :func:`platform.processor` returns, ``arm`` on an Apple M1.
Their birdnet version comes from the installed distribution, which for an editable
install is the version it was installed with. This script prints the versions:

.. code-block:: python

   import platform
   from importlib import metadata

   print("Python", platform.python_version(), "on", platform.platform())
   runtimes = ("onnxruntime", "onnxruntime-gpu", "ai-edge-litert", "tensorflow", "torch")
   for name in ("birdnet", *runtimes):
     try:
       print(name, metadata.version(name))
     except metadata.PackageNotFoundError:
       print(name, "not installed")
