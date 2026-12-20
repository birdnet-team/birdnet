Benchmarking
============

``birdnet-benchmark`` runs one acoustic prediction over your recordings and shows,
about once a second, how fast the producers read the audio, how fast the workers run
the model and how much memory the run takes. :doc:`The command reference
</reference/cli>` specifies every option, field and file.

.. _benchmarking-run:

Run a benchmark
---------------

Pass the recordings, then the options that choose the model:

.. code-block:: bash

   # BirdNET 3.0 on ONNX Runtime
   birdnet-benchmark recordings -m 3.0 -b onnx
   # BirdNET 2.4 in int8 on LiteRT
   birdnet-benchmark recordings --tf-library litert --precision int8
   # BirdNET 2.4 on TensorFlow Lite, the defaults
   birdnet-benchmark recordings
   # Perch v2
   birdnet-benchmark recordings -b pb --use-perch

The defaults and Perch v2 need TensorFlow (``birdnet[tf]``). The command analyzes all
inputs in one call of ``predict`` (:ref:`cli-run`).

.. versionchanged:: 1.6.0
   ``--use-perch`` runs Perch v2, and ``-m 3.0`` takes the ``onnx`` and ``pt``
   backends.

Set ``-w`` and ``-s`` to what your application uses (:ref:`cli-predict-arguments`):
``-w`` defaults to the physical cores, while ``predict`` fits its workers into the
memory (:ref:`performance-default-workers`). Try a new command on one short recording
first, since what ``predict`` checks fails only after the model has loaded. A run in
which no input could be read ends with exit code 1 (:ref:`cli-exit-codes`).

.. versionchanged:: 1.7.0
   A run in which no input could be read ended with an :exc:`AssertionError` without a
   message.

.. _benchmarking-bottleneck:

Find the bottleneck
-------------------

Once a worker has finished its first batch, the command prints a status line about
once a second, here broken into lines:

.. code-block:: text

   MEM: 323 M; BUF: 2.0/2;
   P-SPEED: 31 xRT [10 seg/s]; P-WAIT: 53.63 ms; P-BATCH: 4.71 ms;
   P-SEARCH: 0.02 ms; P-FLUSH: 0.13 ms;
   W-SPEED: 39 xRT [13 seg/s]; W-WAIT: 0.01 ms; W-SEARCH: 0.01 ms; W-JOB: 0.01 ms;
   W-COPY: 0.00 ms; W-INFER: 56.10 ms; W-ADD: 0.31 ms; BUSY: 1.0/1;
   PROG: 47.5 %; ETA: 0:00:03; Status: False

``P-`` fields describe the producers, ``W-`` fields the workers, ``BUF`` the filled
ring slots out of all, and ``MEM`` the memory of all processes of the run, in MiB
(:ref:`cli-status-line`). Compare the two waits, in lines from the middle of a run:

* ``P-WAIT`` long, ``W-WAIT`` near 0, ``BUF`` full, as above: the workers limit the
  run, and ``W-INFER`` is the model's time per batch. Add workers or raise the batch
  size (:ref:`performance-n-workers`, :ref:`performance-batch-size`).
* ``W-WAIT`` long, ``P-WAIT`` near 0: the producers limit it, and ``P-BATCH`` is their
  time to read and cut a batch. Add producers, or read the files from a faster disk
  (:ref:`performance-producers`).

.. _benchmarking-summary:

Read the summary
----------------

With ``--show-stats benchmark``, the default, birdnet writes a folder with the
statistics, the session log and the result (:ref:`pipeline-benchmark-folder`);
``progress`` prints a shorter summary and writes none. The command then replaces its
own ``benchmark_stats.json`` and ``benchmark_stats.txt`` (:ref:`cli-files`).

.. versionchanged:: 1.7.0
   ``--show-stats`` takes ``progress`` or ``benchmark``. The choices ``no`` and
   ``minimal``, which failed once the model had loaded, are removed.

``x real-time`` (xRT), the seconds of audio analyzed per second (:ref:`cli-speeds`),
counts every segment at its full length, so an overlap or a ``speed`` below 1 raises it
(:ref:`performance-work`); for the speed over the recording, divide the input's
``Total duration`` by the ``Wall time``.

``Performance`` divides by the wall time, which for ``predict`` and the command includes
starting the processes and loading the model, ``Worker performance`` by the workers'
time after loading (:ref:`cli-clocks`). Where the first is far below the second, measure with more audio
or in a session (`Benchmark from Python`_). ``Program`` is the largest ``MEM`` sample,
``Buffer`` the ring and ``Result`` the result's arrays (:ref:`performance-result`).

.. versionchanged:: 1.7.0
   ``Program`` in ``benchmark_stats.txt`` and ``memory_usage_max_MiB`` in
   ``benchmark_stats.json`` hold the largest sample; they held the median of the last
   five ``MEM`` samples.

.. _benchmarking-gpus:

Benchmark GPUs
--------------

Pass a GPU with ``-d`` (:ref:`backends-device`), one value for all workers or one per
worker, and pass ``-w`` too: start with one worker per GPU, then change ``-w`` and
``-s`` one at a time. Put the inputs first, since ``-d`` takes every value up to the
next option. With ``--use-perch``, the first value must be ``CPU`` or ``GPU``.

.. code-block:: bash

   # two GPUs, one worker on each
   birdnet-benchmark recordings -m 3.0 -b onnx -w 2 -d GPU:0 GPU:1 -s 16

On a Mac's GPU, ``-w 1 -s 8`` measures what ``predict`` runs (:ref:`mac-gpu-run`):

.. code-block:: bash

   birdnet-benchmark recordings -m 3.0 -b onnx -d GPU -w 1 -s 8

.. _benchmarking-python:

Benchmark from Python
---------------------

``show_stats="benchmark"`` makes an analysis method or session write the same folder
as the command (:ref:`pipeline-benchmark-folder`). A session starts its workers once,
so a second run measures the analysis without the start:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     session = model.predict_session(n_workers=1, show_stats="benchmark")
     with session:
       # Run 1 also waits for the worker to start and load the model; run 2 does not.
       for _ in range(2):
         session.run("recordings")

In run 2, ``Performance`` and ``Worker performance`` agree. A ``progress_callback``
receives the figures of the status line (:ref:`api-progress-stage-stats`). birdnet
never deletes the benchmark folders, which hold the whole result of each run
(:ref:`cache-clean-up`).

.. _benchmarking-compare:

Get numbers you can compare
---------------------------

To compare runs:

* Change one setting at a time, keep the inputs, and alternate the settings you
  compare (A, B, A, B).
* Run one benchmark at a time on an otherwise idle machine.
* Decide whether the files come from the disk or, in a second run, from the page
  cache.
* Compare like with like: ``Performance``, ``Worker performance``, or the command's
  own figures.
* Across machines, compare speeds rather than run times, at equal overlap, speed and
  segment length, and with the same runtime versions.
* Check that every input was read: an unreadable recording counts with 0 s.
  ``output.n_unprocessable_inputs`` in ``benchmark_stats.json`` counts them.

Publish a number with the hardware, the operating system, the versions of Python,
birdnet and the runtime, the model settings, the workers, batch size and devices, the
inputs and the command; the statistics files miss the runtime versions, the processor
model, the GPU, the inputs and the command.
