Edge devices
============

A small Linux device such as a Raspberry Pi runs birdnet from the base install, without
TensorFlow: the models run on LiteRT or ONNX Runtime, from the smaller files where a
model offers them. This page covers the install, the model file, memory, analyzing
audio as it is recorded, offline use and measuring on the device.

.. _edge-install:

Install on the device
---------------------

Install birdnet without extras (:ref:`installation-install`). On Linux the base install
brings two runtimes that need no TensorFlow: ONNX Runtime, and LiteRT up to Python
3.13. On Python 3.14 add LiteRT with ``pip install ai-edge-litert``; on 3.15 neither
installs (:ref:`installation-runtimes`). :ref:`The check script of the installation
page <installation-check>` shows which runtimes are present.

.. versionchanged:: 1.1.0
   TensorFlow is an extra, ``birdnet[tf]``; the base install brings ONNX Runtime and
   LiteRT instead.

birdnet's test suite runs on 64-bit ARM Linux (aarch64, Ubuntu 24.04), not on a
Raspberry Pi itself. A 32-bit system is not tested, and where ONNX Runtime and LiteRT
have no wheel for it, pip cannot install this release (:ref:`installation-platforms`).
This command prints ``True`` for a 64-bit Python:

.. code-block:: bash

   python3 -c "import sys; print(sys.maxsize > 2**32)"

If ``import birdnet`` fails with an :exc:`OSError` from soundfile, install libsndfile
with the system's package manager (:ref:`installation-libsndfile`).

.. _edge-models:

Pick a model file
-----------------

LiteRT and ONNX Runtime run the official models on two backends, ``tf`` with
``library="litert"`` and ``onnx``:

.. bn-support-matrix::
   :backend: tf, onnx
   :columns: model-type, version, backend, precisions, runtime, limits

The exception is the 3.0 version of the geo model, which predicts the species expected
at a location and week: on ``tf`` it needs TensorFlow 2.18 or 2.19, not LiteRT, so run
it on ``onnx`` (:ref:`support-matrix-geo-3-0-tf`).

.. versionchanged:: 1.5.1
   BirdNET 3.0 on the ``tf`` backend runs on LiteRT 2.2.0 and newer.

``precision`` picks the file. The smallest files of the acoustic models:

.. list-table::
   :header-rows: 1

   * - File
     - Download
     - On disk
   * - BirdNET 2.4, ``tf``, ``int8``
     - zip of :bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].dl_size | MB`
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].file_size | MB`
   * - BirdNET 2.4, ``tf``, ``fp16``
     - zip of :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp16"].dl_size | MB`
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp16"].file_size | MB`
   * - BirdNET 3.0, ``tf``, ``fp16``
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp16"].dl_size | MB`
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp16"].file_size | MB`
   * - BirdNET 3.0, ``onnx``, ``fp16``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].dl_size | MB`
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].file_size | MB`

BirdNET 3.0 also downloads a label file of
:bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | MB`, which all its
backends share (:ref:`cache-inventory`). On ``tf``, BirdNET 2.4 ``int8`` and BirdNET
3.0 ``fp16`` run without XNNPACK, which keeps an extra copy of the weights in each
worker (:ref:`performance-backends`).

**Thresholds belong to the file.** The scores of an ``fp16`` or ``int8`` file differ
from those of the ``fp32`` file, in one run on an Apple M1 by up to 0.24 for BirdNET
2.4 ``int8`` on LiteRT (:ref:`known-limitations-numeric`). The accuracy of these files
was not measured for this documentation. Choose thresholds with the file the device
runs (:ref:`scores-transfer`).

.. _edge-memory:

Keep memory low
---------------

Each worker is a process with its own runtime and copy of the model. The result grows
in your own process, where a geo model also runs (:ref:`performance-session`,
:ref:`processes-your-process`). On a small device:

* **Set** ``n_workers`` **yourself.** The default fits the available memory, but its
  estimate was not measured for ``fp16`` and ``int8`` files and plans with their
  smaller size on disk (:ref:`performance-default-workers`). Start with one worker, and
  add one only while a measurement shows memory to spare (`Measure on the device`_).
* **Count the cores.** A LiteRT worker runs the model on one thread, so every further
  core takes another worker with another copy of the model. An ONNX Runtime worker on
  the CPU uses its share of the physical cores, all of them when it runs alone
  (:ref:`backends-threads`).
* **Keep** ``batch_size`` **and** ``n_producers`` **at 1,** what their defaults give on
  the CPU. The ``tf`` backend runs a batch one segment at a time, while every segment
  of a batch adds memory to each worker and ring slot (:ref:`performance-batch-size`),
  and each producer is a process (:ref:`performance-producers`).
* **Keep the result small** with short runs, a small ``top_k`` and
  ``half_precision=True`` (:ref:`performance-result`).
* **Leave** ``show_stats`` **off.** ``"progress"`` and ``"benchmark"`` start one more
  process, the performance tracker.

.. _edge-continuous:

Analyze audio as it is recorded
-------------------------------

Keep one session open and pass it each chunk of audio as it arrives: its workers start
and load the model once, and each ``run_arrays`` call returns the result of one chunk
(:ref:`sessions-runs`). Here the example recording stands in for the recorder:

.. code-block:: python

   import logging

   import soundfile

   import birdnet


   def recorder(chunk_s):
     # Stands in for a recorder: yields the next chunk and its sample rate.
     sample_rate = soundfile.info("soundscape.wav").samplerate
     blocks = soundfile.blocks(
       "soundscape.wav", blocksize=int(chunk_s * sample_rate), dtype="float32"
     )
     for chunk in blocks:
       yield chunk, sample_rate


   if __name__ == "__main__":
     # Keep the session log from growing by a line per run.
     birdnet.get_package_logger().setLevel(logging.WARNING)
     model = birdnet.load("acoustic", "2.4", "tf", precision="int8", library="litert")
     # Three whole segments per chunk, so no segment is padded with silence.
     chunk_s = 3 * model.get_segment_size_s()

     offset_s = 0.0
     session = model.predict_session(
       n_workers=1, top_k=1, default_confidence_threshold=0.5
     )
     with session:
       for chunk, sample_rate in recorder(chunk_s):
         result = session.run_arrays((chunk, sample_rate))
         for row in result.to_structured_array():
           start_s = offset_s + row["start_time"]
           print(f"{start_s:.0f} s: {row['species_name']} ({row['confidence']:.2f})")
         offset_s += len(chunk) / sample_rate

The first lines give each detection's start, label and score (the ``confidence``
field):

.. code-block:: text

   0 s: Poecile atricapillus_Black-capped Chickadee (0.90)
   9 s: Haemorhous mexicanus_House Finch (0.66)
   42 s: Junco hyemalis_Dark-eyed Junco (0.70)

What the loop relies on:

* **Times per chunk.** The times of each result start at 0 for its chunk, so the loop
  adds the chunk's offset.
* **Chunks of whole segments.** A chunk that ends inside a segment gets that segment
  padded with silence. birdnet cuts and resamples each segment on its own, so chunks of
  whole segments, with no overlap and the default speed, give the segments of the whole
  recording: in this run, the same detections and scores as one ``predict`` of the
  file.
* **The array layout.** The first axis is time, the sample rate a Python ``int``
  (:ref:`audio-arrays-layout`).
* **Keeping up.** ``run_arrays`` blocks until its result is ready, so the recorder must
  buffer what arrives meanwhile, and the analysis must be faster than real time on
  average (`Measure on the device`_).
* **A failed run.** After a run that fails with a :exc:`RuntimeError`, leave the
  ``with`` block and enter the session again before the next run
  (:ref:`sessions-recover`).
* **The log level.** At the default level, each run adds at least one line to the
  session's log file in the temporary folder, which birdnet does not delete, so the
  script raises the level to ``WARNING`` (:ref:`logging-level`,
  :ref:`pipeline-session-logs`).

Where the recorder writes files instead, pass each batch of new files to ``run``. A
session with ``on_file_complete`` set hands you each file's result as soon as that file
is done; it takes files only (:ref:`per-file-results-limits`).

.. _edge-offline:

Work without a network
----------------------

Fill the model cache before the device goes where it may have no network:

1. Load every model, backend and precision the device uses once, on the device while it
   is online, or on another machine with the same birdnet release
   (:ref:`model-cache-fill`). Without TensorFlow, ``library="litert"`` fills the
   ``tf`` files.
2. Copy a cache filled elsewhere to the device, keeping the modification times
   (:ref:`model-cache-copy`).
3. Set ``BIRDNET_OFFLINE=1`` where the device runs birdnet, so that a missing file
   fails the load at once instead of starting a download (:ref:`model-cache-offline`).

.. _edge-measure:

Measure on the device
---------------------

Run ``birdnet-benchmark`` on the device itself, over recordings like those it will
analyze (:ref:`benchmarking-run`):

.. code-block:: bash

   # BirdNET 2.4 in int8 on LiteRT, one worker
   birdnet-benchmark recordings --tf-library litert --precision int8 -w 1 \
     --show-stats progress
   # BirdNET 3.0 in fp16 on ONNX Runtime, one worker
   birdnet-benchmark recordings -m 3.0 -b onnx --precision fp16 -w 1 \
     --show-stats progress

* ``-w`` defaults to the number of physical cores, not to what the memory holds: pass
  it, and raise it one worker at a time.
* ``MEM`` in the status line is the memory of the command and all its processes, in
  MiB (:ref:`benchmarking-bottleneck`); ``Program`` in ``benchmark_stats.txt`` is the
  largest sample of the run (:ref:`cli-benchmark-stats-txt`).
* Above 1 x real-time, the run analyzes audio faster than it plays
  (:ref:`benchmarking-summary`).
* ``--show-stats progress`` keeps fewer files: the default, ``benchmark``, also keeps a
  folder with the log and the result of every run (:ref:`cli-files`). birdnet deletes
  none of these logs and folders.
