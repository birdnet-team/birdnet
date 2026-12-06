Edge devices
============

A small Linux device such as a Raspberry Pi runs birdnet from the base install, without
TensorFlow: on LiteRT or ONNX Runtime, from the smaller model files.

.. _edge-install:

Install on the device
---------------------

Install birdnet without extras on a 64-bit system (:ref:`installation-install`). On
Python 3.14 add LiteRT with ``pip install ai-edge-litert``
(:ref:`installation-runtimes`), and where ``import birdnet`` fails with an
:exc:`OSError`, libsndfile (:ref:`installation-libsndfile`).

.. versionchanged:: 1.1.0
   TensorFlow is an extra, ``birdnet[tf]``; the base install brings ONNX Runtime and
   LiteRT instead.

.. _edge-models:

Pick a model file
-----------------

Without TensorFlow, these official models run on ``tf`` with ``library="litert"`` and
on ``onnx``; run the geo 3.0 model on ``onnx`` (:ref:`support-matrix-geo-3-0-tf`):

.. bn-support-matrix::
   :backend: tf, onnx
   :columns: model-type, version, backend, precisions, runtime, limits

.. versionchanged:: 1.5.1
   BirdNET 3.0 on the ``tf`` backend runs on LiteRT 2.2.0 and newer.

``precision`` picks the file. The smallest are BirdNET 2.4 ``int8`` on ``tf``, a zip of
:bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].dl_size | MB`, and BirdNET 3.0
``fp16``, :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp16"].dl_size | MB` on
``tf`` and :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].dl_size | MB`
on ``onnx``, plus a label file of
:bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | MB`
(:ref:`cache-inventory`).

**Thresholds belong to the file.** The scores of an ``fp16`` or ``int8`` file differ
from those of the ``fp32`` file, by up to 0.24 for BirdNET 2.4 ``int8``
(:ref:`known-limitations-numeric`). Choose thresholds with the file the device runs
(:ref:`scores-transfer`).

.. _edge-memory:

Keep memory low
---------------

Each worker holds its own runtime and model (:ref:`performance-session`), so:

* Start with ``n_workers=1`` and add a worker only while a measurement shows memory to
  spare (:ref:`performance-default-workers`). A LiteRT worker uses one core.
* Keep ``batch_size`` and ``n_producers`` at 1 (:ref:`performance-batch-size`).
* Keep the result small with short runs, a small ``top_k`` and
  ``half_precision=True`` (:ref:`performance-result`).
* Leave ``show_stats`` off, which starts one more process.

.. _edge-continuous:

Analyze audio as it is recorded
-------------------------------

Keep one session open and pass it each chunk of audio as it arrives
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

.. code-block:: text

   0 s: Poecile atricapillus_Black-capped Chickadee (0.90)
   9 s: Haemorhous mexicanus_House Finch (0.66)
   42 s: Junco hyemalis_Dark-eyed Junco (0.70)

* Chunks of whole segments, without overlap, give the same detections as one
  ``predict`` of the file (:ref:`audio-arrays-layout`).
* ``run_arrays`` blocks until its result is ready, so the recorder must buffer, and the
  analysis must be faster than real time on average.
* After a failed run, leave the ``with`` block and enter the session again
  (:ref:`sessions-recover`).

Where the recorder writes files, pass each batch of new files to ``run`` instead
(:ref:`per-file-results-limits`).

.. _edge-offline:

Work without a network
----------------------

Before the device goes offline, load every model, backend and precision it uses once,
on the device or on another machine with the same birdnet release
(:ref:`model-cache-fill`), and copy that cache to the device
(:ref:`model-cache-copy`). Set ``BIRDNET_OFFLINE=1`` where the device runs birdnet, so
that a missing file fails the load instead of starting a download
(:ref:`model-cache-offline`).

.. _edge-measure:

Measure on the device
---------------------

Run ``birdnet-benchmark`` on the device, over recordings like those it will analyze
(:ref:`benchmarking-run`):

.. code-block:: bash

   # BirdNET 2.4 in int8 on LiteRT, one worker
   birdnet-benchmark recordings --tf-library litert --precision int8 -w 1 \
     --show-stats progress
   # BirdNET 3.0 in fp16 on ONNX Runtime, one worker
   birdnet-benchmark recordings -m 3.0 -b onnx --precision fp16 -w 1 \
     --show-stats progress

``-w`` defaults to the physical cores, not to what the memory holds: raise it one
worker at a time, and watch ``MEM`` (:ref:`benchmarking-bottleneck`). Above
1 x real-time, the device keeps up (:ref:`benchmarking-summary`).
