Segments, overlap and speed
===========================

An acoustic model scores a recording one segment at a time, each a few seconds long.
This page shows how birdnet cuts a recording into segments, how ``segment_size_s``,
``overlap_duration_s``, ``speed`` and the band-pass change what the model receives, and
how the times in a result map back to the recording.

.. _segments-cut:

Check how a recording is cut
----------------------------

This script analyzes :repo-raw:`the example recording <example/soundscape.wav>`, 120 s
long, with three settings. For each it prints the hop (the seconds from one segment
start to the next) and the number of segments:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     for settings in ({}, {"overlap_duration_s": 1.5}, {"speed": 0.5}):
       result = model.predict("soundscape.wav", **settings)
       print(settings, result.hop_duration_s, result.max_n_segments)

.. code-block:: text

   {} 3.0 40
   {'overlap_duration_s': 1.5} 1.5 80
   {'speed': 0.5} 1.5 80

An overlap of 1.5 s and a speed of 0.5 both halve the hop of the 3 s segments, so the
model scores twice as many segments (:ref:`performance-work`). The defaults of the
settings this page covers:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :parameters: segment_size_s, overlap_duration_s, speed, bandpass_fmin, bandpass_fmax

A producer process reads each input from front to back and prepares one segment at a
time (:ref:`pipeline-stages`):

1. It reads ``segment length × speed`` seconds of the recording, one hop after the
   previous start, and averages the channels to mono.
2. It stretches or compresses them by the factor ``1 / speed``, unless ``speed`` is 1.
3. It resamples them to the model's sample rate, unless the recording has that rate.
4. It pads a segment that reaches past the end of the recording with silence.
5. It applies the band-pass filter, if one is set.

The sample rate, the segment length (on BirdNET 3.0 the default of ``segment_size_s``)
and the band-pass range of each model:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: sample-rate, segment, segment-samples, fmin, fmax

**Resampling.** Steps 2 and 3 use the Fourier method of ``scipy.signal.resample``,
segment by segment. Resampling to a lower rate removes everything above half the
model's sample rate.

.. _segments-length:

Choose the segment length
-------------------------

BirdNET 2.4 and Perch v2 score segments of a fixed length. BirdNET 3.0 takes
``segment_size_s`` in its six analysis methods, and the backends marked "any" take
lengths other than 3 s:

.. bn-support-matrix::
   :model-type: acoustic
   :version: 3.0
   :columns: backend, segment

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav", segment_size_s=5.0)
     print(model.get_segment_size_s(), result.segment_duration_s, result.max_n_segments)

.. code-block:: text

   3.0 5.0 24

:meth:`~birdnet.AcousticModelV3_0.get_segment_size_s` returns the default, whatever
length a run uses. The result's
:attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s` records the length of
the run, and its times are computed from it.

* The model receives ``round(segment_size_s × 32000)`` samples per segment: 2.01 s is
  64,320 samples.
* ``segment_size_s`` must be a positive, finite number, or creating the session raises
  :exc:`TypeError` (:errmsg:`segment_size_s must be a number`) or :exc:`ValueError`
  (:errmsg:`segment_size_s must be a positive, finite number`).

  .. versionchanged:: next
     0 or less raises :exc:`ValueError`, in place of an :exc:`AssertionError` without a
     message, and a value that is not a number a :exc:`TypeError` that names the
     parameter.

* Some exports take 3 s only: the ``pb`` export, some custom exports
  (:ref:`support-matrix-custom-limits`) and the ``onnx`` export on a Mac's GPU
  (:ref:`Mac GPU <mac-gpu-requirements>`). Another length raises :exc:`ValueError`
  when the session is created: on a Mac's GPU with a message of its own, otherwise with
  :errmsg:`segment_size_s=… is not supported by the '…' backend of this model: its
  export takes a fixed input of … samples (… s).`
* Two cases pass these checks and fail the run instead: a length too short for the
  model, which fails in the worker (:ref:`lengths that failed
  <known-limitations-short-segments>`), and another length on a custom TFLite file with
  a fixed input, loaded with ``check_validity=False`` and an explicit version, which
  skips the inspection.

.. versionchanged:: 1.4.0
   A ``segment_size_s`` that is not a whole number of seconds runs, and the exports
   that take 3 s only refuse another length when the session is created.

.. _segments-overlap:

Overlap the segments
--------------------

``overlap_duration_s`` makes consecutive segments share audio. It counts seconds of the
segment, before ``speed`` applies: at least 0 and less than the segment length.

* Consecutive segments start ``(segment length - overlap_duration_s) × speed`` seconds
  of the recording apart, and share ``overlap_duration_s × speed`` seconds of it.
* The model scores about ``segment length / (segment length - overlap_duration_s)``
  times as many segments, and the inference and the result grow with them.
* A value out of range raises :exc:`ValueError` when the session is created, with
  :errmsg:`overlap duration must be in [0, …)`, and one that is not a number
  :exc:`TypeError`.

.. _segments-speed:

Slow down or speed up the recording
-----------------------------------

``speed`` changes the time scale of the recording before the model receives it, for
example to bring ultrasonic calls down into the range of frequencies the model takes.
It is a number from 0.01 to 100.

* Each segment covers ``segment length × speed`` seconds of the recording, stretched or
  compressed to the segment length. Below 1 the audio plays slower and lower by that
  factor, above 1 faster and higher. With ``speed=0.1``, a 3 s segment holds 0.3 s of
  the recording, and a call at 30 kHz reaches the model at 3 kHz.
* The stretch comes before the resampling, so frequencies above half the model's sample
  rate reach the model when ``speed`` brings them below it.
* Times in the result stay in seconds of the recording.
* A value out of range raises :exc:`ValueError` when the session is created
  (:errmsg:`speed must be in the range [0.01, 100.0]`), and one that is not a number
  :exc:`TypeError`.

.. versionchanged:: next
   A run no longer stops with
   :extmsg:`ValueError: zip() argument 2 is longer than argument 1` for some values of
   ``speed``, ``speed=1/7`` at 48 kHz among them (:issue:`192`). Where
   ``segment length × speed`` is no whole number of samples, its scores differ from
   those of 1.6.0 (:ref:`upgrading-next-speed`).

.. _segments-bandpass:

Filter frequencies
------------------

``bandpass_fmin`` and ``bandpass_fmax``, in Hz, set a fifth-order Butterworth filter
that keeps the frequencies between them.

* Both are Python ``int`` values in the model's band-pass range (the last two rows of
  the model table in `Check how a recording is cut`_), with ``bandpass_fmin`` below
  ``bandpass_fmax``. When both equal that range, as the defaults do, no filter runs.
  To check a value before a session is created, compare it with
  :meth:`~birdnet.AcousticModelV3_0.get_sig_fmin` and
  :meth:`~birdnet.AcousticModelV3_0.get_sig_fmax` of the model's class.
* Raising ``bandpass_fmin`` alone gives a high-pass filter, lowering ``bandpass_fmax``
  alone a low-pass filter, and changing both a band-pass filter.
* The filter runs on each segment on its own, after resampling and padding, at the
  model's sample rate. With a ``speed`` other than 1, its frequencies are those the
  model receives, not those of the recording.
* A frequency out of range, or a ``bandpass_fmin`` that is not below
  ``bandpass_fmax``, raises :exc:`ValueError` when the session is created, with
  :errmsg:`bandpass frequencies must be in the range […, …] and fmin < fmax`. A
  ``float`` or a NumPy integer raises :exc:`TypeError`, with
  :errmsg:`bandpass frequencies must be integers`.

A result does not record the band-pass of its run
(:ref:`result-formats-not-recorded`): keep it with the result.

.. _segments-times:

Map segments to recording time
------------------------------

Times in a result are seconds of the recording, from its start. Segment ``j`` of an
input starts at ``j * float(result.hop_duration_s)`` and ends
``segment length × speed`` seconds later, or at the end of the input if that comes
first. Convert the hop with ``float()``: it can be a float16 scalar, and with NumPy 2
its product with a Python ``int`` stays float16 (:ref:`known limitation
<known-limitations-hop-float16>`).

This script cuts the first 10 s of the example recording into 3 s segments with 1 s of
overlap and prints the start and end of each. It encodes rather than predicts, because
an encoding result has one row per segment:

.. code-block:: python

   import soundfile as sf

   import birdnet

   if __name__ == "__main__":
     audio, sample_rate = sf.read("soundscape.wav", dtype="float32")
     first_10_s = audio[: 10 * sample_rate]
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.encode_arrays([(first_10_s, sample_rate)], overlap_duration_s=1.0)
     for row in result.to_structured_array():
       print(row["start_time"], row["end_time"])

.. code-block:: text

   0.0 3.0
   2.0 5.0
   4.0 7.0
   6.0 9.0
   8.0 10.0

The hop is 2 s, so the 10 s give five segments. The last holds the last 2 s of the
recording and 1 s of silence, and its ``end_time`` is cut to the 10 s of the input. In
general:

* An input gives ``ceil(duration / float(hop_duration_s))`` segments, and one without
  audio frames gives none.
* A segment that reaches past the end of its input (the last one, and with an overlap
  the last few) is padded with silence to the full length, and its ``end_time`` is cut
  to the duration of the input. A recording shorter than one segment therefore still
  gives at least one full segment.
* The model scores the padded audio, and the result does not mark these segments.

The times are float32 values, and the CSV export rounds every time to 0.01 s.
:ref:`The result formats reference <result-formats-times>` gives the dtypes and when
each applies.
