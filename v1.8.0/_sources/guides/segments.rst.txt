Segments, overlap and speed
===========================

An acoustic model scores a recording one segment at a time, each a few seconds long.
Whatever the settings, the times in a result are seconds of the recording.

.. _segments-cut:

Check how a recording is cut
----------------------------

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

An overlap of 1.5 s and a speed of 0.5 both halve the hop (the seconds from one segment
start to the next), so the model scores twice as many segments
(:ref:`performance-work`). The defaults:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :parameters: segment_size_s, overlap_duration_s, speed, bandpass_fmin, bandpass_fmax

A producer process reads each segment, averages its channels to mono, stretches it by
``1 / speed``, resamples it to the model's sample rate, pads it with silence past the
end of the recording and applies the band-pass (:ref:`pipeline-stages`):

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: sample-rate, segment, segment-samples, fmin, fmax

.. _segments-length:

Choose the segment length
-------------------------

BirdNET 2.4 and Perch v2 score segments of a fixed length. BirdNET 3.0 takes other
lengths than 3 s as ``segment_size_s`` on the backends marked "any":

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

:meth:`~birdnet.AcousticModelV3_0.get_segment_size_s` returns the default; the result's
:attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s` records the length of
the run. Creating the session raises :exc:`ValueError` or :exc:`TypeError` for a length
that is not a positive, finite number, and for another length than 3 s where the table
says "3 s only", on some custom exports (:ref:`support-matrix-custom-limits`) and on
the Mac's GPU (:ref:`mac-gpu-requirements`). A length too short for the model fails
the run: 0.01 s on ``tf``, ``pt`` and ``onnx``, and on ``tf`` also 0.1 s and 0.2 s,
which crash the worker with exit code -11. ``onnx`` and ``pt`` analyze 0.1 s segments,
``tf`` 0.3 s or longer.

.. versionchanged:: 1.7.0
   0 or less raises :exc:`ValueError`, in place of an :exc:`AssertionError` without a
   message, and a value that is not a number a :exc:`TypeError` that names the
   parameter.

.. versionchanged:: 1.4.0
   A ``segment_size_s`` that is not a whole number of seconds runs, and the exports
   that take 3 s only refuse another length when the session is created.

.. _segments-overlap:

Overlap the segments
--------------------

``overlap_duration_s``, from 0 to less than the segment length, makes consecutive
segments share audio: they start ``(segment length - overlap_duration_s) × speed``
seconds of the recording apart.

.. versionchanged:: 1.7.0
   Where that step is no whole number of samples of a file, such as an overlap of
   1.5 s at 11,025 Hz, each segment starts at the sample nearest to its time. Before,
   the starts drifted from the times in the result, and the file could end with a
   segment too many or too few.

.. _segments-speed:

Slow down or speed up the recording
-----------------------------------

``speed``, from 0.01 to 100, changes the time scale of the recording before the model
receives it, for example to bring ultrasonic calls down into the model's range. Each
segment covers ``segment length × speed`` seconds of the recording, stretched to the
segment length: with ``speed=0.1``, a 3 s segment holds 0.3 s of the recording, and a
call at 30 kHz reaches the model at 3 kHz. The stretch comes before the resampling,
which removes everything above half the model's sample rate, so such calls are not
lost.

.. versionchanged:: 1.7.0
   A run no longer stops with a :exc:`ValueError` for some values of ``speed``
   (:issue:`192`). Where ``segment length × speed`` is no whole number of samples, its
   scores differ from those of 1.6.0 (:ref:`upgrading-1-7-0-speed`).

.. _segments-bandpass:

Filter frequencies
------------------

``bandpass_fmin`` and ``bandpass_fmax``, in Hz, set a fifth-order Butterworth filter
that keeps the frequencies between them. Both are Python ``int`` values in the model's
band-pass range (the table above), with ``bandpass_fmin`` below ``bandpass_fmax``;
another value raises :exc:`ValueError` or :exc:`TypeError` when the session is created.
At the defaults no filter runs.

The filter runs at the model's sample rate, after resampling: with a ``speed`` other
than 1, its frequencies are those the model receives, not those of the recording.

.. _segments-times:

Map segments to recording time
------------------------------

Segment ``j`` of an input starts at ``j * float(result.hop_duration_s)`` seconds of
the recording and ends ``segment length × speed`` seconds later, or at the end of the
input. Convert the hop with ``float()``: it can be a float16 scalar
(:ref:`result-formats-times`). An encoding result has one row per segment:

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

An input gives ``ceil(duration / float(hop_duration_s))`` segments, so a recording
shorter than one segment still gives a full one. The model scores the silence that pads
the last segments, and the result does not mark them; it only cuts their ``end_time``
to the duration of the input. :ref:`result-formats-times`
gives the dtypes and rounding of the times.
