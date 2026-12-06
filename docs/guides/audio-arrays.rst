Audio in memory
===============

:meth:`~birdnet.AcousticModelV3_0.predict_arrays`,
:meth:`~birdnet.AcousticModelV3_0.encode_arrays` and a session's ``run_arrays`` analyze
audio that your program holds as NumPy arrays, from a recorder, a stream, a user
interface or another library. They take the settings of ``predict`` and ``encode``,
except ``on_file_complete``. This page shows the layout birdnet reads: an array in
another layout can pass every check and still be analyzed as the wrong audio.

.. _audio-arrays-pass:

Pass arrays
-----------

Each input is a tuple of the samples and their sample rate. Pass one tuple, or a list of
them:

.. code-block:: python

   import soundfile as sf

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     audio, sample_rate = sf.read("soundscape.wav")
     # Two chunks, such as a recorder delivers them: one tuple each, in a list.
     half = len(audio) // 2
     chunks = [(audio[:half], sample_rate), (audio[half:], sample_rate)]
     result = model.predict_arrays(chunks)
     print(result.inputs, result.input_durations)
     columns = ["input", "start_time", "species_name", "confidence"]
     print(result.to_dataframe().groupby("input").head(2)[columns])

It prints the inputs, their lengths in seconds and the first two detections of each:

.. code-block:: text

   [0 1] [60. 60.]
       input  start_time                                 species_name  confidence
   0       0         0.0  Poecile atricapillus_Black-capped Chickadee    0.888569
   1       0         0.0             Haemorhous mexicanus_House Finch    0.423118
   53      1         0.0               Junco hyemalis_Dark-eyed Junco    0.819193
   54      1         0.0                 Cyanocitta cristata_Blue Jay    0.812360

The ``confidence`` column holds the model's scores (:ref:`scores-per-model`). Each input
follows three rules:

* **A tuple is always one input.** Put several in a list or another iterable, not in a
  tuple. A tuple of tuples raises :exc:`ValueError`, such as :errmsg:`First element of
  input audio tuple must be a numpy ndarray, got ….`, and an array without its sample
  rate raises :errmsg:`Unsupported input type: …`.
* **The samples come first.** ``soundfile.read`` returns ``(samples, sample_rate)`` in
  this order, ``scipy.io.wavfile.read`` returns ``(sample_rate, samples)``: swap the
  two.
* **The sample rate is a Python integer, in Hz.** A NumPy integer such as
  ``numpy.int64`` raises :errmsg:`Second element of input audio tuple must be an integer
  sample rate, got ….`: pass ``int(sample_rate)``. Any rate above 0 passes the check,
  and birdnet resamples each segment to the model's sample rate
  (:ref:`segments-cut`).

These checks run before anything is analyzed, and a session stays usable after them
(:ref:`errors-phases`). For a stream, keep a session open and pass each chunk to
``run_arrays``: :ref:`Edge devices <edge-continuous>` shows the loop, and
:doc:`/apps/sessions` the rules of a session.

.. _audio-arrays-layout:

Lay out the samples
-------------------

birdnet reads the first axis of an array as time and accepts two shapes:

* ``(n_samples,)``: one channel;
* ``(n_samples, n_channels)`` with two or more channels, which are averaged to mono.

A producer process checks the shape only when it reads the array, so another shape
fails the whole run with :exc:`RuntimeError` (:ref:`errors-failed-run`), and the array
is not skipped as an unreadable file is:

* ``(n_samples, 1)`` fails with :errmsg:`2-D audio data must have more than one
  channel, got ….` Pass ``samples[:, 0]`` instead.
* Three or more dimensions fail with :errmsg:`Audio data must be 1-D or 2-D, got …
  dimensions.`

An array of length 0 raises nothing and gives no rows.

.. warning::

   An array with the channels first, ``(n_channels, n_samples)``, passes every check
   and is analyzed as ``n_channels`` samples of ``n_samples`` channels each, without an
   error (:ref:`known limitation <known-limitations-channels-first>`). Transpose it
   with ``.T``. ``soundfile.read`` and ``scipy.io.wavfile.read`` put time first; check
   the layout that any other library returns.

This script passes the example recording as two identical channels, first with the
channels first, then transposed:

.. code-block:: python

   import numpy as np
   import soundfile as sf

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     mono, sample_rate = sf.read("soundscape.wav")
     stereo = np.stack([mono, mono])  # channels first: shape (2, n_samples)
     with model.predict_session() as session:
       for audio in (stereo, stereo.T):
         result = session.run_arrays((audio, sample_rate))
         print(audio.shape, result.input_durations, len(result.to_structured_array()))

.. code-block:: text

   (2, 5760000) [4.166e-05] 1
   (5760000, 2) [120.] 86

With the channels first, the recording of 120 s became an input of two samples, which
gave one detection in this run. Transposed, it gave 86, as many as the file.

.. _audio-arrays-dtype:

Scale the samples
-----------------

A producer converts every array to ``float32``. How depends on its dtype:

* **Floats** are cast without scaling or clipping. Pass audio from -1 to 1, as
  ``soundfile.read`` returns it by default.
* **Signed integers** are divided by the largest magnitude of their type, 32,768 for
  ``int16``, into the range from -1 to 1.
* **Unsigned integers** are divided the same way, by 255 for ``uint8``, but not
  centered: ``uint8`` samples, which ``scipy.io.wavfile.read`` returns for 8-bit WAV
  files, become values from 0 to 1. Center them yourself:
  ``(samples.astype(np.float32) - 128) / 128``.

Any other dtype raises :exc:`ValueError` with :errmsg:`Audio array must have an integer
or floating-point dtype, got ….`

.. _audio-arrays-channels:

Analyze each channel
--------------------

birdnet averages the channels of a recording, file or array, and has no option that
picks one. To analyze each channel on its own, pass each column as an array of its own:

.. code-block:: python

   import soundfile as sf

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # always_2d: shape (n_samples, n_channels), also for a mono file.
     audio, sample_rate = sf.read("soundscape.wav", always_2d=True)
     channels = [(audio[:, i], sample_rate) for i in range(audio.shape[1])]
     result = model.predict_arrays(channels)
     detections = result.to_dataframe()
     for i in range(result.n_inputs):
       print(f"channel {i}:", (detections["input"] == i).sum(), "detections")

Input ``i`` of the result is channel ``i``, and one call analyzes them all.

.. _audio-arrays-results:

Read the result
---------------

``predict_arrays`` and ``run_arrays`` of a prediction session return an
:class:`~birdnet.AcousticDataPredictionResult`; ``encode_arrays`` and ``run_arrays`` of
an encoding session return an :class:`~birdnet.AcousticDataEncodingResult`. They have
the members and exports of the file results, except
:meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files`, which only a file
prediction result has (:ref:`api-results-classes`). Array input differs from file input
in four points:

* **Indices instead of paths.** :attr:`~birdnet.AcousticPredictionResultBase.inputs`
  holds 0, 1, … in the order you gave the arrays, and the ``input`` column of every
  export holds the index (:ref:`result-formats-structured-array`).
* **Times start at 0 for each array.** The second chunk of the first example begins at
  60 s of the recording, but its rows at 0.0. Add the start of each chunk yourself.
* **No per-file callback.** ``run_arrays`` of a session created with
  ``on_file_complete`` raises :exc:`RuntimeError` with :errmsg:`on_file_complete is
  only supported for file inputs (run), not run_arrays.`
* **No check of the file limit.** ``run_arrays`` does not check the session's
  ``max_n_files``, so pass it at most that many arrays (:ref:`sessions-max-n-files`).

.. _audio-arrays-files:

Pass recordings on disk as files
--------------------------------

Pass a recording that is on disk to ``predict`` or ``encode`` as its path
(:ref:`analyze-recordings-inputs`). An array travels whole and pickled through a queue
to the producer that reads it, which holds all of it while it cuts the segments
(:ref:`pipeline-stages`); a file travels as its path, and the producer reads it one
segment at a time. Reading the file yourself only adds copies: in this run, the example
recording gave the same 86 rows with equal scores as a file and as the array that
``soundfile.read`` returned.
