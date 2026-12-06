Audio in memory
===============

:meth:`~birdnet.AcousticModelV3_0.predict_arrays`,
:meth:`~birdnet.AcousticModelV3_0.encode_arrays` and a session's ``run_arrays`` analyze
audio that your program holds as NumPy arrays. They take the settings of ``predict``
and ``encode``, except ``on_file_complete``. Pass a recording on disk as its path
instead (:doc:`/guides/analyze-recordings`): a producer reads a file one segment at a
time, but receives an array whole.

.. _audio-arrays-pass:

Pass arrays
-----------

Each input is a ``(samples, sample_rate)`` tuple. Pass one, or a list of them:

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

.. code-block:: text

   [0 1] [60. 60.]
       input  start_time                                 species_name  confidence
   0       0         0.0  Poecile atricapillus_Black-capped Chickadee    0.888569
   1       0         0.0             Haemorhous mexicanus_House Finch    0.423118
   53      1         0.0               Junco hyemalis_Dark-eyed Junco    0.819193
   54      1         0.0                 Cyanocitta cristata_Blue Jay    0.812360

The ``confidence`` column holds the model's scores (:ref:`scores-per-model`).

* **A tuple is always one input.** Put several in a list, not in a tuple.
* **The samples come first.** ``scipy.io.wavfile.read`` returns
  ``(sample_rate, samples)``: swap the two.
* **The sample rate is a Python** ``int`` **in Hz.** Pass ``int(sample_rate)`` for a
  NumPy integer. birdnet resamples to the model's sample rate (:ref:`segments-cut`).

An input that breaks these rules raises :exc:`ValueError` before anything is analyzed.
For a stream, keep a session open and pass each chunk to ``run_arrays``
(:ref:`edge-continuous`).

.. _audio-arrays-layout:

Lay out the samples
-------------------

The first axis is time. birdnet takes ``(n_samples,)`` for one channel and
``(n_samples, n_channels)`` for two or more, which it averages to mono. Another shape
fails the whole run with :exc:`RuntimeError` (:ref:`errors-failed-run`): for
``(n_samples, 1)``, pass ``samples[:, 0]``.

.. warning::

   An array with the channels first, ``(n_channels, n_samples)``, passes every check
   and is analyzed as ``n_channels`` samples of ``n_samples`` channels each, without an
   error (:ref:`known limitation <known-limitations-channels-first>`). Transpose it
   with ``.T``. ``soundfile.read`` and ``scipy.io.wavfile.read`` put time first; check
   the layout that any other library returns.

.. _audio-arrays-dtype:

Scale the samples
-----------------

* **Floats** are not scaled: pass audio from -1 to 1, as ``soundfile.read`` returns
  it.
* **Signed integers** are divided by the largest magnitude of their type, 32,768 for
  ``int16``.
* **Unsigned integers** are divided the same way but not centered: ``uint8`` samples,
  which ``scipy.io.wavfile.read`` returns for 8-bit WAV files, become values from 0 to
  1. Center them yourself: ``(samples.astype(np.float32) - 128) / 128``.

.. _audio-arrays-channels:

Analyze each channel
--------------------

birdnet averages the channels of a recording, file or array. To analyze each channel on
its own, pass each column as an array of its own:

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

.. _audio-arrays-results:

Read the result
---------------

The result has the members and exports of a file result
(:ref:`api-results-classes`), except
:meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files`. It differs in
three points:

* :attr:`~birdnet.AcousticPredictionResultBase.inputs` and the ``input`` column hold the
  indices 0, 1, … in the order you gave the arrays.
* Times start at 0 for each array, as for the second chunk of the first example: add
  the start of each chunk yourself.
* ``run_arrays`` does not check the session's ``max_n_files``, so pass it at most that
  many arrays (:ref:`sessions-max-n-files`).
