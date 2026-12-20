Analyze recordings
==================

Pass a recording, a folder or a list of them to
:meth:`~birdnet.AcousticModelV3_0.predict` of an acoustic model. ``encode`` and a
session's ``run`` take their inputs by the same rules; audio in memory goes to
:doc:`/guides/audio-arrays`.

.. code-block:: python

   from pathlib import Path

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(["recordings", "soundscape.wav"])
     for path, seconds in zip(result.inputs, result.input_durations):
       print(Path(path).name, seconds)
     result.to_csv("results/detections.csv")

.. code-block:: text

   site-a.wav 120.0
   site-b.wav 120.0
   soundscape.wav 120.0

``predict`` starts processes, so the calls are under the main guard
(:ref:`processes-main-guard`).

.. _analyze-recordings-inputs:
.. _analyze-recordings-formats:

Pass files and folders
----------------------

The first argument takes a ``str`` or :class:`pathlib.Path` that names a file or a
folder, or any iterable of them. A folder is searched with all its subfolders for files
with these suffixes, in any case:

.. bn-audio-formats::

.. versionchanged:: 1.7.0
   ``.aif`` is read, like ``.aiff``.

* Files with another suffix in a folder are skipped. A file you name with another
  suffix, a path that does not exist or a folder without audio raises
  :exc:`ValueError` before any process starts.
* Hidden files count, such as the ``._`` files macOS leaves beside recordings on some
  drives; one that holds no audio ends up unprocessable.
* A file may have any number of channels and any sample rate. birdnet averages the
  channels to one and resamples to the model's sample rate (:ref:`segments-cut`). To
  analyze each channel on its own, pass it as an array (:ref:`audio-arrays-channels`).

.. _analyze-recordings-order:

Match results to your files
---------------------------

The result does not keep the order of your arguments. It lists each path once, made
absolute and sorted as :class:`pathlib.Path` objects, in ``inputs``, and every array
and export row follows that order (:ref:`result-formats-rows`). Look your files up by
their absolute path:

.. code-block:: python

   from pathlib import Path

   import birdnet

   if __name__ == "__main__":
     files = ["recordings/site-b.wav", "recordings/site-a.wav"]
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(files)
     row_of = {path: i for i, path in enumerate(result.inputs)}
     for name in files:
       i = row_of[str(Path(name).absolute())]
       detections = int((~result.species_masked[i]).sum())
       print(name, "is row", i, "with", detections, "detections")

.. code-block:: text

   recordings/site-b.wav is row 1 with 86 detections
   recordings/site-a.wav is row 0 with 86 detections

.. _analyze-recordings-unreadable:

Handle short, empty and unreadable files
----------------------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - File
     - What happens
   * - Shorter than one segment
     - Padded with silence to a full segment.
   * - No audio frames
     - No detections, a duration of 0.0. It is not unprocessable.
   * - A header that cannot be read: a file that is not audio, an empty file, a
       ``.raw`` file
     - Skipped, with a warning in the session log. Its duration is 0.0, and
       :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs` lists it
       (:ref:`results-unreadable`).
   * - A WAV file that ends before its header says
     - Analyzed up to where it ends.
   * - An MP3 with less audio than its length says: one without a Xing header, whose
       tags count as audio, or a copy that was cut short
     - Analyzed up to where its audio ends, and ``input_durations`` holds the length
       that was decoded. The session log names the file when it has fewer segments
       than its length gives.
   * - A readable header, but audio that cannot be decoded
     - The whole run fails with a :exc:`RuntimeError` that does not name the file
       (:ref:`errors-unreadable-files`). :ref:`large-datasets-unreadable` shows how to
       find it.

.. versionchanged:: 1.8.0
   An MP3 with less audio than its length says is analyzed up to where its audio
   ends. Before, a segment past that end failed the whole run with
   :extmsg:`ValueError: invalid number of data points (0) specified`, the segment
   across the end was stretched to the length the file gave, and
   ``input_durations`` held that length.

.. _analyze-recordings-long:

Analyze long recordings
-----------------------

A recording of any length works with the defaults: a producer reads each file a
segment at a time, so it does not have to fit into memory. What grows is the result,
whose rows are all as long as the longest input of the run, so analyze very long
recordings in a run of their own (:ref:`performance-result`).

.. versionchanged:: 1.3.1
   Each file is read once. A producer used to reopen it for every segment, so reading
   an MP3 file slowed down with the square of its length.

.. versionchanged:: 1.8.0
   An MP3 is decoded in one go from its first segment to its last. Before, the
   decoder started anew at every segment, and in a file with a low bitrate, such as
   32 kbit/s at 44.1 kHz or 16 kbit/s at 16 kHz, the 17 to 290 ms after each start
   held wrong audio.

Leave ``max_audio_duration_min`` at ``None``: a number saves almost no memory, and an
input with more segments than it allows fails the run.

.. _analyze-recordings-session:

Run many analyses
-----------------

Each ``predict`` call starts its processes and loads the model again. For many
analyses, such as one per folder or one per request, open a
:meth:`~birdnet.AcousticModelV3_0.predict_session` and call its
:meth:`~birdnet.AcousticPredictionSession.run`: the processes and the loaded models stay
(:doc:`/apps/sessions`). ``run`` takes at most ``max_n_files`` files per call, 65,536 by
default (:ref:`sessions-max-n-files`).

:doc:`/guides/large-datasets` shows how to analyze thousands of files, keep each
finished file's result and resume after a failure, and :doc:`/deployment/performance`
how many workers to start.
