Analyze recordings
==================

Pass a recording, a folder or a list of them to
:meth:`~birdnet.AcousticModelV3_0.predict` of an acoustic model. This page says which
files birdnet reads, in which order the result lists them, and what happens to short,
long, multichannel and unreadable files. ``encode`` and the ``run`` method of a session
take their inputs by the same rules; audio that you already hold in memory is the
subject of :doc:`/guides/audio-arrays`.

This script analyzes the folder ``recordings`` and the file ``soundscape.wav``, prints
each file it read with its length in seconds and writes the detections into the folder
``results``, which must exist:

.. code-block:: python

   from pathlib import Path

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(["recordings", "soundscape.wav"])
     for path, seconds in zip(result.inputs, result.input_durations):
       print(Path(path).name, seconds)
     result.to_csv("results/detections.csv")

With two recordings in the folder, it prints these lines, then the status lines of
``to_csv``:

.. code-block:: text

   site-a.wav 120.0
   site-b.wav 120.0
   soundscape.wav 120.0

The calls are under the main guard because ``predict`` starts processes
(:ref:`processes-main-guard`).

.. _analyze-recordings-inputs:

Pass files, folders and lists
-----------------------------

The first argument of ``predict`` is positional-only and takes:

* a ``str`` or :class:`pathlib.Path` that names a file or a folder; a ``str`` is always
  one path;
* any iterable of them, such as a list, a set or a generator, with files and folders
  mixed.

A relative path is relative to the current working directory. ``predict`` checks the
paths and searches the folders in your process before it starts any process, so an
input error raises at once, usually a :exc:`ValueError`:

* :errmsg:`Input path '…' was not found.`
* :errmsg:`Input file '…' is not a supported audio format! Supported formats: ….`, for
  a file you name whose suffix birdnet does not read;
* :errmsg:`No valid audio files were found in the provided input paths.`, when the
  folders hold no such file or the list is empty;
* :errmsg:`Unsupported input type: …`, for anything that is neither a path nor an
  iterable of paths.

.. _analyze-recordings-formats:

Know which files are read
-------------------------

birdnet decides by the suffix of the file name, whatever its case, and reads files
with these suffixes:

.. bn-audio-formats::

.. versionchanged:: next
   ``.aif`` is read, like ``.aiff``.

A file you name with another suffix, such as ``.m4a``, ``.aac`` or ``.wma``, raises the
:exc:`ValueError` above. A folder is searched with all its subfolders, and files with
another suffix are skipped without a message. In a folder:

* hidden files count, such as the ``._`` files macOS leaves beside recordings on some
  drives; one that holds no audio ends up unprocessable
  (`Handle short, empty and unreadable files`_);
* a symbolic link to a file is read, but a link to a folder is not followed; a link to
  a folder that you pass yourself is searched. Measured with Python 3.11 to 3.14 on
  macOS.

A ``.raw`` file passes the suffix check but is never read: raw audio has no header that
gives its sample rate, and birdnet passes none, so the file ends up unprocessable.

.. _analyze-recordings-order:

Match results to your files
---------------------------

The result does not keep the order of your arguments. Before the run, ``predict``:

1. makes every path absolute with :meth:`pathlib.Path.absolute`, against the current
   working directory, without resolving symbolic links or ``..``;
2. drops repeated paths;
3. sorts the paths as :class:`pathlib.Path` objects.

``inputs`` holds the paths in that order, as strings, and every array of the result and
every row of its exports follows it (:ref:`result-formats-rows`). So:

* Paths sort folder by folder: ``/data/b/x.wav`` comes before ``/data/b c/x.wav`` and
  ``/data/b-c/x.wav``, while :func:`sorted` on the strings puts it last. Capital letters
  sort before small ones on macOS and Linux; on Windows case does not count.
* The same file under two spellings, such as ``d/a.wav`` and ``d/sub/../a.wav``, or a
  link and its target, is analyzed twice.

Match the result to your own list by path, made absolute the same way:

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

.. _analyze-recordings-channels:

Handle channels and sample rates
--------------------------------

A file may have any number of channels and any sample rate that libsndfile reads. The
producer process that reads it averages the channels to one and resamples each segment
to the sample rate of the model (:ref:`models-facts`), as
:ref:`Segments, overlap and speed <segments-cut>` shows. The result records neither the
channels nor the sample rate of a file.

To analyze each channel on its own, such as the two microphones of a stereo recorder,
read the file with ``soundfile`` and pass each channel as an array to
``predict_arrays`` (:ref:`audio-arrays-channels`).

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
     - No segments, so no detections. Its duration is 0.0, and it is not unprocessable.
   * - A header that cannot be read: a file that is not audio, an empty file, a
       ``.raw`` file
     - Skipped, with a warning in the session log. Its duration is 0.0, it has no
       detections, and the result lists it as unprocessable.
   * - A WAV file that ends before its header says
     - Analyzed up to where it ends; in a test, a file cut in half gave half the
       duration.
   * - Too long for the segment index that ``max_audio_duration_min`` sizes
     - The run fails (`Analyze long recordings`_).

:attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs` holds the indices
of the unprocessable files in ``inputs``; :ref:`Work with results <results-unreadable>`
shows how to collect them from a result. The session log (:ref:`pipeline-session-logs`)
names each such file in a warning that contains
:errmsg:`Could not read audio file #… '…'`, with the file's index in ``inputs`` after
the ``#``.

.. warning::

   A file whose header can be read but whose audio cannot be decoded fails the whole
   run, which returns no result. The :exc:`RuntimeError` begins
   with :errmsg:`Pipeline process '…' failed: …` and quotes the decoder's error, but
   neither it nor the session log at its default level names the file
   (:ref:`errors-unreadable-files`). To find it, analyze the files that did not reach
   ``on_file_complete`` one by one, as the script of
   :ref:`Analyze a large dataset <large-datasets-unreadable>` does, or check every file
   before a run (:ref:`known-limitations-undecodable`).

.. _analyze-recordings-long:

Analyze long recordings
-----------------------

A recording of any length works with the defaults. A producer reads each file once,
front to back, a segment at a time, so a recording does not have to fit into memory.

.. versionchanged:: 1.3.1
   Each file is read once. A producer used to reopen it for every segment, so reading
   an MP3 file slowed down with the square of its length.

What grows is the result in your process: every row is as long as the longest input of
the run, so analyze very long recordings in a run of their own
(:ref:`performance-result`).

Leave ``max_audio_duration_min`` at ``None``. A number of minutes sizes the integer
type of the segment indices that the shared memory holds for each batch, which saves
almost no memory, and the rows of the result can then be as long as that duration
(:ref:`performance-result`). An input with more segments than the type holds fails the
run with a :exc:`RuntimeError` that usually quotes a :exc:`ValueError`:
:errmsg:`Input … has a duration of … min and contains … segments, which exceeds the
maximum supported amount of segments ….`

.. _analyze-recordings-session:

Choose one call or a session
----------------------------

Each ``predict`` call starts its processes, whose workers load the model, and stops
them before it returns, also when it raises. For many analyses, such as one per folder
in a loop or one per request in a service, open a session with
:meth:`~birdnet.AcousticModelV3_0.predict_session` and call its
:meth:`~birdnet.AcousticPredictionSession.run` with the same inputs: the processes and
the loaded models stay for every run (:doc:`/apps/sessions`). Unlike ``predict``,
``run`` takes at most ``max_n_files`` files per call, 65,536 by default
(:ref:`sessions-max-n-files`).

To analyze thousands of files over hours, see the progress, keep each finished file's
result and resume after a failure, follow :doc:`/guides/large-datasets`.

With the default ``device="CPU"``, ``predict`` fits the number of workers to the
physical CPU cores and the memory (:ref:`performance-default-workers`); under a
scheduler, in a container or on a GPU, pass ``n_workers`` yourself
(:ref:`performance-n-workers`).
