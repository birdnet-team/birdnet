Work with results
=================

Every acoustic prediction returns a result object that holds its values as NumPy arrays
in your process and exports them to tables and files. This page shows how to read the
arrays correctly, export them, save and reload a result, find the inputs that could not
be read and keep the settings of a run. :doc:`/reference/result-formats` specifies every
column and file.

``predict`` returns an :class:`~birdnet.AcousticFilePredictionResult` and
``predict_arrays`` an :class:`~birdnet.AcousticDataPredictionResult`;
:ref:`the API reference <api-results-classes>` lists the class of every call, sessions
and ``on_file_complete`` included. Encoding results have the same exports and the same
``save()`` and ``load()`` (:doc:`/guides/embeddings`). The geo model, which predicts the
species expected at a location and week, returns results of its own
(:doc:`/guides/geo`).

.. _results-arrays:

Read the arrays
---------------

A prediction result holds three arrays of the shape
``(n_inputs, max_n_segments, top_k)``:

* :attr:`~birdnet.AcousticPredictionResultBase.species_ids`: the class of each slot, an
  index into ``species_list``, in the smallest unsigned integer dtype that holds every
  index (``uint16`` for the official models).
* :attr:`~birdnet.AcousticPredictionResultBase.species_probs`: the value of that class,
  as ``float32``, or ``float16`` with ``half_precision=True``. Despite its name it holds
  scores, not probabilities, and with some options logits or softmax values
  (:ref:`scores-per-model`).
* :attr:`~birdnet.AcousticPredictionResultBase.species_masked`: ``True`` where the slot
  holds no detection.

The first axis follows ``inputs``: the absolute paths of the files, sorted
(:ref:`analyze-recordings-order`), or the indices of the arrays in the order you gave
them. Segment ``j`` of an input starts at ``j * float(result.hop_duration_s)`` seconds
of the recording, with ``float()`` because the hop is a NumPy scalar that can be
float16 (:ref:`result-formats-times`), and the segment axis is at least as long as the
longest input needs. A slot is masked:

* when its class scored below its threshold or is not in ``custom_species_list``
  (:ref:`scores-combine`);
* in the segments past the end of a shorter input;
* in every segment of an input that could not be read.

.. warning::

   The ``top_k`` slots of a segment are in no particular order, also with
   ``top_k=None``: slot 0 need not hold the best class, nor slot ``i`` class ``i``,
   even where a run shows such an order. Read the class of each slot from
   ``species_ids``, and select with the mask before you use a value: a masked slot
   holds an undefined value, and its class id can lie outside ``species_list``.

This script prints the slots of the first segment as they are stored, then finds the
best detection of each segment:

.. code-block:: python

   import numpy as np

   import birdnet


   def best_detections(
     result: birdnet.AcousticPredictionResultBase,
   ) -> tuple[np.ndarray, np.ndarray]:
     """Return the class id and score of the best detection of each segment."""
     # A masked slot holds an undefined value, so it must never win.
     scores = np.where(result.species_masked, -np.inf, result.species_probs)
     slot = scores.argmax(axis=2)[..., np.newaxis]
     ids = np.take_along_axis(result.species_ids, slot, axis=2)[..., 0]
     return ids, np.take_along_axis(scores, slot, axis=2)[..., 0]


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     print(result.species_probs[0, 0])
     print(result.species_masked[0, 0])

     ids, scores = best_detections(result)
     found = np.isfinite(scores)  # False where a segment has no detection
     print(int(found.sum()), "of", found.size, "segments have a detection")
     for j in np.flatnonzero(found[0])[:3]:
       label = result.species_list[ids[0, j]]
       start = j * float(result.hop_duration_s)
       print(f"{start:4.1f} s  {label}  {scores[0, j]:.3f}")

.. code-block:: text

   [2.0295382e-05 1.3798475e-05 1.2665987e-05 4.2311805e-01 8.8856941e-01]
   [ True  True  True False False]
   39 of 40 segments have a detection
    0.0 s  Poecile atricapillus_Black-capped Chickadee  0.889
    3.0 s  Poecile atricapillus_Black-capped Chickadee  0.765
    6.0 s  Haemorhous mexicanus_House Finch  0.639

In this run the best class of the first segment sits in the last of its five slots, and
the three masked slots hold values that are not detections. The arrays of
``best_detections`` have the shape ``(n_inputs, max_n_segments)``; index
``species_list`` only where ``found`` is true.

.. _results-rows:

Get one row per detection
-------------------------

:meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` turns the arrays into
a table with one row per unmasked slot, and
:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` returns the same rows as a
:class:`pandas.DataFrame`:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     detections = result.to_dataframe()
     print(detections[["start_time", "species_name", "confidence"]].head(3))
     print(detections["species_name"].value_counts().head(3))

.. code-block:: text

      start_time                                 species_name  confidence
   0         0.0  Poecile atricapillus_Black-capped Chickadee    0.888569
   1         0.0             Haemorhous mexicanus_House Finch    0.423118
   2         3.0  Poecile atricapillus_Black-capped Chickadee    0.765182
   species_name
   Haemorhous mexicanus_House Finch    36
   Cyanocitta cristata_Blue Jay        14
   Junco hyemalis_Dark-eyed Junco      11
   Name: count, dtype: int64

* The columns are ``input``, ``start_time``, ``end_time``, ``species_name`` and
  ``confidence``, which holds the value of ``species_probs``. The times are seconds of
  the recording; the ``end_time`` of a segment that runs past the end of its input is
  the input's duration as ``input_durations`` stores it, which can be rounded
  (:ref:`result-formats-times`).
* The rows are sorted by input, then by segment, then by score, highest first, so the
  first row of a segment is its best detection. Equal scores of one segment come in no
  particular order.
* A class has at most one slot in a segment, so ``value_counts()`` counts the segments
  in which each class was detected.
* An input without a detection and an input that could not be read both have no rows,
  so the table cannot tell them apart (:ref:`result-formats-rows`).
* Each call builds the table again from the arrays, and so does iterating over the
  result (``for row in result``). On a large result, build it once and keep it.

.. _results-exports:

Choose an export
----------------

Every export except ``save()`` holds the rows of ``to_structured_array()``, in their
order. The formats differ in what they keep and in who can read them:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 24 38 38

   * - Export
     - Use it for
     - Watch out for
   * - CSV, :meth:`~birdnet.AcousticPredictionResultBase.to_csv`
     - People, spreadsheets and any tool that reads text
     - Times are ``HH:MM:SS.ss`` text, rounded to 0.01 s, and scores have six
       decimals. Lines end with ``os.linesep``, so with a carriage return and a line
       feed on Windows.
   * - Parquet, :meth:`~birdnet.AcousticPredictionResultBase.to_parquet`
     - Large runs and further analysis: the values of the result, with the model and
       the segment settings as metadata
     - With ``half_precision=True`` the scores are ``halffloat``, which not every
       reader supports.
   * - Arrow, :meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`
     - A library that takes a :class:`pyarrow.Table`, without a file
     - The table sits in memory beside the result's arrays
       (:ref:`performance-result`).
   * - pandas, :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe`
     - Analysis in the same process
     - As for Arrow.
   * - ``.npz``, :meth:`~birdnet.AcousticPredictionResultBase.save`
     - The whole result, to load into birdnet later
     - Load only files you trust (`Save a result and load it again`_).

* No table export keeps ``input_durations`` or the inputs that could not be read; only
  the ``.npz`` file keeps the whole result (:ref:`result-formats-exports`).
* ``to_csv``, ``to_parquet`` and ``save`` need the suffix of their format in lowercase,
  overwrite an existing file and create no folder. ``to_csv`` and ``to_parquet`` print
  status lines unless you pass ``silent=True``.
* ``to_parquet`` takes a codec as ``compression`` and its level as
  ``compression_level`` (:ref:`codecs <result-formats-parquet>`).

Create a folder named ``results``, then run this script. It writes a CSV and a Parquet
file and reads both back with pandas:

.. code-block:: python

   import pandas as pd

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv", silent=True)
     result.to_parquet("results/detections.parquet", silent=True)

     for table in (
       pd.read_csv("results/detections.csv"),
       pd.read_parquet("results/detections.parquet"),
     ):
       print(table["start_time"].iloc[2], table["confidence"].iloc[0])

.. code-block:: text

   00:00:03.00 0.888569
   3.0 0.8885694

From the CSV file pandas reads the time as text and the score rounded to six decimals;
from the Parquet file it reads the values of the result.

birdnet writes no Raven selection tables. `BirdNET-Analyzer
<https://birdnet-team.github.io/BirdNET-Analyzer/>`_, the related program for end
users, writes them.

.. _results-save:

Save a result and load it again
-------------------------------

:meth:`~birdnet.AcousticPredictionResultBase.save` writes the whole result to a ``.npz``
file, compressed unless you pass ``compress=False``, and the classmethod
:meth:`~birdnet.AcousticPredictionResultBase.load` of the same class reads it back with
every array unchanged. The script writes into the folder ``results``, which must exist:

.. code-block:: python

   import numpy as np

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.save("results/detections.npz")

     loaded = birdnet.AcousticFilePredictionResult.load("results/detections.npz")
     print(np.array_equal(loaded.species_probs, result.species_probs))
     print(loaded.n_inputs, loaded.top_k, len(loaded.to_structured_array()))

.. code-block:: text

   True
   1 5 86

* Call ``load()`` on the class that saved the file: the file does not record its class
  (:ref:`what the other classes do with it <result-formats-npz>`).
* A loaded result reports the ``model_path`` of the machine that ran the analysis.

.. warning::

   ``load()`` opens the file with ``allow_pickle=True``, so a crafted file can run code
   while it loads: load only files you trust. The files birdnet writes hold no pickled
   objects, so :func:`numpy.load` with its default ``allow_pickle=False`` reads them;
   use it to look into a file of unknown origin.

.. _results-unreadable:

Find the inputs that could not be read
--------------------------------------

A file that has the suffix of an audio format but whose header birdnet cannot read, such
as an empty file or one that is not audio at all, does not fail the run. Its index is in
:attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`, its duration is 0.0
and all its slots are masked, so it has no rows in a table export. Collect such files
from the result before you export it; the script writes their paths into the folder
``results``, which must exist:

.. code-block:: python

   from pathlib import Path

   import birdnet

   if __name__ == "__main__":
     # Not audio at all, so its header cannot be read.
     Path("broken.wav").write_bytes(b"not audio")

     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(["soundscape.wav", "broken.wav"])
     print(result.unprocessable_inputs, result.input_durations)

     failed = sorted(result.get_unprocessed_files())
     Path("results/not-read.txt").write_text("".join(f"{path}\n" for path in failed))
     print(len(failed), "of", result.n_inputs, "files could not be read")

.. code-block:: text

   [0] [  0. 120.]
   1 of 2 files could not be read

* ``unprocessable_inputs`` holds indices into ``inputs``, in ascending order.
  ``broken.wav`` has index 0 because a file result sorts its paths.
* :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files` returns the same
  files as a set of absolute :class:`pathlib.Path` objects. Only a file prediction
  result has it.
* An encoding result has a method,
  :meth:`~birdnet.AcousticEncodingResultBase.unprocessable_inputs`, in place of the
  property: ``result.inputs[result.unprocessable_inputs()]`` lists its failed inputs.
* Test the indices with ``len()``, not with a bare ``if``: :ref:`the API reference
  <api-results-kinds>` shows how a bare ``if`` goes wrong on each kind.

.. versionchanged:: next
   ``predict`` is annotated with :class:`~birdnet.AcousticFilePredictionResult`, so a
   type checker accepts ``get_unprocessed_files()`` without an :func:`isinstance`
   check.

Two kinds of file are not listed:

* A file whose header can be read but whose audio cannot be decoded fails the whole run
  (:ref:`errors-unreadable-files`).
* A WAV file with a valid header and no samples does not fail the run: its duration is
  0.0 and it has no rows, like an input that could not be read.

.. _results-settings:

Keep the settings with the result
---------------------------------

A result records its model in
:attr:`~birdnet.AcousticPredictionResultBase.model_version`,
:attr:`~birdnet.AcousticPredictionResultBase.model_precision` and
:attr:`~birdnet.AcousticPredictionResultBase.model_path`, its inputs with their
durations, and its segment length, overlap and speed in
:attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s`,
:attr:`~birdnet.AcousticPredictionResultBase.overlap_duration_s` and
:attr:`~birdnet.AcousticPredictionResultBase.speed`. It does not record the other
arguments of the run, such as the thresholds, ``custom_species_list``, the score
options and the band-pass, nor the backend, the language or the birdnet release
(:ref:`result-formats-not-recorded`). Keep them in one dictionary, pass it to the calls,
and write it next to the result, here in the folder ``results``, which must exist:

.. code-block:: python

   import json
   from importlib import metadata

   import birdnet

   # The arguments that shape the result, in one place for the call and the record.
   SETTINGS = {
     "model": ["acoustic", "3.0", "onnx"],
     "load": {"precision": "fp32", "lang": "en_us"},
     "predict": {
       "top_k": 5,
       "default_confidence_threshold": 0.1,
       "custom_species_list": None,
       "sigmoid_sensitivity": 1.0,
       "bandpass_fmin": 0,
       "bandpass_fmax": 15_000,
     },
   }

   if __name__ == "__main__":
     model = birdnet.load(*SETTINGS["model"], **SETTINGS["load"])
     result = model.predict("soundscape.wav", **SETTINGS["predict"])
     result.to_parquet("results/detections.parquet", silent=True)

     versions = {}
     for name in ("birdnet", "onnxruntime", "onnxruntime-gpu"):
       try:
         versions[name] = metadata.version(name)
       except metadata.PackageNotFoundError:
         pass
     with open("results/detections.json", "w", encoding="utf-8") as file:
       json.dump({**SETTINGS, "versions": versions}, file, indent=2)

``results/detections.json`` then holds the dictionary and the installed versions of
birdnet and ONNX Runtime, whose GPU build has a package name of its own. birdnet has no
``__version__`` attribute: :func:`importlib.metadata.version` reads the version of an
installed package.

.. _results-size:

Check the size of a result
--------------------------

:attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB` reports the memory that
the arrays of a result take, the label list included. The arrays grow with the number
of inputs, the length of the longest input and ``top_k``. :ref:`Throughput and memory
<performance-result>` gives the formula, estimates a run before you start it and lists
ways to keep the result small.
