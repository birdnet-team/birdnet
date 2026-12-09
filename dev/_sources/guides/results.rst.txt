Work with results
=================

An acoustic prediction result holds its values as NumPy arrays and exports them to
tables and files. :ref:`api-results-classes` lists the class each call returns, and
:doc:`/reference/result-formats` every column and file.

.. _results-arrays:

Read the arrays
---------------

A prediction result holds three arrays of shape ``(n_inputs, max_n_segments, top_k)``:

* :attr:`~birdnet.AcousticPredictionResultBase.species_ids`: the class of each slot, an
  index into ``species_list``;
* :attr:`~birdnet.AcousticPredictionResultBase.species_probs`: its value, despite the
  name a score, or with some options a logit or softmax value
  (:ref:`scores-per-model`);
* :attr:`~birdnet.AcousticPredictionResultBase.species_masked`: ``True`` where the slot
  holds no detection.

The first axis follows ``inputs`` (:ref:`analyze-recordings-order`). The last has the
``top_k`` of the run, or with ``top_k=None`` as many slots as the segment with the most
detections needs, at least one. A slot is masked when its class missed a threshold or
the species list (:ref:`scores-combine`), past the end of a shorter input, and in every
segment of an input that could not be read.

.. warning::

   The ``top_k`` slots of a segment are in no particular order. Read the class of each
   slot from ``species_ids``, and select with the mask before you use a value: a masked
   slot holds an undefined value, and its class id can lie outside ``species_list``.

This script finds the best detection of each segment:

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

The best class of the first segment sits in its last slot.

.. _results-rows:

Get one row per detection
-------------------------

:meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` and
:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` return one row per unmasked
slot (:ref:`result-formats-rows`).

* The rows are sorted by input, then by segment, then by score, highest first, so the
  first row of a segment is its best detection.
* Each call, and ``for row in result``, builds the table again: on a large result,
  build it once.

.. _results-exports:

Choose an export
----------------

Every export except ``save()`` holds the rows of ``to_structured_array()``:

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
       decimals.
   * - Parquet, :meth:`~birdnet.AcousticPredictionResultBase.to_parquet`
     - Large runs and further analysis, with the model and the segment settings as
       metadata
     - With ``half_precision=True`` the scores are ``halffloat``, which not every
       reader supports.
   * - Arrow, :meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`
     - A library that takes a :class:`pyarrow.Table`, without a file
     - The table sits in memory beside the result's arrays.
   * - pandas, :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe`
     - Analysis in the same process
     - As for Arrow.
   * - ``.npz``, :meth:`~birdnet.AcousticPredictionResultBase.save`
     - The whole result, to load into birdnet later
     - Load only files you trust (`Save a result and load it again`_).

``to_csv``, ``to_parquet`` and ``save`` overwrite an existing file and create no
folder. birdnet writes no Raven selection tables; the related program for end users,
`BirdNET-Analyzer <https://birdnet-team.github.io/BirdNET-Analyzer/>`_, does.

.. _results-save:

Save a result and load it again
-------------------------------

:meth:`~birdnet.AcousticPredictionResultBase.save` writes the whole result to a ``.npz``
file. Read it back with the classmethod
:meth:`~birdnet.AcousticPredictionResultBase.load` of the class that saved it, such as
``birdnet.AcousticFilePredictionResult.load(path)`` for a result of ``predict``.

.. warning::

   ``load()`` opens the file with ``allow_pickle=True``, so a crafted file can run code
   while it loads: load only files you trust.

.. _results-unreadable:

Find the inputs that could not be read
--------------------------------------

A file whose header birdnet cannot read, such as an empty file, does not fail the run:
its index is in :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`, and
it has no rows in a table export. Collect such files from the result:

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

* :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files` returns the
  absolute paths. Only a file prediction result has it.
* Test the indices with ``len()``, not with a bare ``if`` (:ref:`api-results-kinds`).

.. versionchanged:: 1.7.0
   ``predict`` is annotated with :class:`~birdnet.AcousticFilePredictionResult`, so a
   type checker accepts ``get_unprocessed_files()`` without an :func:`isinstance`
   check.

A file whose audio cannot be decoded fails the whole run instead
(:ref:`errors-unreadable-files`).

.. _results-settings:

Keep the settings with the result
---------------------------------

A result records its model, inputs and segment settings, but not the thresholds, the
species list, the score options, the band-pass or the backend
(:ref:`result-formats-not-recorded`). Keep them in one dictionary, pass it to the
calls, and save it as JSON next to the result, with the versions of birdnet and the
runtime.
