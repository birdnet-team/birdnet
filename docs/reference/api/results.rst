Acoustic results
================

Every acoustic analysis returns a result object: a prediction result holds the
best-scoring classes of each segment, an encoding result one embedding per segment.
Each kind comes in a variant for audio files and one for audio arrays. This page
documents their members once, on the base class of each kind, and
:doc:`/reference/result-formats` specifies the columns and files of the exports.

.. currentmodule:: birdnet

.. _api-results-classes:

Result classes
--------------

An analysis returns one of four classes:

:class:`~birdnet.AcousticFilePredictionResult`
   Returned by ``predict`` of an acoustic model and by
   :meth:`~birdnet.AcousticPredictionSession.run` of a prediction session, and passed
   to ``on_file_complete`` of either, once per file.

:class:`~birdnet.AcousticDataPredictionResult`
   Returned by ``predict_arrays`` of an acoustic model and by
   :meth:`~birdnet.AcousticPredictionSession.run_arrays` of a prediction session.

:class:`~birdnet.AcousticFileEncodingResult`
   Returned by ``encode`` of an acoustic model and by
   :meth:`~birdnet.AcousticEncodingSession.run` of an encoding session, and passed to
   ``on_file_complete`` of either, once per file.

:class:`~birdnet.AcousticDataEncodingResult`
   Returned by ``encode_arrays`` of an acoustic model and by
   :meth:`~birdnet.AcousticEncodingSession.run_arrays` of an encoding session.

The file and the array variant of a kind differ in what identifies an input.
``inputs`` and the ``input`` column of the table exports hold:

* in a file result, the absolute path of each file as a string, in the order of sorted
  :class:`pathlib.Path` objects;
* in an array result, the index of each array, in the order you gave the arrays.

:class:`~birdnet.AcousticFilePredictionResult` also adds one member,
:meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files`; the other three
variants add none.

No analysis returns :class:`~birdnet.AcousticPredictionResultBase` or
:class:`~birdnet.AcousticEncodingResultBase`. They document the members of their kind
and serve as annotations for code that takes the file and the array variant alike.

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, one of the four above, in place of its base class.

A result lives in your process: the thread that called the analysis fills its arrays as
the workers deliver their output (:ref:`pipeline-stages`). Each run returns a new
result, and neither a later run of the same session nor the end of the session changes
the arrays of an earlier result.

The classmethod ``load`` of each class returns a result from a file that ``save`` wrote
(:ref:`result-formats-npz`).

.. versionchanged:: 1.3.1
   Each result that ``load`` returns holds arrays of its own.

.. _api-results-kinds:

Shared and differing members
----------------------------

Prediction and encoding results share most of their members. These differ:

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 20 40 40

   * -
     - Prediction results
     - Encoding results
   * - Values
     - :attr:`~birdnet.AcousticPredictionResultBase.species_ids`,
       :attr:`~birdnet.AcousticPredictionResultBase.species_probs` and
       :attr:`~birdnet.AcousticPredictionResultBase.species_masked`, each of shape
       ``(n_inputs, max_n_segments, top_k)``
     - :attr:`~birdnet.AcousticEncodingResultBase.embeddings` and
       :attr:`~birdnet.AcousticEncodingResultBase.embeddings_masked`, each of shape
       ``(n_inputs, max_n_segments, emb_dim)``
   * - Last axis
     - :attr:`~birdnet.AcousticPredictionResultBase.top_k` slots per segment;
       :attr:`~birdnet.AcousticPredictionResultBase.species_list` and
       :attr:`~birdnet.AcousticPredictionResultBase.n_species` name and count the
       classes
     - :attr:`~birdnet.AcousticEncodingResultBase.emb_dim` values per embedding
   * - Failed inputs
     - :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`, a property,
       and in a file result
       :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files`
     - :meth:`~birdnet.AcousticEncodingResultBase.unprocessable_inputs`, a method

.. warning::

   Test the failed inputs with ``len()``: ``len(result.unprocessable_inputs())`` on an
   encoding result, ``len(result.unprocessable_inputs)`` on a prediction result. A
   bare ``if`` goes wrong on both kinds:

   * On an encoding result ``unprocessable_inputs`` is a method. Without the
     parentheses it is the method itself, which is always true:
     ``if result.unprocessable_inputs:`` takes its branch also when every input was
     processed, and ``len(result.unprocessable_inputs)`` raises :exc:`TypeError`.
   * On a prediction result ``unprocessable_inputs`` is a NumPy array.
     ``if result.unprocessable_inputs:`` is false when only the first input failed, and
     raises :exc:`ValueError` when more than one failed and, with NumPy 2.5.1, also when
     none failed.

Both kinds have the same members for:

* the inputs: :attr:`~birdnet.AcousticPredictionResultBase.inputs`,
  :attr:`~birdnet.AcousticPredictionResultBase.n_inputs` and
  :attr:`~birdnet.AcousticPredictionResultBase.input_durations`;
* the segments: :attr:`~birdnet.AcousticPredictionResultBase.max_n_segments`,
  :attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s`,
  :attr:`~birdnet.AcousticPredictionResultBase.overlap_duration_s`,
  :attr:`~birdnet.AcousticPredictionResultBase.speed` and
  :attr:`~birdnet.AcousticPredictionResultBase.hop_duration_s`, a NumPy scalar to
  convert with ``float()`` before computing start times (:ref:`result-formats-times`);
* the model: :attr:`~birdnet.AcousticPredictionResultBase.model_path`,
  :attr:`~birdnet.AcousticPredictionResultBase.model_version`,
  :attr:`~birdnet.AcousticPredictionResultBase.model_precision`,
  :attr:`~birdnet.AcousticPredictionResultBase.model_fmin`,
  :attr:`~birdnet.AcousticPredictionResultBase.model_fmax` and
  :attr:`~birdnet.AcousticPredictionResultBase.model_sr`;
* the exports: :meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` and
  the four built on it, :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe`,
  :meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`,
  :meth:`~birdnet.AcousticPredictionResultBase.to_parquet` and
  :meth:`~birdnet.AcousticPredictionResultBase.to_csv`
  (:ref:`result-formats-exports`), and iteration over the rows of
  ``to_structured_array()``;
* the file of the whole result: :meth:`~birdnet.AcousticPredictionResultBase.save` and
  :meth:`~birdnet.AcousticPredictionResultBase.load`;
* the memory its arrays take:
  :attr:`~birdnet.AcousticPredictionResultBase.memory_size_MiB`.

A result has no ``len()``: ``n_inputs`` counts its inputs, and
``len(result.to_structured_array())`` its rows.

.. _api-results-any-kind:

Code for both kinds
-------------------

Code that takes either kind of result tells them apart with :func:`isinstance` where a
member differs. This function returns the inputs that could not be processed, from a
file or an array result of either kind:

.. code-block:: python

   from pathlib import Path

   import numpy as np

   import birdnet

   AcousticResult = (
     birdnet.AcousticPredictionResultBase | birdnet.AcousticEncodingResultBase
   )


   def failed_inputs(result: AcousticResult) -> np.ndarray:
     # A property of prediction results, a method of encoding results.
     if isinstance(result, birdnet.AcousticEncodingResultBase):
       return result.inputs[result.unprocessable_inputs()]
     return result.inputs[result.unprocessable_inputs]


   if __name__ == "__main__":
     # A file that holds no audio stands in for a damaged recording.
     Path("broken.wav").write_bytes(b"not audio")

     model = birdnet.load("acoustic", "3.0", "onnx")
     inputs = ["soundscape.wav", "broken.wav"]
     for result in (model.predict(inputs), model.encode(inputs)):
       names = [Path(path).name for path in failed_inputs(result)]
       print(type(result).__name__, names, result.input_durations)

It prints the class of each result, the inputs it could not process and the duration of
each input in seconds:

.. code-block:: text

   AcousticFilePredictionResult ['broken.wav'] [  0. 120.]
   AcousticFileEncodingResult ['broken.wav'] [  0. 120.]

* ``broken.wav`` is the first input of both results, because a file result sorts its
  paths, and ``input_durations`` and every array follow that order.
* A file that has the suffix of an audio format but holds no audio does not fail the
  run: its duration is 0.0, all its values are masked, and it has no rows in the
  exports. :ref:`Analyze recordings <analyze-recordings-unreadable>` says what happens
  to other inputs that cannot be read.
* A type checker such as mypy narrows ``result`` to the kind of each branch, so it
  accepts both forms of ``unprocessable_inputs``.

.. _api-results-prediction:

Prediction results
------------------

Use the arrays ``species_ids``, ``species_probs`` and ``species_masked`` for work on
many segments and inputs at once, and
:meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` or an export for a
table of the detections. Despite their names, ``species_probs`` and the ``confidence``
column of the exports hold scores, not probabilities, except that Perch v2 gives logits
by default and some options give logits or softmax values (:ref:`scores-per-model`).
:doc:`/guides/results` shows how to read a result.

.. autoclass:: AcousticPredictionResultBase
   :members: memory_size_MiB, species_list, species_ids, species_probs, species_masked,
      n_species, max_n_segments, top_k, unprocessable_inputs, to_structured_array,
      to_arrow_table, to_csv, inputs, n_inputs, input_durations, segment_duration_s,
      overlap_duration_s, speed, hop_duration_s, model_path, model_version,
      model_precision, model_fmin, model_fmax, model_sr, to_dataframe, to_parquet,
      __iter__, save, load

File and array prediction results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both classes have every member of :class:`~birdnet.AcousticPredictionResultBase`.

.. autoclass:: AcousticFilePredictionResult
   :members: get_unprocessed_files

.. autoclass:: AcousticDataPredictionResult

.. _api-results-encoding:

Encoding results
----------------

Use ``embeddings`` with its mask ``embeddings_masked`` for computation. To store
embeddings, :meth:`~birdnet.AcousticEncodingResultBase.to_parquet` and
:meth:`~birdnet.AcousticEncodingResultBase.save` keep every value at full precision,
while ``to_csv()`` writes each value with six decimals and ``to_dataframe()`` builds a
Python list for each row. :doc:`/guides/embeddings` shows how to extract and store
embeddings.

.. autoclass:: AcousticEncodingResultBase
   :members: memory_size_MiB, embeddings, embeddings_masked, emb_dim, max_n_segments,
      to_structured_array, to_arrow_table, to_csv, unprocessable_inputs, inputs,
      n_inputs, input_durations, segment_duration_s, overlap_duration_s, speed,
      hop_duration_s, model_path, model_version, model_precision, model_fmin,
      model_fmax, model_sr, to_dataframe, to_parquet, __iter__, save, load

File and array encoding results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both classes have every member of :class:`~birdnet.AcousticEncodingResultBase` and add
none.

.. autoclass:: AcousticFileEncodingResult

.. autoclass:: AcousticDataEncodingResult
