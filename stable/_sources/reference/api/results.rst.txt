Acoustic results
================

A prediction result holds the best-scoring classes of each segment, an encoding result
one embedding per segment. Each kind comes in a variant for audio files and one for
audio arrays, and its members are documented once, on its base class.
:doc:`/reference/result-formats` specifies the exports.

.. currentmodule:: birdnet

.. _api-results-classes:

Result classes
--------------

An analysis returns :class:`~birdnet.AcousticFilePredictionResult`,
:class:`~birdnet.AcousticDataPredictionResult`,
:class:`~birdnet.AcousticFileEncodingResult` or
:class:`~birdnet.AcousticDataEncodingResult`
(:ref:`which method returns which <acoustic-models-methods>`). The file and the array
variant differ in ``inputs``: the paths of the files, or the indices of the arrays.
:class:`~birdnet.AcousticPredictionResultBase` and
:class:`~birdnet.AcousticEncodingResultBase` are never returned; annotate code that
takes either variant with them.

.. versionchanged:: 1.7.0
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, one of the four above, in place of its base class.

A result lives in your process, and no later run or the end of the session changes it
(:ref:`pipeline-stages`). The classmethod ``load`` reads a result that ``save`` wrote
(:ref:`result-formats-npz`).

.. versionchanged:: 1.3.1
   Each result that ``load`` returns holds arrays of its own.

.. _api-results-kinds:

Differing members
-----------------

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
   * - Failed inputs
     - :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`, a property,
       and in a file result
       :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files`
     - :meth:`~birdnet.AcousticEncodingResultBase.unprocessable_inputs`, a method

.. warning::

   Test the failed inputs with ``len()``: ``len(result.unprocessable_inputs())`` on an
   encoding result, ``len(result.unprocessable_inputs)`` on a prediction result. A
   bare ``if result.unprocessable_inputs:`` tests the method of an encoding result,
   which is always true, and the NumPy array of a prediction result, which is false
   when only the first input failed and raises :exc:`ValueError` when several failed.

A result has no ``len()``: ``n_inputs`` counts its inputs, and
``len(result.to_structured_array())`` its rows.

.. _api-results-any-kind:

Code for both kinds
-------------------

Code that takes either kind tells them apart with :func:`isinstance` where a member
differs:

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

.. code-block:: text

   AcousticFilePredictionResult ['broken.wav'] [  0. 120.]
   AcousticFileEncodingResult ['broken.wav'] [  0. 120.]

A file with an audio suffix that holds no audio does not fail the run: its duration is
0.0 and all its values are masked (:ref:`analyze-recordings-unreadable`).

.. _api-results-prediction:

Prediction results
------------------

``species_probs`` and the ``confidence`` column of the exports hold scores, except
where a model or an option gives logits (:ref:`scores-per-model`).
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

.. autoclass:: AcousticFilePredictionResult
   :members: get_unprocessed_files

.. autoclass:: AcousticDataPredictionResult

.. _api-results-encoding:

Encoding results
----------------

``to_parquet`` and ``save`` keep every value at full precision, ``to_csv`` six
decimals. :doc:`/guides/embeddings` shows how to extract and store embeddings.

.. autoclass:: AcousticEncodingResultBase
   :members: memory_size_MiB, embeddings, embeddings_masked, emb_dim, max_n_segments,
      to_structured_array, to_arrow_table, to_csv, unprocessable_inputs, inputs,
      n_inputs, input_durations, segment_duration_s, overlap_duration_s, speed,
      hop_duration_s, model_path, model_version, model_precision, model_fmin,
      model_fmax, model_sr, to_dataframe, to_parquet, __iter__, save, load

File and array encoding results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: AcousticFileEncodingResult

.. autoclass:: AcousticDataEncodingResult
