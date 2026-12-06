Embeddings
==========

``encode`` reads audio and cuts it into segments as ``predict`` does, but returns the
model's embedding of each segment instead of scores: a vector of numbers that describes
the sound. Use embeddings to cluster sounds, search for similar ones or train a
classifier of your own.

.. _embeddings-compute:

Compute embeddings
------------------

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.encode("recordings")
     print(type(result).__name__, result.embeddings.shape)

.. code-block:: text

   AcousticFileEncodingResult (2, 40, 1280)

:meth:`~birdnet.AcousticModelV3_0.encode` takes the inputs of ``predict``
(:ref:`analyze-recordings-inputs`) and its segment settings (:doc:`/guides/segments`),
but none of the options that pick classes. It starts processes, so the script needs the
main guard (:ref:`processes-main-guard`).
:meth:`~birdnet.AcousticModelV3_0.encode_arrays` takes audio arrays
(:doc:`/guides/audio-arrays`), and :meth:`~birdnet.AcousticModelV3_0.encode_session`
keeps the processes running for many runs (:doc:`/apps/sessions`). BirdNET 2.4 and
Perch v2 have the same three methods.

.. _embeddings-models:

Check that a model has embeddings
---------------------------------

.. bn-support-matrix::
   :kind: all
   :model-type: acoustic
   :columns: function, version, backend, embeddings

For a model without embeddings, the three methods raise :exc:`ValueError` before any
process starts. :func:`~birdnet.inspect_custom_tflite` tells whether a custom TFLite
file has embeddings (:attr:`~birdnet.CustomTFLiteInfo.supports_encoding`).

.. _embeddings-array:

Read the embeddings array
-------------------------

:attr:`~birdnet.AcousticEncodingResultBase.embeddings` has the shape
``(n_inputs, max_n_segments, emb_dim)``, in float32, or float16 with
``half_precision=True``. Axis 0 follows
:attr:`~birdnet.AcousticEncodingResultBase.inputs`, and segment ``j`` starts at
``j * float(result.hop_duration_s)`` seconds. ``emb_dim`` is the model's embedding
size:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: embeddings, segment

:attr:`~birdnet.AcousticEncodingResultBase.embeddings_masked` is ``True`` where a
segment has no embedding: past the end of an input, and in every segment of an input
that could not be read. The values under the mask are not defined, so select with
``embeddings_masked[..., 0]`` before you compute anything.

.. _embeddings-matrix:

Get one row per segment
-----------------------

:meth:`~birdnet.AcousticEncodingResultBase.to_structured_array` returns one row for
each segment that has an embedding, with the fields ``input``, ``start_time``,
``end_time`` and ``embedding``. This script encodes segments that overlap by 2 s and
keeps those that hold at least 2 s of audio:

.. code-block:: python

   import numpy as np

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.encode("soundscape.wav", overlap_duration_s=2.0)
     rows = result.to_structured_array()
     last = rows[-1]
     print(len(rows), "segments, the last", last["start_time"], last["end_time"])

     # The part of a segment past the end of its recording is silence.
     rows = rows[rows["end_time"] - rows["start_time"] >= 2.0]
     vectors = np.ascontiguousarray(rows["embedding"])
     print(vectors.shape, vectors.dtype)

.. code-block:: text

   120 segments, the last 119.0 120.0
   (119, 1280) float32

A segment that runs past the end of its input is padded with silence and not masked, so
its embedding describes the silence too (:ref:`segments-times`). Its ``end_time`` is
clipped to the input, so ``end_time - start_time`` is the audio it holds. Without the
times, ``result.embeddings[~result.embeddings_masked[..., 0]]`` gives the same matrix
before the filter, in the same order (:ref:`custom-classifiers-detached`).

.. _embeddings-store:

Store embeddings
----------------

Write large results to Parquet, which keeps every value as computed, with the model and
the segment settings as metadata:

.. code-block:: python

   import pyarrow.compute as pc
   import pyarrow.parquet as pq

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.encode("recordings")
     result.to_parquet("results/embeddings.parquet", silent=True)

     table = pq.read_table("results/embeddings.parquet")
     emb_dim = int(table.schema.metadata[b"embedding_dim"])
     vectors = pc.list_flatten(table["embedding"]).to_numpy().reshape(-1, emb_dim)
     print(vectors.shape, vectors.dtype)

.. code-block:: text

   (80, 1280) float32

:meth:`~birdnet.AcousticEncodingResultBase.save` keeps the whole result, mask included;
:meth:`~birdnet.AcousticEncodingResultBase.load` reads it back with pickling allowed, so
load only files you trust. CSV rounds the values to six decimals, and a DataFrame is
slow to build for many rows (:doc:`/reference/result-formats`).

An encoding result holds all ``emb_dim`` values of every segment in your process, and
every input gets as many segments as the longest input of the run
(:ref:`performance-result`). For a large corpus, save each recording's embeddings from
``on_file_complete`` of an ``encode_session`` (:ref:`large-datasets-embeddings`), group
recordings of similar length, or pass ``half_precision=True``.

.. _embeddings-compare:

Compare embeddings
------------------

Compare embeddings only when the same model computed them the same way. The model and
the release of its files (:ref:`models-releases`), ``segment_size_s``, ``speed``, the
band-pass, the precision and the backend all change the vectors
(:ref:`known-limitations-numeric`); ``overlap_duration_s`` changes only where segments
start. A result records the model and the segment settings, but not the backend, the
band-pass or the birdnet release (:ref:`result-formats-not-recorded`), so store them
with the embeddings.
