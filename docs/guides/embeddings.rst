Embeddings
==========

``encode`` reads audio and cuts it into segments as ``predict`` does, but returns the
model's embedding of each segment instead of scores: a vector of numbers that describes
the sound. Use embeddings to cluster sounds, search for similar ones or train a
classifier of your own. This page shows how to compute them, turn them into a matrix
without empty and padded segments, store large runs and tell which embeddings you can
compare.

.. _embeddings-compute:

Compute embeddings
------------------

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.encode("recordings")
     print(type(result).__name__, result.embeddings.shape)

With two recordings of 120 s in ``recordings``, it prints:

.. code-block:: text

   AcousticFileEncodingResult (2, 40, 1280)

:meth:`~birdnet.AcousticModelV3_0.encode` takes files, folders and lists as ``predict``
does (:ref:`analyze-recordings-inputs`) and returns an
:class:`~birdnet.AcousticFileEncodingResult`. It starts processes, so the script needs
the main guard (:ref:`processes-main-guard`).

``encode`` has the segment settings of ``predict``: ``segment_size_s`` (BirdNET 3.0
only), ``overlap_duration_s``, ``speed`` and the band-pass (:doc:`/guides/segments`). It
has none of the options that pick classes, such as ``top_k``, the thresholds or
``custom_species_list``.

:meth:`~birdnet.AcousticModelV3_0.encode_arrays` takes audio arrays
(:doc:`/guides/audio-arrays`), and :meth:`~birdnet.AcousticModelV3_0.encode_session`
keeps the processes running for many runs (:doc:`/apps/sessions`). BirdNET 2.4 and
Perch v2 have the same three methods.

.. _embeddings-models:

Check that a model has embeddings
---------------------------------

Whether ``encode``, ``encode_arrays`` and ``encode_session`` work depends on the model
and its export:

.. bn-support-matrix::
   :kind: all
   :model-type: acoustic
   :columns: function, version, backend, embeddings

For a model without embeddings, the three methods raise :exc:`ValueError` with
:errmsg:`loaded backend does not support embeddings` when they create the session,
before any process starts. :func:`~birdnet.inspect_custom_tflite` tells whether a custom
TFLite file has embeddings (:attr:`~birdnet.CustomTFLiteInfo.supports_encoding`) before
you load it. Loaded with ``check_validity=False`` and an explicit version, such a file
is not inspected: one without embeddings passes this check and fails during the run
instead (:ref:`support-matrix-custom-limits`).

.. _embeddings-array:

Read the embeddings array
-------------------------

:attr:`~birdnet.AcousticEncodingResultBase.embeddings` has the shape
``(n_inputs, max_n_segments, emb_dim)``, in float32, or float16 with
``half_precision=True``:

* axis 0 follows :attr:`~birdnet.AcousticEncodingResultBase.inputs`;
* on axis 1, segment ``j`` starts at ``j * float(result.hop_duration_s)`` seconds of
  the recording, with ``float()`` against the rounding of a ``float16`` hop
  (:ref:`result-formats-times`), and the axis holds at least the segments of the
  longest input of the run;
* axis 2 holds the ``emb_dim`` values of one embedding, the model's embedding size:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: embeddings, segment

:attr:`~birdnet.AcousticEncodingResultBase.embeddings_masked` has the same shape and is
``True`` where a segment has no embedding: past the end of an input, and in every
segment of an input that could not be read. Select with ``embeddings_masked[..., 0]``
before you compute anything: the values under the mask are not defined, and the mask is
the same for all values of a segment.

.. _embeddings-matrix:

Get one row per segment
-----------------------

:meth:`~birdnet.AcousticEncodingResultBase.to_structured_array` returns one row for
each segment that has an embedding, sorted by input and then by segment, with the
fields ``input``, ``start_time``, ``end_time`` and ``embedding``. This script encodes
segments that overlap by 2 s and keeps those that hold at least 2 s of audio:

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

**Padded segments.** A segment that runs past the end of its input, the last one and
with an overlap the last few, is padded with silence to the full segment length
(:ref:`segments-times`). It is not masked: the model receives the padded audio, so
its embedding describes the silence too. Its ``end_time`` is clipped to the duration of
the input, so ``end_time - start_time`` is the audio it holds, within the rounding of
``input_durations`` (:ref:`result-formats-times`). Above, the last segment starts at
119 s and holds 1 s.

``rows["embedding"]`` is an array of shape ``(n, emb_dim)`` whose rows line up with
the other fields. It is a view into the rows; ``np.ascontiguousarray`` copies it into
one block of memory. Without the times,
``result.embeddings[~result.embeddings_masked[..., 0]]`` gives the matrix of all rows
of ``to_structured_array()``, before the filter, in the same order;
:ref:`the custom classifiers guide <custom-classifiers-detached>` runs a classifier head
on such a matrix.

.. _embeddings-store:

Store embeddings
----------------

Write large results to Parquet. This script writes the file into the folder
``results``, which must exist, and reads the embeddings back into a matrix:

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

The exports differ in what they keep:

* **Parquet** (:meth:`~birdnet.AcousticEncodingResultBase.to_parquet`) keeps every
  value as computed, in a list column, with the model and the segment settings as
  metadata (:ref:`result-formats-arrow`).
* **NumPy archive** (:meth:`~birdnet.AcousticEncodingResultBase.save`) keeps the whole
  result, the mask, the durations and the unprocessable inputs included.
  :meth:`~birdnet.AcousticEncodingResultBase.load` of the class that saved it, such as
  ``birdnet.AcousticFileEncodingResult.load(path)``, reads it back. It opens the file
  with pickling allowed, so load only files you trust (:ref:`result-formats-npz`).
* **CSV** (:meth:`~birdnet.AcousticEncodingResultBase.to_csv`) writes each embedding as
  one quoted field of values with six decimals, so it loses precision
  (:ref:`result-formats-csv`).
* **DataFrame** (:meth:`~birdnet.AcousticEncodingResultBase.to_dataframe`) holds one
  Python list of ``emb_dim`` floats per row, which is slow to build and large for many
  rows (:ref:`result-formats-dataframe`).

.. _embeddings-memory:

Keep the result small
---------------------

An encoding result holds all ``emb_dim`` values of every segment in your process, where
a prediction result with the default ``top_k`` holds five scores. Every input also gets
as many segments as the longest input of the run.
:ref:`Throughput and memory <performance-result>` gives the size and works out an
example. For a large corpus:

* pass the recordings to one :meth:`~birdnet.AcousticModelV3_0.encode_session` in
  chunks, and save each recording's embeddings from ``on_file_complete``, as the
  script in :ref:`Analyze a large dataset <large-datasets-embeddings>` does;
* group recordings of similar length, so that one long recording does not widen every
  row;
* pass ``half_precision=True``, which stores the values as float16, rounded as the
  table in `Compare embeddings`_ shows.

.. _embeddings-compare:

Compare embeddings
------------------

Compare embeddings only when the same model computed them the same way. They change
with:

* **The model.** The three models give vectors of different sizes, and a new release
  of a model's files can change every vector: embeddings of the BirdNET 3.0 preview do
  not carry over to the final release (:ref:`models-releases`).
* **The settings that change the audio.** ``segment_size_s``, ``speed`` and the
  band-pass change what the model receives. ``overlap_duration_s`` changes only where
  segments start: a larger overlap samples a recording more densely for a search.
* **The precision and the backend.** ``half_precision=True`` rounds the model's output
  to float16, an ``fp16`` model is another file (:ref:`support-matrix-precisions`), and
  the backends of one model differ slightly (:ref:`known-limitations-numeric`).

A result records the model in :attr:`~birdnet.AcousticEncodingResultBase.model_version`,
:attr:`~birdnet.AcousticEncodingResultBase.model_precision` and
:attr:`~birdnet.AcousticEncodingResultBase.model_path`, and the segment settings in
:attr:`~birdnet.AcousticEncodingResultBase.segment_duration_s`,
:attr:`~birdnet.AcousticEncodingResultBase.overlap_duration_s` and
:attr:`~birdnet.AcousticEncodingResultBase.speed`. It does not record the backend, the
band-pass or the birdnet release (:ref:`result-formats-not-recorded`), so store them
with the embeddings. This script prints which of the four properties that change the
vectors differ between two saved results:

.. code-block:: python

   import birdnet

   SETTINGS = ("model_version", "model_precision", "segment_duration_s", "speed")

   a = birdnet.AcousticFileEncodingResult.load("results/a.npz")
   b = birdnet.AcousticFileEncodingResult.load("results/b.npz")
   print([name for name in SETTINGS if getattr(a, name) != getattr(b, name)])

For a result of 3 s segments and one of 2 s, it printed ``['segment_duration_s']``.

In a run of BirdNET 3.0 on an Apple M1, on the CPU, with the example recording and its
first 10.5 s as inputs (44 segments), the embeddings differed from those of the
``onnx`` ``fp32`` model by at most:

.. list-table::
   :header-rows: 1

   * - Model and option
     - Largest difference of a value
   * - ``tf``, ``pb`` and ``pt`` in ``fp32``
     - 0.00016
   * - ``onnx`` ``fp32`` with ``half_precision=True``
     - 0.00011
   * - ``onnx`` ``fp16``
     - 0.018
   * - ``tf`` ``fp16``
     - 0.049

The largest value of an embedding in that run was 0.40.
