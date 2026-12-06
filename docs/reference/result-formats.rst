Result formats
==============

This page specifies every export of a result, field by field: the structured array, CSV,
Arrow, Parquet, DataFrame and ``.npz`` exports of the acoustic results, and the exports
of the geo model, which predicts the species expected at a location and week. It also
lists what a result does not record. Despite their names, the ``confidence`` column
and ``species_probs`` hold scores, not probabilities, and with some options logits or
softmax values (:ref:`scores-per-model`). :doc:`/guides/results` shows how to read a
result and choose an export.

.. _result-formats-exports:

Acoustic exports
----------------

Every acoustic result has six exports, documented on
:class:`~birdnet.AcousticPredictionResultBase` and
:class:`~birdnet.AcousticEncodingResultBase`. A file result
(:class:`~birdnet.AcousticFilePredictionResult`,
:class:`~birdnet.AcousticFileEncodingResult`) comes from audio files, an array result
(:class:`~birdnet.AcousticDataPredictionResult`,
:class:`~birdnet.AcousticDataEncodingResult`) from NumPy arrays.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 22 50

   * - Method
     - Output
     - Content
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_structured_array`
     - NumPy structured array
     - One row per detection, or per embedding of an encoding result
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe`
     - :class:`pandas.DataFrame`
     - The same rows
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`
     - :class:`pyarrow.Table`
     - The same rows, with the model and segment settings as metadata
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_parquet`
     - Parquet file
     - The Arrow table
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_csv`
     - CSV file
     - The same rows, with times rounded to 0.01 s and values to six decimals
   * - :meth:`~birdnet.AcousticPredictionResultBase.save`
     - ``.npz`` file
     - The whole result, which ``load()`` reads back

Every export except ``save()`` starts from ``to_structured_array()``, so they share its
rows and their order; each call builds the rows again. Beyond the rows, they keep
different parts of the result:

* The structured array, the DataFrame and the CSV file keep nothing else: not the
  model, the segment settings or the durations.
* The Arrow table and the Parquet file add as metadata the model, the number of inputs
  and the segment length, overlap and speed (`Arrow and Parquet`_), but neither
  ``input_durations`` nor which inputs were unprocessable.
* Only the ``.npz`` file keeps the whole result: the arrays with their masked slots,
  ``input_durations``, ``unprocessable_inputs``, the model and the segment settings.

``to_csv``, ``to_parquet`` and ``save`` overwrite an existing file and create no
folder: the scripts on this page write into a folder ``results``, so create it first.
The name of the file must end in the suffix of its format, in lowercase:
``.csv``, ``.parquet`` or ``.npz``. Another suffix raises :exc:`ValueError`, such as
:errmsg:`Output path must have a .parquet suffix`, and nothing is written.

.. _result-formats-rows:

Rows and their order
--------------------

``to_structured_array()`` returns one row per detection of a prediction result: one per
slot that ``species_masked`` leaves unmasked, so at most ``top_k`` per segment. An
encoding result gives one row per segment that has an embedding. These have no row:

* a segment past the end of its input;
* every segment of an unprocessable input;
* in a prediction result, an input without a single detection.

A table export of a prediction therefore cannot tell an input without detections from
an unprocessable one. The ``.npz`` file keeps ``unprocessable_inputs``, and the Arrow
metadata keeps the number of inputs.

The rows are sorted:

1. by input, in the order of ``inputs``: in a file result the absolute paths, sorted as
   :class:`pathlib.Path` objects (:ref:`analyze-recordings-order`), in an array
   result the order the arrays were given in;
2. then by segment;
3. then, in a prediction result, by score, highest first. Equal scores of one segment
   come in no particular order.

The raw arrays do not follow this order: the ``top_k`` slots of a segment in
``species_ids`` and ``species_probs`` are in no particular order
(:ref:`results-arrays`).

.. _result-formats-structured-array:

Structured array
----------------

:meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` returns a
one-dimensional NumPy structured array:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     rows = result.to_structured_array()
     print(len(rows), "rows")
     for name in rows.dtype.names:
       print(name, rows.dtype[name])

.. code-block:: text

   86 rows
   input object
   start_time float32
   end_time float32
   species_name object
   confidence float32

The fields, in this order:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 36 42

   * - Field
     - dtype
     - Content
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_INPUT | name`
     - ``object`` (a Python ``str``) in a file result; the unsigned integer dtype of
       ``inputs`` in an array result
     - The input as in ``inputs``: the absolute path of the file, or the index of the
       array
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_START_TIME | name`
     - ``float32``, or ``float64`` when ``input_durations`` is ``float64``
     - Start of the segment, in seconds of the recording
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_END_TIME | name`
     - as ``start_time``
     - End of the segment, in seconds of the recording
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.VAR_SPECIES_NAME
       | name`
     - ``object`` (a Python ``str``)
     - Prediction results: the label from ``species_list``
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.VAR_CONFIDENCE
       | name`
     - ``float32``, or ``float16`` with ``half_precision=True``
     - Prediction results: the score from ``species_probs``
   * - :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.VAR_EMBEDDING
       | name`
     - A sub-array of ``emb_dim`` values, ``float32``, or ``float16`` with
       ``half_precision=True``
     - Encoding results: the embedding of the segment

`Times and dtypes`_ gives the rules behind the times.

Iterating over a result (``for row in result``) yields the rows of
``to_structured_array()`` as ``numpy.void`` records; the whole array is built when the
iteration starts.

.. _result-formats-csv:

CSV
---

:meth:`~birdnet.AcousticPredictionResultBase.to_csv` writes the rows of
``to_structured_array()`` as text. The scripts on this page that save a file write it
into the folder ``results``, which must exist:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv")

The file begins like this, with the folder of each path shortened to ``/...``:

.. code-block:: text

   input,start_time,end_time,species_name,confidence
   "/.../soundscape.wav","00:00:00.00","00:00:03.00","Poecile atricapillus_Black-capped Chickadee",0.888569
   "/.../soundscape.wav","00:00:00.00","00:00:03.00","Haemorhous mexicanus_House Finch",0.423118
   "/.../soundscape.wav","00:00:03.00","00:00:06.00","Poecile atricapillus_Black-capped Chickadee",0.765182

* **Header.** ``input,start_time,end_time,species_name,confidence`` for a prediction
  result, ``input,start_time,end_time,embedding`` for an encoding result. A result
  without rows writes the header line only.
* **Quoting.** Every field except ``confidence`` is enclosed in double quotes, and a
  double quote inside a value is doubled, as RFC 4180 requires. An array result writes
  its index quoted too, as ``"0"``.
* **Times.** ``HH:MM:SS.ss``, rounded to hundredths of a second. Seconds that round to
  60.00 carry into the minute: 59.996 s is ``00:01:00.00``. The hours have at least two
  digits and do not wrap at 24: 90,061.5 s is ``25:01:01.50``.
* **Scores.** ``confidence`` has six decimals and no quotes.
* **Embeddings.** ``embedding`` is one quoted field with the ``emb_dim`` values,
  separated by commas, each with six decimals. A value smaller than 0.0000005 in
  magnitude is written as ``0.000000``, or ``-0.000000`` when negative.
* **Line endings.** ``os.linesep``: a line feed on Linux and macOS, a carriage return
  and a line feed on Windows.
* **Encoding.** ``encoding`` (default ``"utf-8"``) takes any name that :func:`open`
  accepts.
* **Output.** Unless ``silent=True``, ``to_csv`` prints
  :errmsg:`Preparing CSV export...` to stdout and shows a progress bar on stderr.
* **Suffix check.** It comes after that line and after all rows are built, so a wrong
  suffix costs the time and memory of the whole table before the :exc:`ValueError`.

.. versionchanged:: 1.4.0
   Seconds that round to 60.00 carry into the minute, and a double quote inside a value
   is doubled.

A CSV reader sees the times as text. :func:`pandas.to_timedelta` turns them into
seconds; this script reads the file that the script above wrote:

.. code-block:: python

   import pandas as pd

   detections = pd.read_csv("results/detections.csv")
   for column in ("start_time", "end_time"):
     detections[column] = pd.to_timedelta(detections[column]).dt.total_seconds()
   print(detections[["start_time", "end_time", "confidence"]].head(3))

.. code-block:: text

      start_time  end_time  confidence
   0         0.0       3.0    0.888569
   1         0.0       3.0    0.423118
   2         3.0       6.0    0.765182

The values keep the rounding of the CSV file. Parquet and ``.npz`` keep full precision.

.. _result-formats-arrow:

Arrow and Parquet
-----------------

:meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table` returns the rows of
``to_structured_array()`` as a :class:`pyarrow.Table`, and
:meth:`~birdnet.AcousticPredictionResultBase.to_parquet` writes that table to a Parquet
file. This script writes the file and reads its schema back:

.. code-block:: python

   import birdnet
   import pyarrow.parquet as pq

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.to_parquet("results/detections.parquet", silent=True)

     table = pq.read_table("results/detections.parquet")
     print(table.schema.remove_metadata())
     print(table.schema.metadata[b"segment_duration_s"])

.. code-block:: text

   input: dictionary<values=string, indices=int32, ordered=0> not null
   start_time: float not null
   end_time: float not null
   species_name: dictionary<values=string, indices=int32, ordered=0> not null
   confidence: float not null
   b'3.0'

Every column is non-nullable. The types:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Arrow type
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_INPUT | name`
     - Dictionary-encoded, with ``string`` values in a file result and the unsigned
       integer type of ``inputs`` in an array result, such as ``uint8``
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_START_TIME | name`,
       :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_END_TIME | name`
     - ``float`` (32 bits), or ``double`` where the structured array has ``float64``
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.VAR_SPECIES_NAME
       | name`
     - Dictionary-encoded, with ``string`` values
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.VAR_CONFIDENCE
       | name`
     - ``float``, or ``halffloat`` with ``half_precision=True``
   * - :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.VAR_EMBEDDING
       | name`
     - ``list<item: float>``, or ``list<item: halffloat>`` with ``half_precision=True``

Not every Arrow reader supports ``halffloat``. birdnet never writes the time columns in
it, but with ``half_precision=True`` the scores and embeddings are ``halffloat``.

A result without rows has the same schema.

.. versionchanged:: 1.4.0
   ``to_parquet`` writes a result without rows.

The ``embedding`` column is a chunked array with at most
:bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result._MAX_VALUES_PER_CHUNK
| int` values per chunk, the limit of the 32-bit offsets of an Arrow list.

Schema metadata
^^^^^^^^^^^^^^^

The schema metadata holds these keys. Each value is text; pyarrow returns keys and
values as bytes, as the output above shows.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Value
   * - ``segment_duration_s``, ``overlap_duration_s``, ``speed``
     - The segment length and overlap in seconds and the speed of the run, such as
       ``3.0``
   * - ``n_inputs``
     - The number of inputs, unprocessable ones included
   * - ``n_species``
     - Prediction results: the number of classes of the model
   * - ``embedding_dim``
     - Encoding results: the number of values of an embedding, ``emb_dim``
   * - ``model_path``
     - The model file or folder, as a path on the machine that ran the analysis
   * - ``model_version``, ``model_precision``
     - Such as ``3.0`` and ``fp32``
   * - ``model_fmin``, ``model_fmax``, ``model_sr``
     - The lowest and highest band-pass frequency the model accepts and its sample
       rate, in Hz, such as ``0``, ``15000`` and ``32000``

.. _result-formats-parquet:

Parquet files
^^^^^^^^^^^^^

* **Compression.** ``compression`` is ``"snappy"`` (the default), ``"none"``,
  ``"gzip"``, ``"brotli"``, ``"lz4"`` or ``"zstd"``. ``compression_level`` sets the
  level of the codec, and ``None`` keeps its default; ``"none"`` and ``"snappy"`` take
  no level. A level the codec refuses raises an exception and leaves no file at the
  path, not even one that was there before.
* **Suffix check and output.** The suffix is checked before anything else. Unless
  ``silent=True``, three status lines go to stdout, the last with the size of the file.
* **Reading back.** :func:`pyarrow.parquet.read_table` returns the same metadata and the
  same types, with two differences (pyarrow 25.0.0): the ``input`` column of an array
  result comes back as its plain unsigned integer type, such as ``uint8``, not
  dictionary-encoded, and the list items of ``embedding`` are named ``element``, so the
  type reads ``list<element: float>``.

.. _result-formats-dataframe:

DataFrame
---------

:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` returns the rows and columns
of ``to_structured_array()`` as a :class:`pandas.DataFrame` with a default integer
index. The numeric columns keep their dtypes. The text columns, ``species_name`` and
the ``input`` of a file result, hold Python strings: pandas 3 stores them in its ``str``
dtype, pandas 2 as ``object`` (seen with pandas 3.0.5 and 2.3.2).

The ``embedding`` column has the dtype ``object`` and holds one Python list of
``emb_dim`` floats per row, which is slow to build and large for many rows. For a large
encoding result use the ``embeddings`` array, the Arrow table or a Parquet file.

.. _result-formats-npz:

NumPy archive
-------------

:meth:`~birdnet.AcousticPredictionResultBase.save` writes the whole result to a ``.npz``
file, compressed by default (``compress=False`` stores the arrays uncompressed).
:meth:`~birdnet.AcousticPredictionResultBase.load` reads it back:

.. code-block:: python

   import birdnet
   import numpy as np

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     model.predict("soundscape.wav").save("results/detections.npz")

     with np.load("results/detections.npz") as archive:
       print(archive["species_probs"].shape, archive["input_durations"])

     result = birdnet.AcousticFilePredictionResult.load("results/detections.npz")
     print(len(result.to_structured_array()), "rows")

.. code-block:: text

   (1, 40, 5) [120.]
   86 rows

Every acoustic result stores these keys, with ``n`` the number of unprocessable inputs:

.. list-table::
   :header-rows: 1
   :widths: 44 22 34

   * - Key
     - Shape
     - dtype
   * - :bn-const:`birdnet.core.base.NP_MODEL_PATH_KEY | name`,
       :bn-const:`birdnet.core.base.NP_MODEL_VERSION_KEY | name`,
       :bn-const:`birdnet.core.base.NP_MODEL_PRECISION_KEY | name`
     - ``(1,)``
     - ``<U``
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.NP_INPUTS_KEY | name`
     - ``(n_inputs,)``
     - ``<U`` in a file result, unsigned integer in an array result
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.NP_INPUT_DURATIONS_KEY
       | name`
     - ``(n_inputs,)``
     - ``float32`` or ``float64``; ``float16`` in some files saved by birdnet 1.6.0 or
       older
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.NP_SEGMENT_DURATION_S_KEY
       | name`,
       :bn-const:`birdnet.acoustic.inference.core.result_base.NP_OVERLAP_DURATION_S_KEY
       | name`,
       :bn-const:`birdnet.acoustic.inference.core.result_base.NP_SPEED_KEY | name`
     - ``(1,)``
     - The smallest float dtype that holds the value exactly
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.NP_MODEL_FMIN_KEY | name`,
       :bn-const:`birdnet.acoustic.inference.core.result_base.NP_MODEL_FMAX_KEY | name`,
       :bn-const:`birdnet.acoustic.inference.core.result_base.NP_MODEL_SR_KEY | name`
     - ``(1,)``
     - The smallest unsigned integer dtype that holds the value
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_UNPROCESSABLE_INPUTS_KEY
       | name`
     - ``(n,)``
     - Unsigned integer

A prediction result adds:

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - Key
     - Shape
     - dtype
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_IDS_KEY
       | name`
     - ``(n_inputs, max_n_segments, top_k)``
     - Unsigned integer
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_PROBS_KEY
       | name`
     - ``(n_inputs, max_n_segments, top_k)``
     - ``float32`` or ``float16``
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_MASKED_KEY
       | name`
     - ``(n_inputs, max_n_segments, top_k)``
     - ``bool``
   * - :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_LIST_KEY
       | name`
     - ``(n_species,)``
     - ``<U``

An encoding result adds:

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - Key
     - Shape
     - dtype
   * - :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.NP_EMB_KEY
       | name`
     - ``(n_inputs, max_n_segments, emb_dim)``
     - ``float32`` or ``float16``
   * - :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.NP_EMB_MASKED_KEY
       | name`
     - ``(n_inputs, max_n_segments, emb_dim)``
     - ``bool``

`Times and dtypes`_ says which dtype applies when.

* The arrays are stored as the result holds them, masked slots included; only the
  unmasked slots hold defined values (:ref:`results-arrays`).
* ``load()`` restores every array with its dtype and values, so the exports of the
  loaded result equal those of the saved one.
* The file does not record the class of the result, so call ``load()`` on the class
  that saved it. Loading the file of an encoding result with a prediction class, or the
  reverse, raises :exc:`KeyError` naming the first missing key. The file and array
  classes of one kind load each other's files without an error.
* The files birdnet writes hold no pickled objects, so :func:`numpy.load` with its
  default ``allow_pickle=False`` reads them, as the example does. ``load()`` opens a
  file with ``allow_pickle=True``, so a crafted file can run code while it loads: load
  only files you trust (:ref:`results-save`).

.. _result-formats-times:

Times and dtypes
----------------

Times are in seconds of the recording, from its start. For segment ``j`` of input
``i``:

.. code-block:: text

   hop_duration_s = (segment_duration_s - overlap_duration_s) * speed
   start_time     = j * float(hop_duration_s)
   end_time       = min(start_time + segment_duration_s * speed, input_durations[i])

The minimum clips the end of a segment that runs past the end of its input to the
duration of the input: the last segment, and with an overlap the last few. The model
still received a full segment, padded with silence (:ref:`segments-times`).

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Array
     - dtype
     - When
   * - ``input_durations``
     - ``float32``
     - The longest input of the run is at most 16,777,216 s; always in a result passed
       to ``on_file_complete``
   * - ``input_durations``
     - ``float64``
     - A longer input
   * - ``input_durations``
     - ``float16``
     - Only in a result that birdnet 1.6.0 or older saved, when its longest input was
       at most 2,048 s
   * - ``start_time``, ``end_time``
     - ``float32``
     - ``input_durations`` is ``float32`` or ``float16``
   * - ``start_time``, ``end_time``
     - ``float64``
     - ``input_durations`` is ``float64``
   * - ``species_probs``, ``embeddings``
     - ``float32``
     - By default
   * - ``species_probs``, ``embeddings``
     - ``float16``
     - ``half_precision=True``
   * - ``species_ids``
     - ``uint8``
     - A model of at most 256 classes, such as a small custom classifier
   * - ``species_ids``
     - ``uint16``
     - A model of 257 to 65,536 classes, which every official model is
   * - ``unprocessable_inputs``, ``inputs`` of an array result
     - unsigned integer
     - The smallest dtype that holds the largest index; ``uint8`` when empty

.. versionchanged:: next
   A run stores ``input_durations`` as float32 at least. Before, it stored float16 when
   no input was longer than 2,048 s, which rounds a duration from 512 s on to half a
   second and from 1,024 s on to a whole second, and the last ``end_time`` of an input
   carried that rounding: a recording of 1,234.567 s ended at 1,235.0 s
   (:issue:`192`). A result that birdnet 1.6.0 or older saved keeps its float16
   durations when it is loaded.

* Start times are rounded to float32: with ``overlap_duration_s=0.1`` and the default
  3 s segments, the second segment starts at 2.9000000953674316 s.
* ``segment_duration_s``, ``overlap_duration_s`` and ``speed`` are stored without
  rounding, and the properties return them as Python floats.
  :attr:`~birdnet.AcousticPredictionResultBase.hop_duration_s` returns a NumPy scalar
  in the dtype of its computation: ``numpy.float16(3.0)`` with the defaults,
  ``numpy.float64(2.9)`` with an overlap of 0.1 s. A Python ``int`` times a float16
  scalar stays float16 with NumPy 2, so with the defaults
  ``j * result.hop_duration_s``, for a ``j`` from :class:`range` or :func:`enumerate`,
  is rounded past 2,048 s (2,104 s instead of 2,103 s for segment 701) and is ``inf``
  from segment 21,833 on, which starts at 65,499 s; other float16 hops go wrong at
  other lengths. Compute a start time as ``j * float(result.hop_duration_s)``
  (:ref:`known limitation <known-limitations-hop-float16>`).
* The CSV file rounds times to hundredths of a second (`CSV`_).

.. _result-formats-geo:

Geo exports
-----------

A :class:`~birdnet.GeoPredictionResult` holds one score for every class of the geo
model. Its exports hold only the classes whose score reached ``min_confidence``, one
row or line per class; :meth:`~birdnet.GeoPredictionResult.save` writes the whole
result. This script writes the CSV file into the folder ``results``, which must
exist:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   result.to_csv("results/species.csv")

The file begins:

.. code-block:: text

   species_name,confidence
   Acanthis flammea_Redpoll,0.09565579891204834
   Accipiter striatus_Sharp-shinned Hawk,0.9630678296089172

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Content
   * - :meth:`~birdnet.GeoPredictionResult.to_structured_array`
     - The fields
       :bn-const:`birdnet.geo.inference.prediction_result.VAR_SPECIES_NAME | name`
       (``<U``, as wide as the longest label it holds, ``<U1`` when it is empty) and
       :bn-const:`birdnet.geo.inference.prediction_result.VAR_CONFIDENCE | name` (the
       dtype of ``species_probs``)
   * - :meth:`~birdnet.GeoPredictionResult.to_dataframe`
     - The same columns, with a default integer index; the labels in the ``str`` dtype
       with pandas 3, ``object`` with pandas 2
   * - :meth:`~birdnet.GeoPredictionResult.to_arrow_table`
     - The same columns as ``string`` (not dictionary-encoded) and ``float``, or
       ``halffloat`` for float16 scores, both non-nullable. The only metadata key,
       ``n_species``, holds the number of classes of the model, not of rows.
   * - :meth:`~birdnet.GeoPredictionResult.to_csv`
     - The header line ``species_name,confidence``, then one line per class
   * - :meth:`~birdnet.GeoPredictionResult.to_txt`
     - One label per line, without its score, and a line break after the last; a single
       empty line when every class is masked
   * - :meth:`~birdnet.GeoPredictionResult.to_set`
     - A :class:`set` of the labels
   * - :meth:`~birdnet.GeoPredictionResult.save`
     - The ``.npz`` file described below

A geo result has no ``to_parquet``: :func:`pyarrow.parquet.write_table` writes its Arrow
table.

Every method in the table except ``to_set`` and ``save`` takes ``sort_by``, which
orders the rows:

* ``"species"``, the default: by label in Unicode code point order, which for official
  labels is by scientific name;
* ``"confidences"``: by score, highest first;
* ``None``: in the order of the model's outputs.

Another value raises :exc:`ValueError` with :errmsg:`sort_by must be either None,
'species' or 'confidences'`, though not when every class is masked.

``to_csv`` and ``to_txt`` take ``sort_by`` and ``encoding`` (default ``"utf8"``) as
positional or keyword arguments, print nothing, and end their lines with
``os.linesep``. Like the acoustic exports, they need the suffix ``.csv`` or ``.txt`` in
lowercase (:errmsg:`Output path must have a .txt suffix`), overwrite an existing file
and create no folder.

In the CSV file:

* **Quoting.** A label is enclosed in double quotes when it holds a comma, a double
  quote or a line feed, and from Python 3.13 on also a carriage return. Its double
  quotes are doubled, as Python's ``csv`` module writes them. No English label holds
  one of these characters; some labels of other languages hold a comma, such as
  ``"Molothrus ater_Коровий трупиал, буроголовый желтушник"`` with ``lang="ru"``.
* **Scores.** A score is written with all the digits of its value as a Python float:
  ``0.9`` stored as float32 is ``0.8999999761581421``.
* **Empty result.** A result in which every class is masked writes the header line
  only.

.. versionchanged:: next
   A label with a comma is enclosed in double quotes. Before, it split its line into
   more fields than the header names.

The ``.npz`` file of a geo result holds these keys:

.. list-table::
   :header-rows: 1
   :widths: 40 22 38

   * - Key
     - Shape
     - dtype
   * - :bn-const:`birdnet.core.base.NP_MODEL_PATH_KEY | name`,
       :bn-const:`birdnet.core.base.NP_MODEL_VERSION_KEY | name`,
       :bn-const:`birdnet.core.base.NP_MODEL_PRECISION_KEY | name`
     - ``(1,)``
     - ``<U``
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_SPECIES_IDS_KEY | name`
     - ``(n_species,)``
     - Unsigned integer, ``uint16`` for the official models
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_SPECIES_PROBS_KEY | name`
     - ``(n_species,)``
     - ``float32``, or ``float16`` with ``half_precision=True``
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_SPECIES_MASKED_KEY | name`
     - ``(n_species,)``
     - ``bool``
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_SPECIES_LIST_KEY | name`
     - ``(n_species,)``
     - ``<U``
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_LATITUDE_KEY | name`,
       :bn-const:`birdnet.geo.inference.prediction_result.NP_LONGITUDE_KEY | name`
     - ``(1,)``
     - ``float32``
   * - :bn-const:`birdnet.geo.inference.prediction_result.NP_WEEK_KEY | name`
     - ``(1,)``
     - ``int8``: 1 to 48, or ``-1`` for the whole year

:meth:`~birdnet.GeoPredictionResult.load` reads the file back, with the same rules as
the acoustic ``load()`` (`NumPy archive`_).

.. _result-formats-not-recorded:

What a result does not record
-----------------------------

An acoustic result records the model (``model_path``, ``model_version``,
``model_precision``), the segment length, overlap and speed of the run, and its inputs
with their durations. It does not record the other arguments of the run, so two results
can look alike and still not be comparable:

* ``top_k``, except as the width of the arrays: the ``top_k`` property, which is
  ``n_species`` when the run passed ``None``. The table exports lose it.
* The thresholds and the species list: ``default_confidence_threshold``,
  ``custom_confidence_thresholds`` and ``custom_species_list``.
* The score options ``apply_sigmoid``, ``apply_softmax`` and ``sigmoid_sensitivity``,
  so nothing says whether the values are scores, logits or softmax values.
* The band-pass of the run, ``bandpass_fmin`` and ``bandpass_fmax``. ``model_fmin``
  and ``model_fmax`` hold the range the model accepts.
* ``half_precision``, other than through the ``float16`` dtype of the values.
* The backend, ``library``, ``device``, ``batch_size`` and ``n_workers``, and whether
  the model was official or custom: ``model_path`` names the file or folder that ran.
* The language, other than through the labels.
* The release of the model files: ``model_version`` names the model version only, such
  as ``3.0``. Only a file or folder name in ``model_path`` that carries a tag
  (:ref:`cache layout <cache-layout>`) tells two releases of the files apart.
* The birdnet release and the versions of the runtimes.

Of the exports, only the ``.npz`` file keeps all that the result records;
`Acoustic exports`_ lists what the others keep.

A geo result records its model, latitude, longitude and week, but not
``min_confidence`` (only its effect, ``species_masked``), ``year_round_aggregation``,
``half_precision`` (other than through the dtype) or ``device``. Its CSV, TXT and Arrow
exports hold none of these, not even the location and the week; only the ``.npz`` file
does.

:ref:`Work with results <results-settings>` shows how to keep the arguments of a run
with its result.
