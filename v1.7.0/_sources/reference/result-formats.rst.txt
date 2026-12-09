Result formats
==============

The exports of a result, field by field, and what a result does not record. The
``confidence`` column and ``species_probs`` hold scores, or with some options logits or
softmax values (:ref:`scores-per-model`). :doc:`/guides/results` shows how to choose an
export.

.. _result-formats-exports:

Acoustic exports
----------------

Every acoustic result has six exports, documented on
:class:`~birdnet.AcousticPredictionResultBase` and
:class:`~birdnet.AcousticEncodingResultBase`:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 22 50

   * - Method
     - Output
     - Content
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_structured_array`
     - NumPy structured array
     - One row per detection, or per embedding of an encoding result, and nothing else
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe`
     - :class:`pandas.DataFrame`
     - The same rows
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`
     - :class:`pyarrow.Table`
     - The same rows, with the model, the number of inputs and the segment settings as
       metadata
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_parquet`
     - Parquet file
     - The Arrow table
   * - :meth:`~birdnet.AcousticPredictionResultBase.to_csv`
     - CSV file
     - The same rows, with times rounded to 0.01 s and values to six decimals
   * - :meth:`~birdnet.AcousticPredictionResultBase.save`
     - ``.npz`` file
     - The whole result, which ``load()`` reads back

Every export except ``save()`` starts from ``to_structured_array()``, so they share its
rows and their order; each call builds the rows again. Only the ``.npz`` file keeps
``input_durations``, ``unprocessable_inputs`` and the masked slots of the arrays.

``to_csv``, ``to_parquet`` and ``save`` overwrite an existing file and create no folder.
The file name must end in the suffix of its format in lowercase, ``.csv``, ``.parquet``
or ``.npz``; another suffix raises :exc:`ValueError`, and nothing is written.

.. _result-formats-rows:

Rows and their order
--------------------

A prediction result has a row per slot that ``species_masked`` leaves unmasked, at most
``top_k`` per segment; an encoding result a row per segment with an embedding. These
have no row:

* a segment past the end of its input;
* every segment of an unprocessable input;
* in a prediction result, an input without a single detection.

A table export of a prediction therefore cannot tell an input without detections from
an unprocessable one.

The rows are sorted by input in the order of ``inputs``, which in a file result are the
absolute paths sorted as :class:`pathlib.Path` objects
(:ref:`analyze-recordings-order`); then by segment; then, in a prediction result, by
score, highest first, with ties in no particular order. The raw arrays are not sorted
(:ref:`results-arrays`).

.. _result-formats-structured-array:

Structured array
----------------

:meth:`~birdnet.AcousticPredictionResultBase.to_structured_array` returns a
one-dimensional NumPy structured array with these fields, in this order:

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
     - The absolute path of the file, or the index of the array
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_START_TIME | name`
     - ``float32``, or ``float64`` with a ``float64`` ``input_durations``
     - Start of the segment in seconds
   * - :bn-const:`birdnet.acoustic.inference.core.result_base.VAR_END_TIME | name`
     - as ``start_time``
     - End of the segment in seconds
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

Iterating over a result yields the rows of ``to_structured_array()`` as ``numpy.void``
records; the whole array is built when the iteration starts.

.. _result-formats-csv:

CSV
---

:meth:`~birdnet.AcousticPredictionResultBase.to_csv` writes the rows as text. A
prediction result begins like this, with the folder of each path shortened to ``/...``:

.. code-block:: text

   input,start_time,end_time,species_name,confidence
   "/.../soundscape.wav","00:00:00.00","00:00:03.00","Poecile atricapillus_Black-capped Chickadee",0.888569
   "/.../soundscape.wav","00:00:00.00","00:00:03.00","Haemorhous mexicanus_House Finch",0.423118
   "/.../soundscape.wav","00:00:03.00","00:00:06.00","Poecile atricapillus_Black-capped Chickadee",0.765182

* **Header.** An encoding result writes ``input,start_time,end_time,embedding``. A
  result without rows writes the header line only.
* **Quoting.** Every field except ``confidence`` is enclosed in double quotes, an array
  index too, and a double quote inside a value is doubled (RFC 4180).
* **Times.** ``HH:MM:SS.ss``, rounded to hundredths of a second, carrying into the
  minute (59.996 s is ``00:01:00.00``). The hours do not wrap at 24: 90,061.5 s is
  ``25:01:01.50``. :func:`pandas.to_timedelta` turns them back into seconds, with the
  rounding of the file.
* **Embeddings.** One quoted field with the ``emb_dim`` values, separated by commas,
  each with six decimals.
* **Lines and encoding.** Lines end with ``os.linesep``. ``encoding`` (default
  ``"utf-8"``) takes any name :func:`open` accepts.

.. versionchanged:: 1.4.0
   Seconds that round to 60.00 carry into the minute, and a double quote inside a value
   is doubled.

.. _result-formats-arrow:

Arrow and Parquet
-----------------

:meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table` returns the rows as a
:class:`pyarrow.Table`, and :meth:`~birdnet.AcousticPredictionResultBase.to_parquet`
writes that table to a Parquet file. Every column is non-nullable:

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
     - ``list<item: float>``, or ``list<item: halffloat>`` with ``half_precision=True``,
       in chunks of at most
       :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result._MAX_VALUES_PER_CHUNK
       | int` values

Not every Arrow reader supports ``halffloat``. A result without rows has the same
schema.

.. versionchanged:: 1.4.0
   ``to_parquet`` writes a result without rows.

The schema metadata holds these keys, each value as text; pyarrow returns keys and
values as bytes.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Value
   * - ``segment_duration_s``, ``overlap_duration_s``, ``speed``
     - The segment settings of the run, such as ``3.0``
   * - ``n_inputs``, ``n_species``, ``embedding_dim``
     - The number of inputs, unprocessable ones included; the number of classes of the
       model (prediction results) or ``emb_dim`` (encoding results)
   * - ``model_path``, ``model_version``, ``model_precision``
     - The model file or folder on the machine that ran the analysis; such as ``3.0``
       and ``fp32``
   * - ``model_fmin``, ``model_fmax``, ``model_sr``
     - The band-pass range the model accepts and its sample rate in Hz, such as ``0``,
       ``15000`` and ``32000``

.. _result-formats-parquet:

Parquet files
^^^^^^^^^^^^^

* **Compression.** ``compression`` is ``"snappy"`` (the default), ``"none"``,
  ``"gzip"``, ``"brotli"``, ``"lz4"`` or ``"zstd"``. ``compression_level`` sets the
  level of the codec, ``None`` its default; ``"none"`` and ``"snappy"`` take no level.
  A level the codec refuses raises an exception and leaves no file at the path.
* **Reading back.** :func:`pyarrow.parquet.read_table` returns the same metadata and
  types, except that the ``input`` column of an array result comes back as its plain
  integer type and the list items of ``embedding`` are named ``element``.

.. _result-formats-dataframe:

DataFrame
---------

:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` returns the rows as a
:class:`pandas.DataFrame` with a default integer index. The numeric columns keep their
dtypes; the text columns hold Python strings, in the ``str`` dtype with pandas 3 and as
``object`` with pandas 2. The ``embedding`` column holds one Python list per row, which
is slow and large for many rows: for a large encoding result use the ``embeddings``
array, the Arrow table or a Parquet file.

.. _result-formats-npz:

NumPy archive
-------------

:meth:`~birdnet.AcousticPredictionResultBase.save` writes the whole result to a ``.npz``
file, compressed unless ``compress=False``, and
:meth:`~birdnet.AcousticPredictionResultBase.load` reads it back. Every acoustic result
stores these keys, with ``n`` the number of unprocessable inputs:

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
     - `Times and dtypes`_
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
   * - Prediction results:
       :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_IDS_KEY
       | name`,
       :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_PROBS_KEY
       | name`,
       :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_MASKED_KEY
       | name`
     - ``(n_inputs, max_n_segments, top_k)``
     - Unsigned integer; ``float32`` or ``float16``; ``bool``
   * - Prediction results:
       :bn-const:`birdnet.acoustic.inference.core.prediction.prediction_result.NP_SPECIES_LIST_KEY
       | name`
     - ``(n_species,)``
     - ``<U``
   * - Encoding results:
       :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.NP_EMB_KEY
       | name`,
       :bn-const:`birdnet.acoustic.inference.core.encoding.encoding_result.NP_EMB_MASKED_KEY
       | name`
     - ``(n_inputs, max_n_segments, emb_dim)``
     - ``float32`` or ``float16``; ``bool``

* The arrays keep their masked slots, which hold no defined values
  (:ref:`results-arrays`). ``load()`` restores every array with its dtype.
* The file does not record the class of the result: call ``load()`` on the class that
  saved it. A prediction class loading an encoding file, or the reverse, raises
  :exc:`KeyError`.
* :func:`numpy.load` reads the files with its default ``allow_pickle=False``.
  ``load()`` uses ``allow_pickle=True``, so a crafted file can run code: load only
  files you trust (:ref:`results-save`).

.. _result-formats-times:

Times and dtypes
----------------

Times are in seconds of the recording, from its start. For segment ``j`` of input
``i``:

.. code-block:: text

   hop_duration_s = (segment_duration_s - overlap_duration_s) * speed
   start_time     = j * float(hop_duration_s)
   end_time       = min(start_time + segment_duration_s * speed, input_durations[i])

The minimum clips a segment that runs past the end of its input
(:ref:`segments-times`).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Array
     - dtype
   * - ``input_durations``
     - ``float32`` while the longest input of the run is at most 16,777,216 s, and
       always in a result passed to ``on_file_complete``; ``float64`` for a longer
       input; ``float16`` only in a result that birdnet 1.6.0 or older saved, when its
       longest input was at most 2,048 s
   * - ``species_ids``
     - ``uint8`` for a model of at most 256 classes, ``uint16`` for 257 to 65,536
       classes, which every official model has
   * - ``unprocessable_inputs``, ``inputs`` of an array result
     - The smallest unsigned integer dtype that holds the largest index; ``uint8``
       when empty

.. versionchanged:: 1.7.0
   A run stores ``input_durations`` as float32 at least. Before, it stored float16 when
   no input was longer than 2,048 s, which rounded the last ``end_time`` of an input:
   a recording of 1,234.567 s ended at 1,235.0 s (:issue:`192`). A result that birdnet
   1.6.0 or older saved keeps its float16 durations when it is loaded.

Times are float64 with a float64 ``input_durations`` and float32 otherwise: with
``overlap_duration_s=0.1`` the second segment starts at 2.9000000953674316 s.
:attr:`~birdnet.AcousticPredictionResultBase.hop_duration_s` is a NumPy scalar in the
dtype of its computation, ``numpy.float16(3.0)`` with the defaults, and
``j * result.hop_duration_s`` stays float16: rounded past 2,048 s, ``inf`` from
65,499 s on. Compute a start time as ``j * float(result.hop_duration_s)``.

.. _result-formats-geo:

Geo exports
-----------

A :class:`~birdnet.GeoPredictionResult` of the geo model, which predicts the species
expected at a location and week, holds a score for every class. Its exports hold only
the classes whose score reached ``min_confidence``, one row or line each, except
:meth:`~birdnet.GeoPredictionResult.save`, which writes the whole result.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Content
   * - :meth:`~birdnet.GeoPredictionResult.to_structured_array`
     - The fields
       :bn-const:`birdnet.geo.inference.prediction_result.VAR_SPECIES_NAME | name`
       (``<U``, as wide as the longest label, ``<U1`` when empty) and
       :bn-const:`birdnet.geo.inference.prediction_result.VAR_CONFIDENCE | name` (the
       dtype of ``species_probs``)
   * - :meth:`~birdnet.GeoPredictionResult.to_dataframe`
     - The same columns, with a default integer index
   * - :meth:`~birdnet.GeoPredictionResult.to_arrow_table`
     - The same columns as ``string`` (not dictionary-encoded) and ``float`` or
       ``halffloat``, non-nullable; the metadata key ``n_species`` holds the number of
       classes of the model, not of rows
   * - :meth:`~birdnet.GeoPredictionResult.to_csv`
     - The header line ``species_name,confidence``, then one line per class
   * - :meth:`~birdnet.GeoPredictionResult.to_txt`
     - One label per line, without its score, and a line break after the last
   * - :meth:`~birdnet.GeoPredictionResult.to_set`
     - A :class:`set` of the labels

A geo result has no ``to_parquet``: :func:`pyarrow.parquet.write_table` writes its Arrow
table. Every method in the table except ``to_set`` takes ``sort_by``:

* ``"species"``, the default: by label in Unicode code point order, which for official
  labels is by scientific name;
* ``"confidences"``: by score, highest first;
* ``None``: in the order of the model's outputs.

``to_csv`` and ``to_txt`` take ``encoding`` (default ``"utf8"``), print nothing, end
their lines with ``os.linesep`` and follow the file rules of the acoustic exports, with
the suffix ``.csv`` or ``.txt``. The CSV file quotes a label that holds a comma, a
double quote or a line feed, which some labels in languages other than English do, and
writes a score with all the digits of its value as a Python float: ``0.9`` stored as
float32 is ``0.8999999761581421``.

.. versionchanged:: 1.7.0
   A label with a comma is enclosed in double quotes. Before, it split its line into
   more fields than the header names.

The ``.npz`` file holds the three model keys of the acoustic file and these;
:meth:`~birdnet.GeoPredictionResult.load` reads it back with the rules of the acoustic
``load()`` (`NumPy archive`_):

.. list-table::
   :header-rows: 1
   :widths: 40 22 38

   * - Key
     - Shape
     - dtype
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

.. _result-formats-not-recorded:

What a result does not record
-----------------------------

An acoustic result records the model, the segment settings and its inputs with their
durations. It does not record, so two alike results need not be comparable:

* ``top_k``, except as the width of the arrays (the ``top_k`` property), which the
  table exports lose and which a run with ``top_k=None`` fits to its detections;
* the thresholds and the species list;
* ``apply_sigmoid``, ``apply_softmax`` and ``sigmoid_sensitivity``, so nothing says
  whether the values are scores, logits or softmax values;
* the band-pass of the run (``model_fmin`` and ``model_fmax`` are the model's range);
* ``half_precision``, other than through the ``float16`` dtype;
* the backend, ``library``, ``device``, ``batch_size``, ``n_workers``, and whether the
  model was official or custom;
* the language, other than through the labels;
* the release of the model files, other than through a tag in the file name in
  ``model_path`` (:ref:`cache-layout`);
* the birdnet release and the versions of the runtimes.

A geo result records its model, latitude, longitude and week, but not
``min_confidence`` (only its effect, ``species_masked``), ``year_round_aggregation``,
``half_precision`` (other than through the dtype) or ``device``. Only its ``.npz`` file
keeps even the location and the week.

:ref:`Work with results <results-settings>` shows how to keep the arguments of a run
with its result.
