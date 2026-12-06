Upgrading
=========

A newer birdnet release can break code written for an earlier one, install other
runtimes or change its results. This page lists those changes, newest first, and says
what to do about each; every other change is in the
:doc:`changelog </reference/changelog>`. Start at the symptom you see, or at the release
you come from, and read every section above it.

.. contents:: On this page
   :local:
   :depth: 1

.. _upgrading-find:

Find your change
----------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 60 40

   * - Symptom
     - Releases
   * - :exc:`ImportError`, :exc:`ModuleNotFoundError` or :exc:`AttributeError` for a
       name of birdnet
     - :ref:`1.4.0 <upgrading-1-4-0>`, :ref:`0.2 <upgrading-0-2>`,
       :ref:`0.1 <upgrading-0-1>`
   * - :exc:`KeyError` ``'file_path'``, or a column that is missing
     - :ref:`0.2 <upgrading-0-2>`
   * - A script that worked fails in a pipeline process, or runs its analysis more than
       once
     - :ref:`1.2.0 <upgrading-1-2-0>`, :ref:`1.0.0 <upgrading-1-0-0>`
   * - :errmsg:`requires TensorFlow, which is not installed.`
     - :ref:`development version <upgrading-next>`, :ref:`1.1.0 <upgrading-1-1-0>`
   * - :exc:`ValueError` for ``batch_size``, ``device``, ``segment_size_s`` or
       ``apply_softmax``
     - :ref:`development version <upgrading-next>`, :ref:`1.6.0 <upgrading-1-6-0>`,
       :ref:`1.4.0 <upgrading-1-4-0>`, :ref:`1.2.0 <upgrading-1-2-0>`,
       :ref:`1.1.0 <upgrading-1-1-0>`
   * - Another exception type for the same mistake
     - :ref:`development version <upgrading-next>`, :ref:`1.6.0 <upgrading-1-6-0>`,
       :ref:`1.4.0 <upgrading-1-4-0>`
   * - :errmsg:`species '…' is not available in the model`, or other species names
     - :ref:`1.5.1 <upgrading-1-5-1>`, :ref:`1.5.0 <upgrading-1-5-0>`,
       :ref:`1.2.0 <upgrading-1-2-0>`
   * - Other scores for the same recording
     - :ref:`development version <upgrading-next>`, :ref:`1.6.0 <upgrading-1-6-0>`,
       :ref:`1.5.1 <upgrading-1-5-1>`,
       :ref:`1.5.0 <upgrading-1-5-0>`, :ref:`1.3.1 <upgrading-1-3>`,
       :ref:`1.2.0 <upgrading-1-2-0>`, :ref:`1.1.0 <upgrading-1-1-0>`,
       :ref:`1.0.0 <upgrading-1-0-0>`, :ref:`0.2 <upgrading-0-2>`
   * - Fewer workers than CPU cores
     - :ref:`development version <upgrading-next>`, :ref:`1.4.0 <upgrading-1-4-0>`
   * - An install that fails or lacks a runtime
     - :ref:`development version <upgrading-next>`, :ref:`1.6.0 <upgrading-1-6-0>`,
       :ref:`1.1.0 <upgrading-1-1-0>`
   * - A new download at the first load, and old model files left on the disk
     - :ref:`1.5.1 <upgrading-1-5-1>`, :ref:`1.5.0 <upgrading-1-5-0>`,
       :ref:`1.1.0 <upgrading-1-1-0>`

.. the heading is renamed at a release

.. _upgrading-next:

Development version
-------------------

These changes are on the main branch and in no release yet. The changelog lists them
under :ref:`changelog-unreleased`.

The 3.0 methods default to ``batch_size=None``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** The six analysis methods of :class:`~birdnet.AcousticModelV3_0`
default to ``batch_size=None``, which means 1, or 8 on a Mac's GPU. The default was 1.
BirdNET 2.4 and Perch v2 keep 1.

**Consequence.** Runs that do not use a Mac's GPU do not change. Code that reads the
default from the signature, such as a settings dialog, gets ``None``.

**What to do.** Accept ``None`` where such code expects a number, or pass the batch
size you want.

A Mac's GPU runs the acoustic 3.0 model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: next

:bdg-warning:`experimental` **What changed.** On a Mac with Apple silicon,
``device="GPU"`` runs the official acoustic 3.0 model on the ``onnx`` backend in
``fp32`` through CoreML, where it failed before. With ``n_workers=None`` such a session
starts one worker.

**Consequence.** Code that passes ``device="GPU"`` on every platform uses the Mac's GPU
for this model. The other models and backends still raise on a Mac, and the errors of
``pb``, ``pt`` and ``onnx`` now say what runs on its GPU.

**What to do.** Read :doc:`/deployment/mac-gpu` before you rely on it, or pass
``device="CPU"`` to stay on the CPU.

Folders include ``.aif`` files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** birdnet reads files with the suffix ``.aif``, in upper or lower case.
A folder analysis left them out, and such a file passed by name raised a
:exc:`ValueError`: :errmsg:`is not a supported audio format`.

**Consequence.** A folder that holds ``.aif`` files gives more inputs, and the inputs
that sort after them get other positions in the result.

**What to do.** Match results to recordings by path, through the result's
:attr:`~birdnet.AcousticPredictionResultBase.inputs`, not by position.

TensorFlow installs on Python 3.14
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** ``birdnet[tf]`` and ``birdnet[and-cuda]`` install TensorFlow on
Python 3.14, except on an Intel Mac. On an Intel Mac with Python 3.13 they install no
TensorFlow, where pip could not resolve them before.

**Consequence.** On Python 3.14 the ``pb`` backend, the ``tf`` backend with its default
library, custom classifiers and Perch v2 run. The geo 3.0 model, which predicts the
species expected at a location and week, does not run on ``tf`` there: that backend
needs TensorFlow 2.18 or 2.19, which have no wheels for 3.14.

**What to do.** Install the extra again on Python 3.14. On an Intel Mac, use Python 3.11
or 3.12 for TensorFlow (:ref:`installation-runtimes`).

Three checks no longer raise a bare ``AssertionError``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** These mistakes raised an :exc:`AssertionError` without a message:

* ``run`` or ``run_arrays`` of an acoustic or geo session outside its ``with`` block,
  and entering a session that is already open, raise :exc:`RuntimeError`, such as
  :errmsg:`This session is not open: call run() and run_arrays() inside a 'with
  session:' block.` Under ``python -O`` the first raised :exc:`AttributeError` and the
  second started a second set of processes.
* A geo model on the ``tf`` backend with a ``device`` other than ``"CPU"`` raises
  :exc:`ValueError` when ``predict`` or ``predict_session`` creates the session.
* A ``segment_size_s`` of 0 or less for BirdNET 3.0 raises :exc:`ValueError`.

A ``segment_size_s`` that is not a number now raises a :exc:`TypeError` that names the
parameter.

**Consequence.** An ``except AssertionError`` around these calls no longer catches
these errors.

**What to do.** Fix the call, or catch the new type. :ref:`The sessions reference
<api-sessions-state-errors>` gives the rules of a session.

Geo CSV exports quote labels with commas
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** :meth:`~birdnet.GeoPredictionResult.to_csv` writes with Python's
``csv`` module, which encloses a label that contains a comma, a double quote or a line
feed in double quotes. It wrote every label as it is.

**Consequence.** A row whose label has a comma used to split into more fields than the
header names. The changelog counts 25 such labels in the 2.4 ``pl``, ``ru`` and ``th``
files and 20 in the 3.0 files. Every other row is written byte for byte as before.

**What to do.** Read the file with a CSV parser (:ref:`result-formats-geo`).

``birdnet-benchmark`` takes fewer ``--show-stats`` values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** Three things changed in the command:

* ``--show-stats`` takes ``progress`` or ``benchmark``. ``no`` and ``minimal`` failed
  after the model had loaded and are refused now.
* The statistics files hold the highest memory sample of the run and the session's
  start method, where they held a median and the start method of the command's own
  process.
* A run in which no input could be read ends with exit code 1, not an
  :exc:`AssertionError`.

**What to do.** Drop ``no`` and ``minimal`` from your scripts, and read the memory
figures as maxima (:ref:`cli-benchmark-stats-json`, :ref:`cli-run-errors`).

File lengths are stored as float32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** A run stores
:attr:`~birdnet.AcousticPredictionResultBase.input_durations` as float32 at least. It
stored float16 when no input was longer than 2,048 s, which rounds a length to half a
second from 512 s on and to a whole second from 1,024 s on.

**Consequence.** The last segment of an input ends at the length of the recording,
where it could end up to half a second off, or where it started. A result that birdnet
1.6.0 or older saved keeps its rounded lengths when you load it.

**What to do.** Drop a workaround that reads the length from the file, and run the
analysis again where the last end times matter (:ref:`result-formats-times`).

.. _upgrading-next-speed:

Some values of ``speed`` give other scores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionchanged:: next

**What changed.** With a ``speed`` other than 1, birdnet cuts each segment from the
recording at the segment's own start time. It stepped through the recording by a hop
rounded to whole samples, which drifted, and for some values the run stopped with
:extmsg:`ValueError: zip() argument 2 is longer than argument 1`.

**Consequence.** Those runs finish. Where ``segment length × speed`` is no whole number
of samples, such as ``speed=1/7`` at 48 kHz, the cuts move by a few samples and the
scores change. On a minute of the example recording with ``speed=1/7``, 104 of 143
segments kept their top class, about as many as when the recording is shifted by one
sample (100). With ``speed=0.5`` and ``speed=0.3`` every score stayed the same.

**What to do.** Drop a workaround that changes ``speed`` slightly, and do not compare
such scores with those of 1.6.0 (:ref:`segments-speed`).

.. _upgrading-1-6-0:

birdnet 1.6.0
-------------

From 1.5.1; every change is in the :ref:`changelog <changelog-v1-6-0>`.

ONNX Runtime 1.18 or newer is required
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** birdnet asks for ``onnxruntime>=1.18.0``; 1.5.1 asked for 1.16.0 or
newer.

**Consequence.** ONNX Runtime 1.16 and 1.17 cannot load the 3.0 ONNX files, which have
IR version 10 (:extmsg:`Unsupported model IR version: 10, max supported IR version:
9`). An environment that pins an older ONNX Runtime does not resolve.

**What to do.** Lift the pin. For a GPU build, follow :ref:`the GPU install steps
<gpus-install-onnx>`.

Devices are checked when the session is created
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** Every analysis method of an acoustic model checks ``device`` when it
creates its session, before any process starts, and raises :exc:`ValueError` for:

* a name without ``CPU`` or ``GPU``, such as ``"gpu"`` or ``"cuda"``:
  :errmsg:`device must contain 'CPU' or 'GPU'`;
* a device list of another length than ``n_workers``: :errmsg:`length of device list
  (…) must match number of workers (…)`;
* a GPU for the ``tf`` backend: :errmsg:`its TFLite interpreter runs on the CPU only,
  so device must be 'CPU'`.

**Consequence.** These calls failed late, in a worker or with an :exc:`IndexError`, and
a list longer than ``n_workers`` ran with its extra entries ignored. With
``n_workers=None`` a device list starts one worker for each entry.

**What to do.** Write ``CPU`` and ``GPU`` in capitals, and leave ``n_workers`` at
``None`` when you pass a list. :ref:`The backends reference <backends-device>` gives
the grammar.

A GPU that cannot be used raises
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** Where ONNX Runtime cannot create its GPU provider, the ``onnx``
backend raises a :exc:`ValueError` that names the provider, inside the session's
:exc:`RuntimeError` for the acoustic models. The ``pb`` backend raises
:errmsg:`No GPU found!` where TensorFlow lists no GPU, and the geo 3.0 ``pb`` model a
:exc:`RuntimeError` where TensorFlow's oneDNN rewrite keeps it off the GPU.

**Consequence.** The ``onnx`` backend ran such a session on the CPU without an error.
The ``pb`` cases failed with an :exc:`AssertionError` or TensorFlow's ``NotFoundError``.

**What to do.** Repair the GPU install, or pass ``device="CPU"``
(:ref:`gpus-errors`, :ref:`gpus-onednn`).

The ``tf`` backend runs on XNNPACK
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The ``tf`` backend lets the interpreter run the acoustic ``fp32``
models, the 2.4 ``fp16`` model and custom classifiers on its XNNPACK delegate, wherever
a session reads graph outputs only.

**Consequence.** Scores move by float noise; the changelog measured up to 0.00002 on a
3.0 score. Each worker holds XNNPACK's copy of the weights, about 60 MiB more for 2.4
and 300 MiB more for 3.0 by the changelog's figures.

**What to do.** Keep your thresholds. If you set ``n_workers`` close to what your
memory holds, check the memory again (:ref:`performance-n-workers`).

.. _upgrading-1-5-1:

birdnet 1.5.1
-------------

From 1.5.0; every change is in the :ref:`changelog <changelog-v1-5-1>`.

The acoustic 3.0 files are those of release 3.0.1
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** birdnet downloads release 3.0.1 of the acoustic 3.0 files: the same
weights, classes and labels, exported again. The ``onnx`` and ``pb`` files no longer
return NaN for a segment of digital silence.

**Consequence.** The first load of each backend downloads its files again, and the
files of 1.5.0 stay on the disk. On the example recording the changelog measured score
shifts of about 0.0001 at most, and up to 0.02 for the ``fp16`` ``onnx`` file.

**What to do.** Fill the cache again on machines without internet access
(:ref:`model-cache-fill`), and remove the old files (:ref:`model-cache-clean-up`).
:ref:`The models reference <models-releases>` lists the releases of the files.

Regional 3.0 labels name more species in their language
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** For ``pt_pt``, ``es_ec``, ``es_es``, ``es_mx`` and ``zh``, the
acoustic 3.0 labels take a name from the base language before they fall back to the
English one.

**Consequence.** Species lists and per-species thresholds written with the earlier
labels of these languages no longer match: a label that changed raises
:exc:`ValueError`.

**What to do.** Build them again from the model's
:attr:`~birdnet.AcousticModelV3_0.species_list` (:ref:`species-lists-fallbacks`).

.. _upgrading-1-5-0:

birdnet 1.5.0
-------------

From 1.4.0. The :ref:`changelog <changelog-v1-5-0>` marks this release as breaking and
lists every change.

Acoustic 3.0 is the final release
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The acoustic 3.0 model is the final release, with 11,725 classes
where the preview had 11,560, in another order and with updated names.

**Consequence.** Class indices, labels, scores and embeddings all differ. Results,
species lists, per-species thresholds and stored embeddings made with the preview do
not carry over. The first load downloads the new files, and the preview's files stay
on the disk.

**What to do.** Run the analyses you compare again, move your species lists
(:ref:`species-lists-match`) and choose your thresholds again (:ref:`scores-transfer`).
Remove the preview's files when no older birdnet uses them
(:ref:`model-cache-clean-up`).

The acoustic and the geo 3.0 model name species differently
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The acoustic 3.0 labels come from the model's own label file, no
longer from the taxonomy of the geo model.

**Consequence.** 124 of the 10,874 species the two 3.0 models share by scientific name
differ in their English name, and about 40 more birds differ in their scientific name.
Code that matches the labels of the two models as whole strings misses these species.

**What to do.** Match the labels by scientific name first and, in ``en_us``, by English
name for the rest, but not by an English name that the geo model gives to two species
(:ref:`species-lists-match`).
:ref:`Limit an analysis to a location <location-filter-3-0>` shows the whole step.

.. _upgrading-1-4-0:

birdnet 1.4.0
-------------

From 1.3.1; every change is in the :ref:`changelog <changelog-v1-4-0>`.

``n_workers=None`` fits the memory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The default worker count is the largest that fits the memory
available to the process, at most one per physical core. It was one per physical core.

**Consequence.** On a machine or container with little memory per core, a run starts
fewer workers than before, where the old count could get workers killed mid-run.

**What to do.** Nothing, or pass an ``n_workers`` of your own, which birdnet takes as
given (:ref:`performance-default-workers`).

.. _upgrading-public-names:

The 3.0 classes and the vocabulary are public
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** :class:`~birdnet.AcousticModelV3_0`, :class:`~birdnet.GeoModelV3_0`,
:class:`~birdnet.AcousticSessionBase`, the ``Literal`` types, the ``VALID_`` lists and
the defaults of the loaders are importable from ``birdnet``. The internal module
``birdnet.utils.helper`` was split into topic modules; two of its functions,
``assert_queue_is_empty`` and ``itertools_batched``, are gone from it.

**Consequence.** Importing those two functions from ``birdnet.utils.helper`` fails.
Code that imported the other names from the modules that define them still runs, but
those paths are internal, and a release can move them.

**What to do.** Import them from ``birdnet`` (:ref:`api-public-and-internal`). Code
such as this

.. code-block:: python

   from birdnet.acoustic.models.v3_0.model import AcousticModelV3_0
   from birdnet.globals import VALID_MODEL_BACKENDS

becomes:

.. code-block:: python

   from birdnet import VALID_MODEL_BACKENDS, AcousticModelV3_0

   print(AcousticModelV3_0.get_n_classes(), VALID_MODEL_BACKENDS)

Errors come earlier and carry their cause
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** These arguments raise when the session is created, where they failed
during the run or were accepted:

* in an encoding session, a ``speed`` that is not a number (:exc:`TypeError`) or lies
  outside 0.01 to 100 (:exc:`ValueError`), and a ``progress_callback`` without
  ``show_stats="progress"`` or ``"benchmark"`` (:exc:`ValueError`);
* in a prediction session, a ``default_confidence_threshold`` that is not a number,
  such as the string ``"0.5"`` (:exc:`TypeError`);
* a ``segment_size_s`` other than 3.0 on the 3.0 ``pb`` backend and on custom 3.0
  exports that fix it (:exc:`ValueError`).

Three more errors changed:

* The geo 3.0 ``tf`` backend raises :exc:`RuntimeError` at the load for a TensorFlow
  other than 2.18 or 2.19, before anything is downloaded.
* Numeric arguments such as ``speed``, the custom thresholds and the geo ``week``
  accept NumPy scalars such as ``np.float32``, which raised :exc:`TypeError`.
* The error of a failed run carries the type and message of the exception behind it,
  and names the pipeline process when the exception came from one, where it said only
  :errmsg:`Analysis was cancelled.`

**Consequence.** Code that caught the old exception, or matched the old message, misses
these errors.

**What to do.** Catch the types above. :ref:`The errors page <errors-failed-run>` shows
the shapes of a run error.

CSV times carry into the next minute
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The acoustic ``to_csv`` writes a time whose seconds round up to a
whole minute as the next minute, ``00:01:00.00`` where it wrote ``00:00:60.00``, and
doubles a double quote inside an input path or a label.

**Consequence.** Such cells differ from those of earlier exports.

**What to do.** Parse the times and read the file with a CSV parser
(:ref:`result-formats-csv`).

Label files are checked when they are read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** A label file of an official model whose number of lines differs from
the model's outputs makes the load raise :exc:`RuntimeError`. A repeated line is
replaced by the English label at that position, with a warning, where the English file
names another species there; otherwise the load raises :exc:`RuntimeError` as well.

**Consequence.** The 2.4 Polish labels (``lang="pl"``) load and predict, with
*Lichmera limbata* named in English; ``predict`` failed with them before.

**What to do.** Nothing (:ref:`species-lists-fallbacks`).

``BIRDNET_APP_DATA`` takes effect after the import
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** birdnet reads ``BIRDNET_APP_DATA`` whenever it needs a path in its
app data folder, and importing it no longer creates the folder.

**Consequence.** A value your code sets after ``import birdnet`` moves the cache, where
it was ignored.

**What to do.** Set the variable before the first load (:ref:`environment-app-data`).

``CustomTFLiteInfo`` reports ``input_samples``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** :class:`~birdnet.CustomTFLiteInfo` has the field
:attr:`~birdnet.CustomTFLiteInfo.input_samples`, the input length a classifier file
fixes, or ``None``.

**Consequence.** For a file that fixes its input length, the result of
:func:`~birdnet.inspect_custom_tflite` no longer compares equal to a
``CustomTFLiteInfo`` built without that field.

**What to do.** Compare the fields you need, or pass ``input_samples`` as well.

.. _upgrading-1-3:

birdnet 1.3.0 and 1.3.1
-----------------------

From 1.2.0; every change is in the changelog, under :ref:`1.3.0 <changelog-v1-3-0>` and
:ref:`1.3.1 <changelog-v1-3-1>`.

``sigmoid_sensitivity`` applies to models with an in-graph sigmoid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** In 1.3.0, ``sigmoid_sensitivity`` started to apply to models that
apply the sigmoid inside their graph: BirdNET 3.0, custom 3.0 classifiers and Raven
exports. A value other than 1.0 raised :exc:`ValueError` for them.

**Consequence.** With the default sensitivity their scores do not change.
``apply_softmax=True`` still raises for them.

**What to do.** Nothing, unless you want a sensitivity (:ref:`scores-sensitivity`).

Each CPU worker uses its share of the cores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** In 1.3.1, a worker of the ``onnx``, ``pt`` or ``pb`` backend on the
CPU runs as many threads as its share of the physical cores, where each worker ran one
per physical core.

**Consequence.** Runs are faster. The changelog records unchanged detections and scores
that moved by at most 1.5e-6.

**What to do.** Nothing (:ref:`backends-threads`).

Compressed audio is read front to back
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** In 1.3.1, the producer reads each file once, front to back, where it
opened the file again for every segment.

**Consequence.** WAV, FLAC and AIFF input is unchanged. MP3 segments move by at most
2e-8, and Ogg Vorbis and Opus segments now equal a decode of the whole file, so their
scores can differ from those of 1.3.0.

**What to do.** Analyze Ogg and Opus recordings you compare with one release.

Geo results hold float coordinates and honor ``half_precision``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** In 1.3.1, :attr:`~birdnet.GeoPredictionResult.latitude` and
:attr:`~birdnet.GeoPredictionResult.longitude` hold the coordinates as floats, rounded
to 32-bit precision, and ``half_precision=True`` returns float16 scores.

**Consequence.** ``predict(42.5, -76.45, week=4)`` reported 42 and -76 before; it now
reports 42.5 and -76.44999694824219. ``half_precision`` had no effect.

**What to do.** Nothing, unless your code relied on whole-number coordinates or on
float32 scores with ``half_precision=True``.

Loaded results keep their own data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** In 1.3.1, each result read with ``load`` owns its arrays.

**Consequence.** Before, loading a second result from ``.npz`` replaced the arrays of
every result loaded earlier in the same process.

**What to do.** Repeat comparisons that loaded several results in one process with an
earlier release.

.. _upgrading-1-2-0:

birdnet 1.2.0
-------------

From 1.1.1; every change is in the :ref:`changelog <changelog-v1-2-0>`.

2.4 Raven classifiers return the export's scores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** ``predict`` returns the scores of a Raven export
(``load_custom(.., "pb", .., is_raven=True)``) as the export computes them. For a 2.4
Raven export it applied a second sigmoid, which squashed every score into the range
from 0.5 to 0.73.

**Consequence.** Scores of a 2.4 Raven classifier change, to those that the same
classifier gives as a TFLite export. ``apply_softmax=True`` raises :exc:`ValueError`
for every Raven export.

**What to do.** Choose your thresholds for such a classifier again
(:ref:`scores-transfer`).

The 3.0 ``tf`` and ``pb`` backends take ``batch_size=1`` only
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** For the acoustic 3.0 ``tf`` and ``pb`` backends, official and
custom, a ``batch_size`` above 1 raises :exc:`ValueError` when the session is created:
:errmsg:`batch_size=… is not supported by the '…' backend of this model: its export
has a static batch dimension of ….`

**Consequence.** Such a batch crashed the worker before, or returned a single row with
a custom ``tf`` export.

**What to do.** Pass ``batch_size=1``, or use the ``onnx`` or ``pt`` backend for larger
batches. Workers still run in parallel.

Custom classifier files are read differently
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** Four things changed for custom classifiers:

* Custom 2.4 classifiers that current BirdNET-Analyzer releases export (Keras 3,
  TensorFlow 2.16 or newer) load. Before, they failed with :extmsg:`Failed to detect
  custom classifier type`, or an append classifier read the wrong tensor; such a
  classifier now returns other scores. Every other classifier that loaded before
  returns the same scores.
* A Raven export's ``labels/label_names.csv`` is read as rows of an id and a label, so
  its labels no longer carry the id column (:ref:`species-lists-raven`).
* ``classifier_type`` has no effect: birdnet reads the layout of a TFLite classifier
  from the file.
* ``encode`` on an append-mode custom 2.4 classifier returns the backbone's
  embeddings; it returned wrong values before.

**Consequence.** Species lists and thresholds keyed on the old Raven labels no longer
match, and embeddings of append-mode classifiers from earlier releases are wrong.

**What to do.** Build such lists again from the model's labels, and encode again.

``load_custom`` and ``inspect_custom_tflite`` start a process
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The validity check of :func:`~birdnet.load_custom` and
:func:`~birdnet.inspect_custom_tflite` runs in a process of its own, started with the
start method of the analyses.

**Consequence.** A script that calls :func:`~birdnet.inspect_custom_tflite`, or
:func:`~birdnet.load_custom` with its check, needs the main guard, on Linux too.

**What to do.** Put the calls under ``if __name__ == "__main__":``
(:ref:`processes-main-guard`).

.. _upgrading-1-1-0:

birdnet 1.1.0
-------------

From 1.0.0. The :ref:`changelog <changelog-v1-1-0>` marks this release as breaking and
lists every change.

TensorFlow is an optional extra
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** ``pip install birdnet`` installs ONNX Runtime and LiteRT, on the
platforms and Python versions that :ref:`the installation page
<installation-runtimes>` lists, but no TensorFlow.

**Consequence.** Without TensorFlow, the ``pb`` backend, the ``tf`` backend with its
default ``library="tflite"`` and Perch v2 raise :exc:`ValueError`:
:errmsg:`requires TensorFlow, which is not installed.`

**What to do.** Install the extra:

.. code-block:: bash

   pip install "birdnet[tf]"

Or stay without TensorFlow: run the 3.0 models on ``onnx`` or ``pt``, and the 2.4
models on ``tf`` with ``library="litert"`` where LiteRT is installed:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "2.4", "tf", library="litert")
     result = model.predict("soundscape.wav")
     print(result.n_inputs, "recording analyzed")

The 3.0 scores are no longer squashed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** The acoustic 3.0 exports apply the sigmoid in their graph, and 1.0.0
applied it a second time, which squashed every score into the range from 0.5 to 0.73.

**Consequence.** 3.0 scores of 1.0.0 cannot be compared with any later release, and
``apply_softmax=True`` raises :exc:`ValueError` for the 3.0 models.

**What to do.** Analyze again (:ref:`1.5.0 <upgrading-1-5-0>` replaced the model
itself as well), without ``apply_softmax`` for BirdNET 3.0.

Cached SavedModels download once more
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** A ``pb`` or Perch v2 download records the URL it came from, and a
folder without that record counts as stale.

**Consequence.** The first load of each such model after the upgrade downloads it
again.

**What to do.** Allow for the download, or fill the cache ahead of time
(:ref:`model-cache-fill`).

.. _upgrading-1-0-0:

birdnet 1.0.0
-------------

From the 0.2 releases; every change is in the :ref:`changelog <changelog-v1-0-0>`.

Processes start with ``spawn``, so scripts need the main guard
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** birdnet starts its processes with ``spawn`` by default, on every
platform. On Linux the 0.2 releases used ``fork``.

**Consequence.** Each process birdnet starts imports your main script. On Linux, a
script that calls birdnet at module level now fails with Python 3.13 or newer, as on
macOS and Windows; with Python 3.11 and 3.12 it runs its analysis again in each new
process (:ref:`processes-main-guard`).

**What to do.** Move the calls under ``if __name__ == "__main__":``. A script such as
this

.. code-block:: python

   import birdnet

   model = birdnet.load("acoustic", "3.0", "onnx")
   result = model.predict("soundscape.wav")
   print(result.n_inputs, "recording analyzed")

becomes:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     print(result.n_inputs, "recording analyzed")

``BIRDNET_START_METHOD=fork`` keeps ``fork`` where you need it
(:ref:`processes-start-method`).

The progress callback runs on a background thread
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** A ``progress_callback`` runs on a thread of birdnet's, with a copy of
the caller's context variables.

**Consequence.** A callback that updates a GUI calls the toolkit from another thread
than its own.

**What to do.** Hand each update to the GUI thread (:ref:`progress-threads`).

Acoustic results no longer hold corrupt rows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**What changed.** 1.0.0 fixed corrupt rows in acoustic prediction and encoding results,
which came from the way the result grew while it was filled, and an off-by-one in the
initial segment count (:pr:`50`).

**Consequence.** Results of 0.2 releases can hold such rows, so a new analysis of the
same recording can give other rows and scores.

**What to do.** Analyze again before you compare old results with new ones.

.. _upgrading-0-2:

Within the 0.2 releases
-----------------------

Code written for a 0.2 release also meets these changes. The changelog lists them under
the 0.2 releases, or not at all:

* **Library names.** 0.2.5 and 0.2.6 renamed ``library="tf"`` to ``"tflite"``; ``"tf"``
  raises :exc:`ValueError` with :errmsg:`Unsupported TensorFlow library: …`.
* **Class and function names.** 0.2.11 renamed many classes and functions, and the
  changelog gives no list. Import the public names from ``birdnet``
  (:ref:`api-public-and-internal`).
* **The input column.** The column that names the input of a row is called ``input``.
  Exports of an earlier release can call it ``file_path``.
* **Segment times.** Before 0.2.16, segment times in the exports could drift by up to
  0.05 s; 0.2.15 and 0.2.16 fixed it.
* **Scores.** 0.2.12 and 0.2.13 changed the sigmoid function, so scores of earlier
  releases can differ.
* **Defaults.** 0.2.4 set the default of ``half_precision`` to ``False``.

.. _upgrading-0-1:

Coming from 0.1
---------------

0.2.0 replaced the API of the 0.1 releases, and the changelog describes no migration:
classes such as ``ModelV2M4TFLite`` and functions such as
``predict_species_within_audio_file`` are gone. Start with
:doc:`/get-started/quickstart`.

:extmsg:`AttributeError: module 'birdnet' has no attribute 'load'` can mean that pip
installed an old release, which it can do on Python 3.10 and older
(:ref:`installation-python`).

.. _upgrading-carries-over:

What carries over
-----------------

* **Public names.** No release since 1.0.0 has removed a name from ``birdnet.__all__``
  (:ref:`api-changes-between-releases`).
* **The official BirdNET 2.4 model and the geo models.** The changelog records no new
  model files for them since 1.0.0, so thresholds and species lists chosen for them
  carry over. The 2.4 Polish labels are the exception (:ref:`1.4.0
  <upgrading-1-4-0>`).
* **BirdNET 3.0 from 1.5.0 on.** Its classes and labels are those of the final release.
  :ref:`1.5.1 <upgrading-1-5-1>` moved its scores slightly, with release 3.0.1 of the
  files, and changed its regional labels.
