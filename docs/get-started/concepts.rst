How birdnet works
=================

birdnet loads a model once and runs analyses with it. An acoustic model scores segments
of audio in processes that birdnet starts; the geo model, which predicts the species
expected at a location and week, runs in your own process. This page names the parts
that the rest of the documentation takes for granted, and each section links the page
with the details.

.. _concepts-models:

Models and versions
-------------------

birdnet runs three acoustic models and two versions of the geo model. Each model is a
class of its own:

.. list-table::
   :header-rows: 1

   * - Model
     - Loaded with
     - Class
   * - BirdNET 3.0
     - ``load("acoustic", "3.0", backend)``
     - :class:`~birdnet.AcousticModelV3_0`
   * - BirdNET 2.4
     - ``load("acoustic", "2.4", backend)``
     - :class:`~birdnet.AcousticModelV2_4`
   * - Perch v2
     - ``load_perch_v2()``
     - :class:`~birdnet.AcousticModelPerchV2`
   * - Geo model 3.0
     - ``load("geo", "3.0", backend)``
     - :class:`~birdnet.GeoModelV3_0`
   * - Geo model 2.4
     - ``load("geo", "2.4", backend)``
     - :class:`~birdnet.GeoModelV2_4`

An acoustic model scores audio for each of its classes: species, and other sounds such
as engines. The geo model scores each of its classes for a latitude, a longitude and a
week, or for the whole year. :doc:`/reference/models` gives the facts, releases and
licenses of each model.

:func:`~birdnet.load_custom` loads a model from your own files, such as a custom
classifier trained on BirdNET 2.4 or 3.0, into the class of that version, with the
labels you give it (:doc:`/guides/custom-classifiers`).

The model version, ``"3.0"`` in the call, is not the release of the library, such as
birdnet 1.6.0, and a release can bring new files under the same model version:
:ref:`birdnet 1.5.0 <changelog-v1-5-0>` replaced the preview of BirdNET 3.0 with its
final release, which has other classes and scores.

.. _concepts-backends:

Backends and precisions
-----------------------

A model comes as one or more files in different formats, each run by another runtime.
The third argument of :func:`~birdnet.load`, the backend, chooses one:

* ``"tf"``: a TFLite file, run by TensorFlow's TFLite interpreter or by LiteRT, as the
  keyword argument ``library`` (``"tflite"`` or ``"litert"``) chooses;
* ``"pb"``: a TensorFlow SavedModel, run by TensorFlow;
* ``"pt"``: a TorchScript file, run by PyTorch;
* ``"onnx"``: an ONNX file, run by ONNX Runtime.

The backend decides which runtime has to be installed, which devices an analysis can
use, and which batch sizes and segment lengths it accepts, but every backend of a model
version reads the same labels. An analysis runs on the CPU unless its ``device``
argument names a GPU. ``precision`` chooses among the files of one backend: ``"fp32"``,
the default, and on some combinations ``"fp16"`` or ``"int8"``.

The examples in this documentation use ``"onnx"``, whose runtime comes with the base
install wherever it has wheels (:ref:`installation-runtimes`).
:doc:`/get-started/choose-a-model` helps you choose, :doc:`/reference/support-matrix`
lists every combination with its limits, and :doc:`/reference/backends` describes each
backend and the ``device`` argument.

.. _concepts-load:

What ``load`` does
------------------

:func:`birdnet.load` checks every argument, and that the runtime of the backend is
installed, before anything is downloaded (:ref:`loading-check-order`). It then
downloads the files that are missing from birdnet's model cache, in the calling thread,
reads the labels in the language ``lang`` into ``species_list`` and returns the model.
Later calls for the same model, backend and precision read the cache.

The model object holds the path of the model, the labels and the choice of backend; a
runtime opens the model only when an analysis runs. In this script, ONNX Runtime has
not been imported yet when ``load`` returns:

.. code-block:: python

   import sys

   import birdnet

   model = birdnet.load("acoustic", "3.0", "onnx")
   print(type(model).__name__, model.get_version(), model.n_species)
   print(model.species_list[0])
   print("onnxruntime" in sys.modules)

.. code-block:: text

   AcousticModelV3_0 3.0 11725
   Abeillia abeillei_Emerald-chinned Hummingbird
   False

An acoustic model opens in the worker processes of an analysis
(`How an analysis runs`_), the geo model in your own process while its ``predict`` runs
or its session is open. A few cases load more into your process, such as
:func:`~birdnet.load_perch_v2`, which imports TensorFlow to check its version
(:ref:`processes-your-process`).

.. _concepts-analysis:

How an analysis runs
--------------------

An acoustic analysis runs in processes that birdnet starts, and your process collects
what they return:

.. raw:: html
   :file: ../_figures/concepts-analysis.html

``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` open a session for the
one call and stop all its processes before they return, also when they raise. The
producers (``n_producers``, 1 by default) write batches of up to ``batch_size``
segments into the ring buffer, and each worker (``n_workers``) runs the model on one
batch at a time (:ref:`pipeline-stages`).

Under ``spawn``, birdnet's default start method, each worker opens its own copy of the
model when it starts. ``predict_session`` and ``encode_session`` keep the processes for
any number of runs, so the start is paid once (:ref:`sessions-runs`). This design has
three consequences:

* **The main guard.** Under ``spawn`` every process that birdnet starts imports your
  main script again, so a script that runs an acoustic analysis puts the calls under
  ``if __name__ == "__main__":`` (:ref:`processes-main-guard`). The geo model starts no
  process: a script that loads it with :func:`~birdnet.load` and runs no acoustic
  analysis needs no guard.
* **Memory grows with the workers.** Each worker holds a runtime and its copy of the
  model, so memory limits the default number of workers
  (:ref:`performance-default-workers`).
* **Errors arrive as one exception.** When a producer or a worker fails, ``predict``
  raises a :exc:`RuntimeError` that names the cause where it is known and, in most
  cases, the session log (:ref:`errors-failed-run`).

:ref:`Processes and the main guard <processes-calls>` lists the calls that start
processes, :func:`~birdnet.load_custom` among them.

.. _concepts-segments:

Segments, scores and detections
-------------------------------

An acoustic model scores segments of a fixed length, cut from the recording one after
the other, at its own sample rate:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: sample-rate, segment

BirdNET 3.0 takes other segment lengths through ``segment_size_s`` on some backends
(:ref:`support-matrix-official-limits`), and ``overlap_duration_s`` lets consecutive
segments overlap. A segment that reaches past the end of the recording is padded with
silence, and the times in a result are seconds of the recording (:ref:`segments-times`).

For each segment, BirdNET 3.0 and 2.4 give one **score** per class by default, a value
between 0 and 1 from a sigmoid. Perch v2 gives a **logit**, the value before the
sigmoid, by default, and scores with ``apply_sigmoid=True``. A score ranks how strongly
a segment matches a class. It is not the probability that a detection is correct, and
another model gives the same sound other scores.

A **detection** is a class in a segment that passes three filters in the worker:

* its value reaches its threshold (``default_confidence_threshold`` or a value for that
  class in ``custom_confidence_thresholds``);
* the species list keeps it (``custom_species_list``);
* it is among the ``top_k`` best of the classes that pass.

:doc:`/guides/scores` shows :ref:`how the filters combine <scores-combine>` and what
the values mean for each model and option. The threshold of the geo model is
``min_confidence`` (:ref:`geo-threshold`).

.. _concepts-results:

Results
-------

An acoustic analysis returns one of four result classes:

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * -
     - Of files
     - Of arrays
   * - Prediction
     - :class:`~birdnet.AcousticFilePredictionResult`
     - :class:`~birdnet.AcousticDataPredictionResult`
   * - Encoding
     - :class:`~birdnet.AcousticFileEncodingResult`
     - :class:`~birdnet.AcousticDataEncodingResult`
   * - ``inputs``
     - the absolute paths of the files, sorted
     - the indices of the arrays, in the order given

A result holds NumPy arrays with one row per input and one entry per segment. A
prediction holds the class, the value and the mask of each of the ``top_k`` slots of a
segment in ``species_ids``, ``species_probs`` and ``species_masked``; the slots come in
no particular order, and a masked slot holds no detection (:ref:`results-arrays`). An
encoding holds one embedding per segment in ``embeddings``.

The export methods, such as
:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` and
:meth:`~birdnet.AcousticPredictionResultBase.to_csv`, flatten the arrays into a table
with one row per detection or per embedding, and
:meth:`~birdnet.AcousticPredictionResultBase.save` keeps the arrays in a ``.npz`` file.
``species_probs`` and the ``confidence`` column hold the values the run produced:
scores by default, logits by default for Perch v2, and logits or softmax values with
other options (:ref:`scores-per-model`).

The geo model returns a :class:`~birdnet.GeoPredictionResult`. :doc:`/guides/results`
shows how to read, export and save results, and :doc:`/reference/result-formats` gives
the exact schemas.

.. _concepts-files:

Files birdnet writes
--------------------

birdnet writes to two places of its own accord:

* **The model cache.** Downloads land in birdnet's app data folder, which
  ``BIRDNET_APP_DATA`` moves (:ref:`cache-location`).
* **Session logs.** Every acoustic session writes a log file while it is open and a
  copy when it is left, by default both named ``birdnet_session_*.log`` in the
  temporary folder that :func:`tempfile.gettempdir` names. birdnet deletes neither,
  and the error of a failed run usually names the first (:ref:`pipeline-session-logs`).

``show_stats="benchmark"`` also writes the statistics and the result of each run, and
the log of the open session, to a folder under ``acoustic-benchmarks`` in the app data
folder (:ref:`pipeline-benchmark-folder`). An analysis on a Mac's GPU, which is
experimental, converts the model for CoreML into the app data folder
(:ref:`mac-gpu-disk`). Apart from the benchmark folder, a result reaches a file only
through its export methods and ``save``.
