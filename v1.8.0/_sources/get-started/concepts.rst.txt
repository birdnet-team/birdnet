How birdnet works
=================

birdnet loads a model once and runs analyses with it. An acoustic model scores segments
of audio in processes that birdnet starts; the geo model, which predicts the species
expected at a location and week, runs in your own process.

.. _concepts-models:

Models and versions
-------------------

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
   * - Geo model 4.0
     - ``load("geo", "4.0", backend)``
     - :class:`~birdnet.GeoModelV4_0`
   * - Geo model 3.0
     - ``load("geo", "3.0", backend)``
     - :class:`~birdnet.GeoModelV3_0`
   * - Geo model 2.4
     - ``load("geo", "2.4", backend)``
     - :class:`~birdnet.GeoModelV2_4`

:func:`~birdnet.load_custom` loads a model from your own files, such as a custom
classifier, into the class of its version (:doc:`/guides/custom-classifiers`).
:doc:`/reference/models` gives the facts, releases and licenses of each model.

.. _concepts-backends:

Backends and precisions
-----------------------

A model comes as files in different formats, each run by another runtime. The backend
argument of :func:`~birdnet.load` chooses one:

* ``"tf"``: a TFLite file, run by TensorFlow or by LiteRT (``library``);
* ``"pb"``: a TensorFlow SavedModel;
* ``"pt"``: a TorchScript file, run by PyTorch;
* ``"onnx"``: an ONNX file, run by ONNX Runtime.

The backend decides which runtime has to be installed, which devices an analysis can
use, and which batch sizes and segment lengths it accepts. ``precision`` chooses among
the files of one backend. :doc:`/get-started/choose-a-model` helps you choose, and
:doc:`/reference/support-matrix` lists every combination.

.. _concepts-load:

What ``load`` does
------------------

:func:`birdnet.load` checks its arguments, downloads the files that are missing from
the model cache, reads the labels in the language ``lang`` and returns the model. The
runtime opens the model only when an analysis runs.

.. _concepts-analysis:

How an analysis runs
--------------------

An acoustic analysis runs in processes that birdnet starts, and your process collects
what they return:

.. raw:: html
   :file: ../_figures/concepts-analysis.html

``predict`` and ``encode`` start the processes and stop them before they return;
``predict_session`` and ``encode_session`` keep them for any number of runs
(:doc:`/apps/sessions`). Three things follow:

* **The main guard.** Every process imports your main script again, so the calls go
  under ``if __name__ == "__main__":`` (:ref:`processes-main-guard`). The geo model
  starts no process and needs no guard.
* **Memory grows with the workers.** Each worker holds a runtime and its copy of the
  model (:ref:`performance-default-workers`).
* **Errors arrive as one exception.** When a process fails, the call raises a
  :exc:`RuntimeError` (:ref:`errors-failed-run`).

.. _concepts-segments:

Segments, scores and detections
-------------------------------

An acoustic model scores a recording in segments of one length, cut one after the
other:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: sample-rate, segment

For each segment, BirdNET 3.0 and 2.4 give one **score** per class, a value between 0
and 1. It ranks how strongly a segment matches a class and is not the probability that
a detection is correct. Perch v2 gives a **logit** by default.

A **detection** is a class in a segment whose score reaches the threshold, that the
species list keeps, and that is among the ``top_k`` best (:doc:`/guides/scores`,
:doc:`/guides/segments`).

.. _concepts-results:

Results
-------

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

A result holds NumPy arrays with one row per input and one entry per segment. Its
export methods, such as :meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` and
:meth:`~birdnet.AcousticPredictionResultBase.to_csv`, flatten them into one row per
detection or embedding. The geo model returns a :class:`~birdnet.GeoPredictionResult`
(:doc:`/guides/results`).

.. _concepts-files:

Files birdnet writes
--------------------

* **The model cache.** Downloads land in birdnet's app data folder, which
  ``BIRDNET_APP_DATA`` moves (:ref:`cache-location`).
* **Session logs.** Every acoustic session writes ``birdnet_session_*.log`` into the
  system's temporary folder (:ref:`pipeline-session-logs`).
