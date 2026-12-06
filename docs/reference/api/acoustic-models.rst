Acoustic models
===============

birdnet runs each acoustic model through a class of its own. This page says what the
three classes share and where their defaults differ; the page of each class documents
its members.

.. currentmodule:: birdnet

.. _acoustic-models-classes:

The three classes
-----------------

* :class:`~birdnet.AcousticModelV3_0`, BirdNET 3.0, from :func:`~birdnet.load` and
  :func:`~birdnet.load_custom` (:ref:`what sets it apart
  <acoustic-model-v3-0-differences>`);
* :class:`~birdnet.AcousticModelV2_4`, BirdNET 2.4, from :func:`~birdnet.load` and
  :func:`~birdnet.load_custom` (:ref:`what sets it apart
  <acoustic-model-v2-4-differences>`);
* :class:`~birdnet.AcousticModelPerchV2`, Perch v2, from :func:`~birdnet.load_perch_v2`
  only (:ref:`what sets it apart <acoustic-model-perch-v2-differences>`).

.. _acoustic-models-methods:

Analysis methods
----------------

The three classes have the same six analysis methods. The ``predict`` methods return
the best-scoring classes of each segment, the ``encode`` methods one embedding per
segment:

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Method
     - Input
     - Returns
   * - ``predict``
     - audio files and folders
     - :class:`~birdnet.AcousticFilePredictionResult`
   * - ``predict_arrays``
     - audio arrays in memory
     - :class:`~birdnet.AcousticDataPredictionResult`
   * - ``predict_session``
     - none; ``run`` takes files, ``run_arrays`` arrays
     - :class:`~birdnet.AcousticPredictionSession`
   * - ``encode``
     - audio files and folders
     - :class:`~birdnet.AcousticFileEncodingResult`
   * - ``encode_arrays``
     - audio arrays in memory
     - :class:`~birdnet.AcousticDataEncodingResult`
   * - ``encode_session``
     - none; ``run`` takes files, ``run_arrays`` arrays
     - :class:`~birdnet.AcousticEncodingSession`

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the result classes of this table, in place of their base classes.

The four methods that return a result start the processes of an analysis and stop them
before they return. A session keeps them running for many runs
(:doc:`/reference/api/sessions`). In a script, call them under
``if __name__ == "__main__":`` (:ref:`processes-calls`).

.. _acoustic-models-parameters:

Parameters
----------

The six methods share most of their parameters; the entry of each method describes
them. This table gives the methods that take each parameter and the section with its
rules. "The ``predict`` methods" are ``predict``, ``predict_arrays`` and
``predict_session``, "the session methods" ``predict_session`` and ``encode_session``.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Methods
     - Rules
   * - ``inp``
     - All but the session methods
     - :ref:`files <analyze-recordings-inputs>`, :ref:`arrays <audio-arrays-pass>`
   * - ``segment_size_s``
     - All six, of :class:`~birdnet.AcousticModelV3_0` only
     - :ref:`segment length <segments-length>`
   * - ``overlap_duration_s``
     - All six
     - :ref:`overlap <segments-overlap>`
   * - ``speed``
     - All six
     - :ref:`speed <segments-speed>`
   * - ``bandpass_fmin``, ``bandpass_fmax``
     - All six
     - :ref:`band-pass filter <segments-bandpass>`
   * - ``top_k``
     - The ``predict`` methods
     - :ref:`classes per segment <scores-top-k>`
   * - ``apply_sigmoid``
     - The ``predict`` methods
     - :ref:`values per model <scores-per-model>`
   * - ``apply_softmax``
     - The ``predict`` methods
     - :ref:`softmax <scores-softmax>`
   * - ``sigmoid_sensitivity``
     - The ``predict`` methods
     - :ref:`sensitivity <scores-sensitivity>`
   * - ``default_confidence_threshold``, ``custom_confidence_thresholds``
     - The ``predict`` methods
     - :ref:`thresholds <scores-thresholds>`
   * - ``custom_species_list``
     - The ``predict`` methods
     - :ref:`species filter <species-lists-filter>`
   * - ``half_precision``
     - All six
     - :ref:`precisions <support-matrix-precisions>`
   * - ``max_audio_duration_min``
     - All six
     - :ref:`long recordings <analyze-recordings-long>`
   * - ``n_producers``, ``prefetch_ratio``
     - All six
     - :ref:`producers and workers <performance-producers>`
   * - ``n_workers``
     - All six
     - :ref:`worker count <performance-default-workers>`
   * - ``batch_size``
     - All six
     - :ref:`batches <backends-batches>`
   * - ``device``
     - All six
     - :ref:`device argument <backends-device>`
   * - ``show_stats``, ``progress_callback``
     - All six
     - :ref:`progress updates <progress-turn-on>`
   * - ``on_file_complete``
     - ``predict``, ``encode`` and the session methods
     - :ref:`per-file results <per-file-results-receive>`
   * - ``max_n_files``
     - The session methods
     - :ref:`files per run <sessions-max-n-files>`

``inp`` is positional-only, every other parameter keyword-only, and a parameter the
method does not list raises :exc:`TypeError`.

.. _acoustic-models-defaults:

Defaults that differ
^^^^^^^^^^^^^^^^^^^^

Between the classes, only these defaults differ; a dash marks a class without the
parameter:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :differing:

.. versionchanged:: next
   The BirdNET 3.0 methods default to ``batch_size=None``.

Perch v2 returns logits by default, so its ``default_confidence_threshold`` is a logit
(:ref:`scores-per-model`).

.. _acoustic-models-facts:

Facts and properties
--------------------

Eight ``get_*`` classmethods state the facts of each official model without an
instance or a download (:ref:`models-facts`). A loaded model has four properties:
``species_list``, ``n_species``, ``model_path`` and ``is_custom_model``
(:ref:`models-in-code`).

.. _acoustic-models-any-class:

Code for all three classes
--------------------------

The three classes share no public base class. A function that accepts any acoustic
model takes their union and passes only parameters that all three take:

.. code-block:: python

   import birdnet

   AcousticModel = (
     birdnet.AcousticModelV3_0 | birdnet.AcousticModelV2_4 | birdnet.AcousticModelPerchV2
   )


   def analyze(model: AcousticModel, path: str) -> birdnet.AcousticFilePredictionResult:
     # Half a segment: 1.5 s for the BirdNET models, 2.5 s for Perch v2.
     overlap_s = model.get_segment_size_s() / 2
     # Perch v2 returns logits by default; True makes every official model return scores.
     return model.predict(path, overlap_duration_s=overlap_s, apply_sigmoid=True)


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = analyze(model, "soundscape.wav")
     print(type(model).__name__, result.segment_duration_s, result.overlap_duration_s)
     print(len(result.to_dataframe()), "detections")

.. code-block:: text

   AcousticModelV3_0 3.0 1.5
   171 detections

mypy reports a ``segment_size_s`` in such a function as an unexpected keyword argument:
pass it in a branch under ``isinstance(model, birdnet.AcousticModelV3_0)``. The result
classes are the same for all three, and a result's
:attr:`~birdnet.AcousticPredictionResultBase.model_version` tells the models apart.
