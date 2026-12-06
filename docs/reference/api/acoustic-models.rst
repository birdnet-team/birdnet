Acoustic models
===============

birdnet runs each acoustic model through a class of its own:
:class:`~birdnet.AcousticModelV3_0` for BirdNET 3.0, :class:`~birdnet.AcousticModelV2_4`
for BirdNET 2.4 and :class:`~birdnet.AcousticModelPerchV2` for Perch v2. Your code gets
an instance from :func:`~birdnet.load`, :func:`~birdnet.load_custom` or
:func:`~birdnet.load_perch_v2`; the constructor of each class is internal. This page
says what the three classes share and where they differ; the page of each class
documents its members.

.. currentmodule:: birdnet

.. _acoustic-models-classes:

The three classes
-----------------

BirdNET 3.0
^^^^^^^^^^^

:class:`~birdnet.AcousticModelV3_0` is what :func:`~birdnet.load` returns for
``"acoustic"`` and ``"3.0"``, on the ``tf``, ``pb``, ``pt`` and ``onnx`` backends.
:func:`~birdnet.load_custom` returns it for a custom classifier built on BirdNET 3.0,
also when ``version="auto"`` reads that version from a TFLite file.

BirdNET 3.0 applies the sigmoid inside its graph, and birdnet treats every model of
this class that way, custom classifiers included (:ref:`scores-per-model`). Only this
class takes ``segment_size_s``, the length of the segments.
:doc:`The AcousticModelV3_0 page </reference/api/acoustic-model-v3-0>` documents its
members and :ref:`what sets it apart <acoustic-model-v3-0-differences>`.

BirdNET 2.4
^^^^^^^^^^^

:class:`~birdnet.AcousticModelV2_4` is what :func:`~birdnet.load` returns for
``"acoustic"`` and ``"2.4"``, on the ``tf`` and ``pb`` backends, and what
:func:`~birdnet.load_custom` returns for a custom classifier built on BirdNET 2.4.

The model outputs logits, which birdnet's sigmoid turns into scores; a Raven export of
a custom classifier applies the sigmoid itself.
:doc:`The AcousticModelV2_4 page </reference/api/acoustic-model-v2-4>` documents its
members and :ref:`what sets it apart <acoustic-model-v2-4-differences>`.

Perch v2
^^^^^^^^

:class:`~birdnet.AcousticModelPerchV2` runs Google's Perch v2, and only
:func:`~birdnet.load_perch_v2` returns it. Its ``predict`` methods return logits by
default, and its segments are 5 s long.
:doc:`The AcousticModelPerchV2 page </reference/api/acoustic-model-perch-v2>`
documents its members and
:ref:`what sets it apart <acoustic-model-perch-v2-differences>`.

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

**One call, one analysis.** ``predict``, ``predict_arrays``, ``encode`` and
``encode_arrays`` start the processes of a session, analyze the input and stop the
processes before they return, also when they raise.

**One session, many runs.** ``predict_session`` and ``encode_session`` return a session
that is not started yet (:doc:`/reference/api/sessions`). Entering its ``with`` block
starts the processes, and inside the block ``run`` analyzes files and ``run_arrays``
arrays, one call after another. After a run that failed or was cancelled, or after
``cancel`` or ``end``, leave the block and enter it again before the next run
(:ref:`sessions-recover`).

Under birdnet's default start method each of these processes imports your main script
again, so a script runs an analysis under ``if __name__ == "__main__":``
(:ref:`processes-calls`).

:doc:`/guides/analyze-recordings`, :doc:`/guides/audio-arrays`,
:doc:`/guides/embeddings` and :doc:`/apps/sessions` show the methods in use.

.. _acoustic-models-parameters:

Parameters
----------

The six methods share most of their parameters. The table gives each parameter with the
methods that take it, its meaning in brief and the section that states its rules; the
entry of each method on the page of its class describes it in full. "The ``predict``
methods" are ``predict``, ``predict_arrays`` and ``predict_session``, "the session
methods" ``predict_session`` and ``encode_session``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 24 17 41 18

   * - Parameter
     - Methods
     - Meaning
     - Rules
   * - ``inp``
     - ``predict``, ``predict_arrays``, ``encode``, ``encode_arrays``
     - The audio: files and folders, or ``(audio, sample_rate)`` tuples for the
       ``_arrays`` methods.
     - :ref:`files <analyze-recordings-inputs>`, :ref:`arrays <audio-arrays-pass>`
   * - ``segment_size_s``
     - All six, of :class:`~birdnet.AcousticModelV3_0` only
     - Length of the segments in seconds.
     - :ref:`segment length <segments-length>`
   * - ``overlap_duration_s``
     - All six
     - Overlap of consecutive segments in seconds.
     - :ref:`overlap <segments-overlap>`
   * - ``speed``
     - All six
     - Factor by which the recording is sped up before the analysis.
     - :ref:`speed <segments-speed>`
   * - ``bandpass_fmin``
     - All six
     - Lower edge in Hz of a band-pass filter applied to every segment.
     - :ref:`band-pass filter <segments-bandpass>`
   * - ``bandpass_fmax``
     - All six
     - Upper edge in Hz of that filter.
     - :ref:`band-pass filter <segments-bandpass>`
   * - ``top_k``
     - The ``predict`` methods
     - Number of classes kept per segment; ``None`` keeps all.
     - :ref:`classes per segment <scores-top-k>`
   * - ``apply_sigmoid``
     - The ``predict`` methods
     - Turn logits into scores with a sigmoid.
     - :ref:`values per model <scores-per-model>`
   * - ``apply_softmax``
     - The ``predict`` methods
     - Turn the logits of each segment into a softmax across all classes.
     - :ref:`softmax <scores-softmax>`
   * - ``sigmoid_sensitivity``
     - The ``predict`` methods
     - Shift each logit before the sigmoid, to raise or lower the scores.
     - :ref:`sensitivity <scores-sensitivity>`
   * - ``default_confidence_threshold``
     - The ``predict`` methods
     - Lowest value a class needs in a segment to be kept.
     - :ref:`thresholds <scores-thresholds>`
   * - ``custom_confidence_thresholds``
     - The ``predict`` methods
     - Thresholds for single classes, by label.
     - :ref:`thresholds <scores-thresholds>`
   * - ``custom_species_list``
     - The ``predict`` methods
     - Classes to keep in the result, the others masked.
     - :ref:`species filter <species-lists-filter>`
   * - ``half_precision``
     - All six
     - Cast the model's outputs to float16 after inference.
     - :ref:`precisions <support-matrix-precisions>`
   * - ``max_audio_duration_min``
     - All six
     - Longest single input, in minutes, that the segment indices are sized for.
     - :ref:`long recordings <analyze-recordings-long>`
   * - ``n_producers``
     - All six
     - Number of producer processes, which read the inputs and cut them into segments.
     - :ref:`producers and workers <performance-producers>`
   * - ``n_workers``
     - All six
     - Number of worker processes, each with its own copy of the model.
     - :ref:`worker count <performance-default-workers>`
   * - ``batch_size``
     - All six
     - Number of segments per batch; a worker runs one batch at a time.
     - :ref:`batches <backends-batches>`
   * - ``prefetch_ratio``
     - All six
     - Batches per worker that the producers may prepare ahead.
     - :ref:`producers and workers <performance-producers>`
   * - ``device``
     - All six
     - Where each worker runs the model.
     - :ref:`device argument <backends-device>`
   * - ``show_stats``
     - All six
     - What birdnet reports about each run.
     - :ref:`progress updates <progress-turn-on>`
   * - ``progress_callback``
     - All six
     - Function called with the progress of a run.
     - :ref:`progress updates <progress-turn-on>`
   * - ``on_file_complete``
     - ``predict``, ``encode`` and the session methods
     - Function called with the result of each file as soon as it is processed.
     - :ref:`per-file results <per-file-results-receive>`
   * - ``max_n_files``
     - The session methods
     - Most files one ``run`` takes; the other four methods size it to their inputs.
     - :ref:`files per run <sessions-max-n-files>`

``inp``, the input of the four methods that take one, is positional-only, and every
other parameter is keyword-only. No method takes extra keyword arguments, so Python
raises :exc:`TypeError` before anything starts for:

* ``model.predict(inp="soundscape.wav")``;
* a second positional argument;
* a parameter the method does not list, such as ``segment_size_s`` on an
  :class:`~birdnet.AcousticModelV2_4`:
  :extmsg:`got an unexpected keyword argument 'segment_size_s'`.

.. _acoustic-models-defaults:

Defaults that differ
^^^^^^^^^^^^^^^^^^^^

Within a class, all six methods give a parameter the same default. Between the classes,
only the defaults in this table differ; a dash marks a class without the parameter:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :differing:

``batch_size``
   ``None``, the default of BirdNET 3.0, means 1, or
   :bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a Mac's
   GPU (:ref:`backends-batches`). The largest batch each export takes is in
   :ref:`support-matrix-official-limits`.

   .. versionchanged:: next
      The BirdNET 3.0 methods default to ``batch_size=None``.

``apply_sigmoid`` and ``sigmoid_sensitivity``
   Perch v2 returns logits by default, so its ``default_confidence_threshold`` of 0.1,
   the same number as in the other two classes, is a logit there: a score of about
   0.525. Its ``sigmoid_sensitivity=None`` means 1.0. On BirdNET 3.0, which applies the
   sigmoid inside its graph, ``apply_sigmoid=True`` at a sensitivity of 1.0 returns the
   model's scores unchanged (:ref:`scores-per-model`).

``segment_size_s``
   BirdNET 3.0 takes lengths other than 3 s on some backends; the Segment column of
   :ref:`support-matrix-official-limits` names them. BirdNET 2.4 and Perch v2 analyze
   segments of a fixed length.

.. _acoustic-models-facts:

Facts and properties
--------------------

Eight ``get_*`` classmethods state the facts of each official model without an
instance, so code can read them before anything is downloaded, for example to fill a
menu. The models reference gives their values for the three models and says what each
means (:ref:`models-facts`), and the page of each class repeats its own. A loaded model
has four public properties, the same in the three classes: ``species_list``,
``n_species``, ``model_path`` and ``is_custom_model`` (:ref:`models-in-code`).

.. _acoustic-models-any-class:

Code for all three classes
--------------------------

The three classes share no public base class. A function that accepts any acoustic
model takes the union of the three, and passes only parameters that all three take:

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

It prints the class, the segment length and the overlap in seconds, and the number of
detections:

.. code-block:: text

   AcousticModelV3_0 3.0 1.5
   171 detections

* ``apply_sigmoid=True`` is the default of the two BirdNET classes and changes nothing
  there.
* mypy checks each call in ``analyze`` against all three classes, so it reports a
  ``segment_size_s`` there as an unexpected keyword argument for
  :class:`~birdnet.AcousticModelV2_4` and :class:`~birdnet.AcousticModelPerchV2`. Pass
  it in a branch under ``isinstance(model, birdnet.AcousticModelV3_0)``.
* The three classes return the same result classes, so code that reads a result needs
  no union. A result's :attr:`~birdnet.AcousticPredictionResultBase.model_version`
  tells the models apart: ``"3.0"``, ``"2.4"`` or ``"v2"``.
