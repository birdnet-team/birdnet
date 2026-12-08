AcousticModelPerchV2
====================

An :class:`~birdnet.AcousticModelPerchV2` runs Perch v2, an acoustic model by Google,
from :func:`~birdnet.load_perch_v2`. Its methods work as those of the BirdNET classes,
but its ``predict`` methods return logits by default.

.. currentmodule:: birdnet

Loader and backend
------------------

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices, batch, sigmoid

.. _acoustic-model-perch-v2-differences:

Differences from the BirdNET models
-----------------------------------

:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults, and
:doc:`/guides/perch` shows the model in use.

* **Logits by default.** ``species_probs``, the ``confidence`` column and the default
  threshold of 0.1 are logits; pass ``apply_sigmoid=True`` for scores
  (:ref:`scores-per-model`).
* **Segments of 5 s.** There is no ``segment_size_s``, and ``overlap_duration_s`` must
  be below 5 s.
* **Two exports.** The ``device`` of :func:`~birdnet.load_perch_v2` picks the CPU or
  the GPU export, and nothing compares it with the ``device`` of an analysis: pass a
  matching one (:ref:`backends-device-geo-perch`).
* **Labels without a language.** The labels hold scientific names and FSD50K sound
  class names such as ``Dog`` (:ref:`perch-labels`).
* **No custom classifiers.** :func:`~birdnet.load_custom` does not return this class.

Model facts
-----------

The classmethods return these values without downloading or loading the model:

.. bn-model-facts::
   :models: AcousticModelPerchV2

A result records ``"v2"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version`, and
:doc:`the models reference </reference/models>` describes the model.

Members
-------

.. versionchanged:: 1.7.0
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelPerchV2
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
