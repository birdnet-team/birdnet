AcousticModelV2_4
=================

An :class:`~birdnet.AcousticModelV2_4` runs BirdNET 2.4 on audio, from
``birdnet.load("acoustic", "2.4", backend)`` or, for a custom classifier trained on
BirdNET 2.4, from :func:`birdnet.load_custom`.

.. currentmodule:: birdnet

.. _acoustic-model-v2-4-loaders:

Loaders and backends
--------------------

Each row is a call that returns an :class:`~birdnet.AcousticModelV2_4`:

.. bn-support-matrix::
   :kind: all
   :model-type: acoustic
   :version: 2.4
   :columns: function, backend, precisions, devices, embeddings, sigmoid

.. _acoustic-model-v2-4-differences:

Differences from BirdNET 3.0 and Perch v2
-----------------------------------------

:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults.

* **birdnet applies the sigmoid.** The model outputs logits, which the analysis turns
  into scores. ``apply_sigmoid=False`` returns the logits, and ``apply_softmax=True``
  with it a softmax of them (:ref:`scores-per-model`).
* **An int8 file.** The ``tf`` backend also loads an ``"int8"`` file, which no other
  acoustic model offers (:ref:`support-matrix-precisions`).
* **Raven exports by default.** For the ``pb`` backend, :func:`~birdnet.load_custom`
  loads a Raven export unless you pass ``is_raven=False``
  (:ref:`custom-classifiers-raven`). A copy of the official 2.4 SavedModel therefore
  needs ``is_raven=False``: with the default its results hold logits where scores
  belong (:ref:`custom-classifiers-official-files`).

Model facts
-----------

The classmethods return these values without an instance or a download:

.. bn-model-facts::
   :models: AcousticModelV2_4

A result records ``"2.4"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version`. The labels are in the
``lang`` passed to :func:`~birdnet.load` (:ref:`species-lists-languages`), and
:ref:`the models reference <models-birdnet-2-4>` describes the model.

Members
-------

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelV2_4
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
