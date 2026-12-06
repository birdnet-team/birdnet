AcousticModelV3_0
=================

An :class:`~birdnet.AcousticModelV3_0` runs BirdNET 3.0 on audio, from
``birdnet.load("acoustic", "3.0", backend)`` or, for a custom classifier trained on
BirdNET 3.0, from :func:`birdnet.load_custom`.

.. currentmodule:: birdnet

.. _acoustic-model-v3-0-loaders:

Loaders and backends
--------------------

The official model on each backend of :func:`~birdnet.load`:

.. bn-support-matrix::
   :model-type: acoustic
   :version: 3.0
   :columns: backend, precisions, batch, segment, devices

The custom classifiers that :func:`~birdnet.load_custom` loads into this class:

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :version: 3.0
   :columns: backend, precisions, batch, segment, embeddings, devices

.. _acoustic-model-v3-0-differences:

Differences from BirdNET 2.4 and Perch v2
-----------------------------------------

:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults.

* **The sigmoid is in the model.** Results hold scores, and the thresholds are scores
  too, unless a custom classifier outputs logits; ``apply_softmax=True`` raises
  :exc:`ValueError` (:ref:`scores-per-model`).
* **A segment length of your choice.** ``segment_size_s``, 3.0 s by default, takes other
  lengths where the Segment columns say so. A length too short for the model fails the
  run (:ref:`known-limitations-short-segments`). A result records the length in
  :attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s`
  (:ref:`segments-length`).
* **A batch size that depends on the device.** ``batch_size=None`` means 1, or
  :bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a Mac's
  GPU (:ref:`backends-batches`).

  .. versionchanged:: next
     ``batch_size`` defaults to ``None``.

* **A Mac's GPU.** :bdg-warning:`experimental` On a Mac with Apple silicon,
  ``device="GPU"`` runs the official ``onnx`` model in ``fp32`` through CoreML
  (:doc:`/deployment/mac-gpu`).

  .. versionadded:: next

Model facts
-----------

The classmethods return these values without an instance or a download:

.. bn-model-facts::
   :models: AcousticModelV3_0

A result records ``"3.0"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version`. The labels are in the
``lang`` passed to :func:`~birdnet.load` (:ref:`species-lists-languages`), and
:ref:`the models reference <models-birdnet-3-0>` describes the model.

Members
-------

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelV3_0
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
