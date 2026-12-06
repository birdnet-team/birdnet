AcousticModelV2_4
=================

An :class:`~birdnet.AcousticModelV2_4` runs BirdNET 2.4 on audio.
``birdnet.load("acoustic", "2.4", backend)`` returns one for the ``tf`` and ``pb``
backends, and :func:`birdnet.load_custom` returns one for a custom classifier trained on
BirdNET 2.4. Its methods analyze audio files and arrays and return the best-scoring
classes or the embeddings of each segment.

.. currentmodule:: birdnet

.. _acoustic-model-v2-4-loaders:

Loaders and backends
--------------------

Each row is a call that returns an :class:`~birdnet.AcousticModelV2_4`. The columns
give the precisions it loads, the devices its workers accept, whether it computes
embeddings and whether the model applies the sigmoid itself.

.. bn-support-matrix::
   :kind: all
   :model-type: acoustic
   :version: 2.4
   :columns: function, backend, precisions, devices, embeddings, sigmoid

:doc:`/reference/support-matrix` adds the runtime and the limits of each row, and
:doc:`/reference/api/loading` gives the arguments of both loaders.

.. _acoustic-model-v2-4-differences:

Differences from BirdNET 3.0 and Perch v2
-----------------------------------------

Three things set this class apart from the other two acoustic models.
:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults of their
analysis methods.

* **birdnet applies the sigmoid.** The model outputs logits, which the analysis turns
  into scores with birdnet's sigmoid. ``apply_sigmoid=False`` returns the logits, and
  the thresholds then compare logits; ``apply_softmax=True``, which needs
  ``apply_sigmoid=False``, returns a softmax of them instead. BirdNET 3.0 applies the
  sigmoid in its graph, and Perch v2 returns logits by default.
  :ref:`The scores guide <scores-per-model>` compares the three models.
* **An int8 file.** Besides the ``"fp32"`` and ``"fp16"`` files, the ``tf`` backend
  loads the model from an ``"int8"`` file, a precision no other acoustic model offers
  (:ref:`support-matrix-precisions`). A custom TFLite classifier in ``"fp16"`` or
  ``"int8"`` is read in the tensor layout of the official files, without an inspection
  (:ref:`support-matrix-custom-limits`).
* **Raven exports by default.** For the ``pb`` backend, :func:`~birdnet.load_custom`
  loads a Raven export of a custom classifier unless you pass ``is_raven=False``; for
  BirdNET 3.0 the default is ``False``. A Raven export applies the sigmoid in its graph,
  so its values are scores also with ``apply_sigmoid=False``, and
  ``apply_softmax=True`` raises :exc:`ValueError`. It has no embeddings: ``encode``,
  ``encode_arrays`` and ``encode_session`` raise :exc:`ValueError` with
  :errmsg:`loaded backend does not support embeddings`
  (:ref:`custom-classifiers-raven`). A copy of the official 2.4 SavedModel therefore
  needs ``is_raven=False``: with the default it loads without an error, and its results
  hold logits where scores belong (:ref:`custom-classifiers-official-files`).

Model facts
-----------

The classmethods return these values without an instance and without a download:

.. bn-model-facts::
   :models: AcousticModelV2_4

A result of the model records ``"2.4"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version` and the precision of the
loaded file, ``"fp32"``, ``"fp16"`` or ``"int8"``, as its
:attr:`~birdnet.AcousticPredictionResultBase.model_precision`. The labels of the
official model in :attr:`~birdnet.AcousticModelV2_4.species_list` are in the ``lang``
passed to :func:`~birdnet.load`, one of :data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4`
(:ref:`species-lists-languages`). The
:ref:`BirdNET 2.4 section of the models reference <models-birdnet-2-4>` describes the
model itself.

Members
-------

The entries below follow the order of the source, in four groups:

* the classmethods, from :meth:`~birdnet.AcousticModelV2_4.get_version` to
  :meth:`~birdnet.AcousticModelV2_4.get_n_classes`, which give the values above;
* :meth:`~birdnet.AcousticModelV2_4.encode_session` and
  :meth:`~birdnet.AcousticModelV2_4.predict_session`, which create a session that keeps
  its processes running for many analyses (:doc:`/reference/api/sessions`);
* :meth:`~birdnet.AcousticModelV2_4.encode`,
  :meth:`~birdnet.AcousticModelV2_4.encode_arrays`,
  :meth:`~birdnet.AcousticModelV2_4.predict` and
  :meth:`~birdnet.AcousticModelV2_4.predict_arrays`, which run one analysis each and
  return a result (:doc:`/reference/api/results`);
* the properties of an instance: :attr:`~birdnet.AcousticModelV2_4.is_custom_model`,
  :attr:`~birdnet.AcousticModelV2_4.model_path`,
  :attr:`~birdnet.AcousticModelV2_4.n_species` and
  :attr:`~birdnet.AcousticModelV2_4.species_list`.

Every analysis runs the model in worker processes, never in your process.
:ref:`Processes and the main guard <processes-calls>` says which calls start them and
why a script that makes these calls needs the main guard. The guides show the tasks:
:doc:`/guides/analyze-recordings`, :doc:`/guides/audio-arrays`,
:doc:`/guides/embeddings` and :doc:`/apps/sessions`.

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelV2_4
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
