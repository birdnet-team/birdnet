AcousticModelV3_0
=================

An :class:`~birdnet.AcousticModelV3_0` runs BirdNET 3.0 on audio.
``birdnet.load("acoustic", "3.0", backend)`` returns one for the ``tf``, ``pb``, ``pt``
and ``onnx`` backends, and :func:`birdnet.load_custom` returns one for a custom
classifier trained on BirdNET 3.0. Its methods analyze audio files and arrays and return
the best-scoring classes or the embeddings of each segment.

.. currentmodule:: birdnet

.. _acoustic-model-v3-0-loaders:

Loaders and backends
--------------------

For each backend of :func:`~birdnet.load`, the table gives the precisions of the
official model, the largest ``batch_size`` and the segment lengths its export takes,
and the devices its workers accept:

.. bn-support-matrix::
   :model-type: acoustic
   :version: 3.0
   :columns: backend, precisions, batch, segment, devices

:func:`~birdnet.load_custom` returns this class for a custom classifier trained on
BirdNET 3.0, also with ``version="auto"`` when the TFLite file it inspects is a 3.0
classifier. Not every custom export computes embeddings:

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :version: 3.0
   :columns: backend, precisions, batch, segment, embeddings, devices

:doc:`/reference/support-matrix` adds the runtime of each row and explains the cells
that depend on the file; :doc:`/reference/api/loading` gives the arguments of both
loaders.

.. _acoustic-model-v3-0-differences:

Differences from BirdNET 2.4 and Perch v2
-----------------------------------------

Four things set this class apart from the other two acoustic models.
:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults of their
analysis methods.

* **The sigmoid is in the model.** Every BirdNET 3.0 export applies the sigmoid inside
  its graph, and birdnet expects the same of a custom classifier trained on BirdNET 3.0
  without checking it. A prediction result therefore holds scores between 0 and 1, and
  the thresholds are scores too, unless a custom classifier outputs logits.
  ``apply_sigmoid=False`` returns the same values as the default. With
  ``apply_sigmoid=True``, a ``sigmoid_sensitivity`` other than 1.0 makes birdnet recover
  the logits from the scores and apply its own sigmoid to them. ``apply_softmax=True``
  raises :exc:`ValueError`. :ref:`The scores guide <scores-per-model>` compares the
  three models.
* **A segment length of your choice.** The six analysis methods take
  ``segment_size_s``, 3.0 s by default, a parameter the other two models do not have.
  The official ``tf``, ``pt`` and ``onnx`` exports take other lengths, rounded to whole
  samples at 32 kHz (2.01 s is 64,320 samples). The ``pb`` export, a Raven export, a
  custom TFLite file with a fixed input and the ``onnx`` export on a Mac's GPU take 3 s
  only, as the Segment columns show.

  For the official ``tf``, ``pt`` and ``onnx`` exports, creating a session checks only
  that the length is positive and finite, so a length too short for the model fails the
  run with :exc:`RuntimeError`. On an Apple M1, 0.01 s failed on all three, and 0.1 s
  ran on ``pt`` and ``onnx``; on ``tf``, 0.1 s and 0.2 s crashed the worker with both
  values of ``library`` (:ref:`known-limitations-short-segments`).

  A result records the length it was analyzed with in
  :attr:`~birdnet.AcousticPredictionResultBase.segment_duration_s`, while
  :meth:`~birdnet.AcousticModelV3_0.get_segment_size_s` returns the default whatever an
  analysis uses (:ref:`segments-length`).
* **A batch size that depends on the device.** ``batch_size=None``, the default of the
  six methods, means 1, or
  :bn-const:`birdnet.acoustic.inference.memory._MAC_GPU_BATCH_SIZE | int` on a Mac's
  GPU. The ``tf`` and ``pb`` exports have a static batch of 1 and raise
  :exc:`ValueError` for more, as the Batch size columns show.
  :ref:`The backends reference <backends-batches>` says what a backend does with a
  batch.

  .. versionchanged:: next
     ``batch_size`` defaults to ``None``.

* **A Mac's GPU.** :bdg-warning:`experimental` On a Mac with Apple silicon,
  ``device="GPU"`` runs the official ``onnx`` model in ``fp32`` through CoreML, with one
  worker by default. :doc:`/deployment/mac-gpu` gives the requirements, the costs and
  what happens when the model does not start there.

  .. versionadded:: next

Model facts
-----------

The classmethods return these values without an instance and without a download. The
segment length is the default of ``segment_size_s``:

.. bn-model-facts::
   :models: AcousticModelV3_0

A result of the model records ``"3.0"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version` and the precision of the
loaded file, ``"fp32"`` or ``"fp16"``, as its
:attr:`~birdnet.AcousticPredictionResultBase.model_precision`. The labels of the
official model in :attr:`~birdnet.AcousticModelV3_0.species_list` are in the ``lang``
passed to :func:`~birdnet.load`, one of :data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`
(:ref:`species-lists-languages`). The
:ref:`BirdNET 3.0 section of the models reference <models-birdnet-3-0>` describes the
model itself.

Members
-------

The class entry below documents its members in four groups:

* the classmethods, from :meth:`~birdnet.AcousticModelV3_0.get_version` to
  :meth:`~birdnet.AcousticModelV3_0.get_n_classes`, which give the values above;
* :meth:`~birdnet.AcousticModelV3_0.encode_session` and
  :meth:`~birdnet.AcousticModelV3_0.predict_session`, which create a session that keeps
  its processes running for many analyses (:doc:`/reference/api/sessions`);
* :meth:`~birdnet.AcousticModelV3_0.encode`,
  :meth:`~birdnet.AcousticModelV3_0.encode_arrays`,
  :meth:`~birdnet.AcousticModelV3_0.predict` and
  :meth:`~birdnet.AcousticModelV3_0.predict_arrays`, which run one analysis each and
  return a result (:doc:`/reference/api/results`);
* the properties of an instance: :attr:`~birdnet.AcousticModelV3_0.is_custom_model`,
  :attr:`~birdnet.AcousticModelV3_0.model_path`,
  :attr:`~birdnet.AcousticModelV3_0.n_species` and
  :attr:`~birdnet.AcousticModelV3_0.species_list`.

Every analysis runs the model in worker processes, never in your process.
:ref:`Processes and the main guard <processes-calls>` says which calls start them and
why a script that makes these calls needs the main guard. The guides show the tasks:
:doc:`/guides/analyze-recordings`, :doc:`/guides/audio-arrays`,
:doc:`/guides/embeddings` and :doc:`/apps/sessions`.

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelV3_0
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
