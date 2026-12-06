AcousticModelPerchV2
====================

An :class:`~birdnet.AcousticModelPerchV2` runs Perch v2, an acoustic model by Google,
and :func:`~birdnet.load_perch_v2` returns one. Its methods identify species and other
sounds in audio and compute embeddings as those of the BirdNET classes do, but its
three ``predict`` methods return logits by default.

.. currentmodule:: birdnet

Loader and backend
------------------

Perch v2 runs in one combination of backend and precision, on TensorFlow, and not on an
Intel Mac:

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices, batch, sigmoid

:ref:`The order of the checks <loading-check-order>` lists what
:func:`~birdnet.load_perch_v2` checks before it downloads anything.

.. _acoustic-model-perch-v2-differences:

Differences from the BirdNET models
-----------------------------------

The six analysis methods take the parameters of the :class:`~birdnet.AcousticModelV2_4`
methods and follow the same rules, except where Perch v2 differs:

* **Logits by default.** The ``predict`` methods default to ``apply_sigmoid=False`` and
  ``sigmoid_sensitivity=None``, so
  :attr:`~birdnet.AcousticPredictionResultBase.species_probs`, the ``confidence``
  column of the exports and the default threshold of 0.1 are logits. Pass
  ``apply_sigmoid=True`` for scores (:ref:`scores-per-model`, :ref:`scores-thresholds`).
* **Segments of 5 s.** As for BirdNET 2.4, the length is fixed: there is no
  ``segment_size_s``, and ``overlap_duration_s`` must be below 5 s.
* **Two exports.** The ``device`` of :func:`~birdnet.load_perch_v2` picks the CPU or
  the GPU export. The methods take a ``device`` of their own, ``"CPU"`` by default, and
  nothing compares it with the export: pass them a matching one
  (:ref:`backends-device-geo-perch`). Creating and entering a session do not check the
  GPU either. One that TensorFlow does not list fails the run with
  :exc:`RuntimeError` (:ref:`backends-device-checks`).
* **Labels without a language.** :attr:`~birdnet.AcousticModelPerchV2.species_list`
  holds scientific names and FSD50K sound class names such as ``Dog``, and there is no
  ``lang`` to choose (:ref:`perch-labels`).
* **No custom classifiers.** :func:`~birdnet.load_custom` does not return this class,
  so :attr:`~birdnet.AcousticModelPerchV2.is_custom_model` is ``False`` and
  :attr:`~birdnet.AcousticModelPerchV2.n_species` equals ``get_n_classes()``.

:ref:`The acoustic models page <acoustic-models-defaults>` compares the defaults of the
three classes, and :doc:`/guides/perch` shows the model in use.

Model facts
-----------

The classmethods return these values without downloading or loading the model:

.. bn-model-facts::
   :models: AcousticModelPerchV2

A result of the model records ``"v2"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_version` and ``"fp32"`` as its
:attr:`~birdnet.AcousticPredictionResultBase.model_precision`. The
:ref:`Perch v2 section of the models reference <models-perch-v2>` describes the model
itself.

Members
-------

The entries below follow the order of the source:

* the classmethods, from :meth:`~birdnet.AcousticModelPerchV2.get_version` to
  :meth:`~birdnet.AcousticModelPerchV2.get_n_classes`, which return the values above;
* :meth:`~birdnet.AcousticModelPerchV2.encode_session` and
  :meth:`~birdnet.AcousticModelPerchV2.predict_session`, which create an encoding or a
  prediction session that keeps its processes running for many analyses;
* :meth:`~birdnet.AcousticModelPerchV2.encode` and
  :meth:`~birdnet.AcousticModelPerchV2.encode_arrays`, which compute the embeddings of
  audio files and of audio in memory;
* :meth:`~birdnet.AcousticModelPerchV2.predict` and
  :meth:`~birdnet.AcousticModelPerchV2.predict_arrays`, which analyze audio files and
  audio in memory;
* the properties of an instance: :attr:`~birdnet.AcousticModelPerchV2.is_custom_model`,
  :attr:`~birdnet.AcousticModelPerchV2.model_path`,
  :attr:`~birdnet.AcousticModelPerchV2.n_species` and
  :attr:`~birdnet.AcousticModelPerchV2.species_list`.

:doc:`/reference/api/results` and :doc:`/reference/api/sessions` document what these
methods return, and :ref:`Processes and the main guard <processes-calls>` the processes
they start.

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the class they return, such as :class:`~birdnet.AcousticFilePredictionResult`, in
   place of its base class.

.. autoclass:: AcousticModelPerchV2
   :members: encode, encode_arrays, encode_session, get_embeddings_dim, get_n_classes,
      get_sample_rate, get_segment_size_s, get_segment_size_samples, get_sig_fmax,
      get_sig_fmin, get_version, is_custom_model, model_path, n_species, predict,
      predict_arrays, predict_session, species_list
