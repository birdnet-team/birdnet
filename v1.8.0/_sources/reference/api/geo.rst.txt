Geo models and results
======================

The geo model, which predicts the species expected at a location and week, has a class
for each version, which ``birdnet.load("geo", version, backend)`` returns. Each
prediction runs in your process, blocks the calling thread and starts no process.

.. currentmodule:: birdnet

.. _api-geo-loaders:

Loaders and backends
--------------------

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, precisions, runtime, devices

:func:`~birdnet.load_custom` loads a custom geo model into the same classes. The 3.0
``tf`` backend needs particular TensorFlow versions
(:ref:`support-matrix-geo-3-0-tf`).

.. _api-geo-models:

Model classes
-------------

``predict`` loads the model for each call; a session loads it once for many
predictions (`Sessions`_). The three classes share these defaults:

.. bn-parameter-defaults::
   :methods: predict
   :classes: GeoModelV3_0

.. versionchanged:: 1.4.0
   ``latitude``, ``longitude`` and ``week`` accept NumPy scalars, such as an
   ``np.int64`` week.

The classes share no public base class: annotate code that takes any of them as
``GeoModelV4_0 | GeoModelV3_0 | GeoModelV2_4``. :doc:`The models page </reference/models>`
describes the models.

.. autoclass:: GeoModelV4_0
   :members: get_version, get_model_type, get_n_classes, predict, predict_session,
      species_list, n_species, model_path, is_custom_model

.. versionadded:: 1.4.0
   The name ``GeoModelV3_0`` in ``birdnet``.

.. autoclass:: GeoModelV3_0
   :members: get_version, get_model_type, get_n_classes, predict, predict_session,
      species_list, n_species, model_path, is_custom_model

.. autoclass:: GeoModelV2_4
   :members: get_version, get_model_type, get_n_classes, predict, predict_session,
      species_list, n_species, model_path, is_custom_model

.. _api-geo-sessions:

Sessions
--------

Entering a session imports the model's runtime into your process, where it stays after
the block (:ref:`processes-your-process`, :ref:`environment-set`).
:ref:`Species by location <geo-sessions>` shows sessions at work.

.. versionchanged:: 1.7.0
   ``run`` outside the ``with`` block, and entering a session that is already open,
   raise :exc:`RuntimeError`.

.. autoclass:: GeoPredictionSession
   :members: run

.. _api-geo-check-order:

Order of the checks
-------------------

A geo prediction checks in three steps, which a session reaches in
``predict_session``, the ``with`` statement and ``run``:

1. Creating the session: ``half_precision``, ``min_confidence`` and ``device``.
2. Entering it: the model loads, and a GPU that the backend cannot use raises
   :exc:`ValueError`.
3. Each ``run``: the location, ``week`` and ``year_round_aggregation``, then the
   inference.

``predict`` runs all three, so it loads the model before it checks the location: on a
Mac, ``model.predict(91, 0, device="GPU")`` with the ``onnx`` backend raises the error
of the GPU, not the one of the latitude.

.. versionchanged:: 1.7.0
   The ``tf`` backend refuses a device other than ``"CPU"`` in step 1, with a
   :exc:`ValueError`.

.. _api-geo-results:

Results
-------

A :class:`~birdnet.GeoPredictionResult` holds one prediction. ``species_probs`` and the
``confidence`` column of the exports hold scores.
:ref:`The result formats reference <result-formats-geo>` gives the columns and files of
the exports, and :doc:`/guides/location-filter` shows how the labels of ``to_set``
restrict an acoustic analysis.

.. versionchanged:: 1.3.1
   ``latitude`` and ``longitude`` are floats, and ``half_precision=True`` stores the
   scores as ``float16``.

.. versionchanged:: 1.4.0
   The results of one session share their read-only ``species_list`` and
   ``species_ids`` arrays.

.. versionchanged:: 1.7.0
   ``to_csv`` encloses a label that holds a comma, a double quote or a line feed in
   double quotes.

.. autoclass:: GeoPredictionResult
   :members: latitude, longitude, week, species_list, species_ids, species_probs,
      species_masked, n_species, memory_size_MiB, to_structured_array, to_arrow_table,
      to_dataframe, to_set, to_txt, to_csv, save, load, model_version, model_precision,
      model_path
