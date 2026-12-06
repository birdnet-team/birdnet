Geo models and results
======================

The geo model, which predicts the species expected at a location and week, has a class
for each version: :class:`~birdnet.GeoModelV3_0` and :class:`~birdnet.GeoModelV2_4`,
which ``birdnet.load("geo", version, backend)`` returns. Their ``predict`` returns a
:class:`~birdnet.GeoPredictionResult` for one location, in one week or over the whole
year, and their ``predict_session`` a :class:`~birdnet.GeoPredictionSession`, which
keeps the model loaded for many predictions. Each prediction runs in your process and
blocks the thread that calls ``predict`` or ``run`` until its result is ready; it starts
no process.

.. currentmodule:: birdnet

.. _api-geo-loaders:

Loaders and backends
--------------------

``birdnet.load("geo", version, backend)`` returns a :class:`~birdnet.GeoModelV3_0` for
version ``"3.0"`` and a :class:`~birdnet.GeoModelV2_4` for ``"2.4"``. It accepts these
backends, each in the precisions listed:

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, precisions, runtime, devices

The Devices column lists the devices each combination accepts. A GPU that the runtime
cannot use, as on a Mac with ``onnx`` and ``pt``, raises :exc:`ValueError` when the
session is entered (`Order of the checks`_).

:func:`~birdnet.load_custom` loads a custom geo model into the same two classes, for the
same versions, backends and precisions. :doc:`/reference/support-matrix` explains the
columns, the limits of custom models and, under :ref:`support-matrix-geo-3-0-tf`, the
TensorFlow versions the 3.0 ``tf`` backend needs.
:ref:`Backends and devices <backends-device-geo-perch>` gives the rules for ``device``,
and :doc:`/reference/api/loading` the arguments of both loaders.

.. _api-geo-models:

Model classes
-------------

Call ``predict`` for one prediction; it loads and unloads the model each time. For
several locations or weeks, create a session with ``predict_session`` and call its
``run`` for each, so the model loads once (`Sessions`_).

Both classes take the same parameters, with the same defaults. ``predict`` takes all of
them; a session splits them between ``predict_session``, which takes
``min_confidence``, ``half_precision`` and ``device`` for the whole session, and
``run``, which takes the location, ``week`` and ``year_round_aggregation`` for each
call. A parameter has the same default wherever it appears:

.. bn-parameter-defaults::
   :methods: predict
   :classes: GeoModelV3_0
   :caption: The defaults of :class:`~birdnet.GeoModelV3_0`, which
      :class:`~birdnet.GeoModelV2_4` shares.

.. versionchanged:: 1.4.0
   ``latitude``, ``longitude`` and ``week`` accept NumPy scalars, such as an
   ``np.int64`` week.

The two classes differ in their backends (`Loaders and backends`_), their labels and
what a prediction for the whole year runs, which their entries below describe;
:ref:`the models page <models-geo>` describes the two models. They share no public base
class, so code that takes either annotates it as ``GeoModelV3_0 | GeoModelV2_4``.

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

``predict`` creates a :class:`~birdnet.GeoPredictionSession` for its one prediction; a
session of your own keeps the model loaded for every ``run`` inside its ``with`` block.
Entering a session imports the model's runtime into your process, where it stays after
the block. :ref:`What runs in your process <processes-your-process>`,
:ref:`the variables birdnet sets <environment-set>` and :ref:`the TensorFlow log levels
it lowers <processes-environment>` say what else a geo model leaves there, and
:ref:`Species by location <geo-sessions>` shows sessions at work.

.. versionchanged:: next
   ``run`` outside the ``with`` block, and entering a session that is already open,
   raise :exc:`RuntimeError`.

.. autoclass:: GeoPredictionSession
   :members: run

.. _api-geo-check-order:

Order of the checks
-------------------

A geo prediction can fail at three points, in this order. A session reaches them in
``predict_session``, the ``with`` statement and ``run``; ``predict`` passes all three in
one call:

1. Creating the session, with ``predict_session`` or at the start of ``predict``:
   ``half_precision``, ``min_confidence``, ``device``, and on the ``tf`` backend that
   ``device`` is ``"CPU"``.
2. Entering the session: the model loads, and a GPU that the backend cannot use raises
   :exc:`ValueError`.
3. Each ``run``: ``latitude``, ``longitude``, ``week`` and ``year_round_aggregation``,
   then that the session is open, so outside the block ``run(91, 0)`` raises the
   :exc:`ValueError` of the latitude; then the inference, where a ``pb`` model that
   TensorFlow's oneDNN optimizations keep off the GPU raises :exc:`RuntimeError`
   (:ref:`backends-pb`).

So ``predict`` loads the model before it checks the location and the week: on a Mac,
``model.predict(91, 0, device="GPU")`` with the ``onnx`` backend raises the error of the
GPU, not the one of the latitude.

.. versionchanged:: next
   The ``tf`` backend refuses a device other than ``"CPU"`` in step 1, with a
   :exc:`ValueError`.

.. _api-geo-results:

Results
-------

A :class:`~birdnet.GeoPredictionResult` holds one prediction: its arrays cover every
class of the model, its exports only the classes whose score reached
``min_confidence``. ``species_probs`` and the ``confidence`` column of the exports hold
scores. This script predicts for one place in week 20 and compares the arrays with an
export:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   print(result.n_species, result.species_probs.dtype, result.species_list.dtype)
   print(int((~result.species_masked).sum()), len(result.to_dataframe()))
   print(result.latitude, result.longitude, result.week)

It prints the number of classes and the dtypes of the scores and the labels, then the
number of classes kept, counted in the mask and in an export, then the location and the
week as the result stores them:

.. code-block:: text

   14082 float32 <U71
   467 467
   42.5 -76.44999694824219 20

The model's ``species_list`` is an ordered set, the result's a NumPy array of the same
labels in the same order. :ref:`The result formats reference <result-formats-geo>` gives
the columns, dtypes and file formats of the geo exports and the keys of the ``.npz``
file that ``save`` writes, and :doc:`/guides/location-filter` shows how the labels of
``to_set`` restrict an acoustic analysis.

.. versionchanged:: 1.3.1
   ``latitude`` and ``longitude`` are floats, and ``half_precision=True`` stores the
   scores as ``float16``.

.. versionchanged:: 1.4.0
   The results of one session share their read-only ``species_list`` and
   ``species_ids`` arrays.

.. versionchanged:: next
   ``to_csv`` encloses a label that holds a comma, a double quote or a line feed in
   double quotes.

.. autoclass:: GeoPredictionResult
   :members: latitude, longitude, week, species_list, species_ids, species_probs,
      species_masked, n_species, memory_size_MiB, to_structured_array, to_arrow_table,
      to_dataframe, to_set, to_txt, to_csv, save, load, model_version, model_precision,
      model_path
