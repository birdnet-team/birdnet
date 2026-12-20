Species by location
===================

The geo model, which predicts the species expected at a location and week, scores each
of its classes for a latitude, a longitude and a week of the year, or for the whole
year. It runs in your process, so a script that uses it needs no main guard.
:doc:`/guides/location-filter` restricts an acoustic analysis to its species.

.. _geo-predict:

Predict for one location
------------------------

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   print(len(result.to_set()), "of", result.n_species, "classes kept")
   print(result.to_dataframe(sort_by="confidences").tail(3))

.. code-block:: text

   467 of 14082 classes kept
                                    species_name  confidence
   464     Haploa lecontei_Leconte's Haploa Moth    0.030558
   465  Hesperiphona vespertina_Evening Grosbeak    0.030407
   466    Vespula flavopilosa_Downy Yellowjacket    0.030271

:meth:`~birdnet.GeoModelV3_0.predict` takes the latitude, from -90 to 90, and the
longitude, from -180 to 180, in decimal degrees; a value out of range raises
:exc:`ValueError`. The result stores the location as a 32-bit float, so match results
to your sites by your own coordinates.

The :class:`~birdnet.GeoPredictionResult` holds a score for every class of the model, in
the model's order. Its exports and :meth:`~birdnet.GeoPredictionResult.to_set` hold only
the classes that reached the threshold (`Set the threshold`_).

.. bn-model-facts::
   :models: GeoModelV4_0, GeoModelV3_0, GeoModelV2_4
   :rows: classes

All three versions take the same keyword arguments, with the same defaults. The language
of the labels is the ``lang`` argument of :func:`~birdnet.load`
(:ref:`species-lists-languages`).

.. bn-parameter-defaults::
   :classes: GeoModelV3_0
   :parameters: week, year_round_aggregation, min_confidence, half_precision, device

.. _geo-weeks:

Choose a week or the whole year
-------------------------------

``week`` takes an integer from 1 to 48, not a float. The weeks are not calendar weeks
but counted four to a month, so the third week of May is week 19. birdnet has no
function that converts a date into a week; this one counts days 1 to 7 as the first
week of a month and day 22 to its end as the fourth:

.. code-block:: python

   import datetime


   def geo_week(date: datetime.date) -> int:
     return (date.month - 1) * 4 + min((date.day - 1) // 7, 3) + 1


   print(geo_week(datetime.date(2026, 5, 15)))

Without ``week``, or with ``week=None``, the model predicts for the whole year, and the
result's :attr:`~birdnet.GeoPredictionResult.week` is ``-1``:

* **4.0** and **3.0** score each of the 48 weeks. With
  ``year_round_aggregation="max"``, the default, a class is kept when it reaches the
  threshold in at least one week; with ``"average"`` its mean must reach it, so a class
  of only part of the year can drop out.
* **2.4** runs once, on the model's own input for the whole year, and ignores
  ``year_round_aggregation``.

.. _geo-threshold:

Set the threshold
-----------------

``min_confidence`` keeps a class whose score equals it or is higher. It defaults to 0.03
and takes a value from 0.0, which keeps every class, up to but not including 1.0.
:attr:`~birdnet.GeoPredictionResult.species_probs` keeps the score of every class,
masked or not, so one prediction with ``min_confidence=0.0`` lets you compare
thresholds. A threshold chosen for one version does not carry over to another
(:ref:`scores-transfer`). The 2.4 model scores its 11 classes that are not species, such
as ``Engine_Engine``, far below 0.03, so the default threshold leaves them out
(:ref:`location-filter-sound-classes`).

The scores of the 4.0 model follow how often a species is reported at a place, where
the 3.0 model scores a species near 1 wherever it was recorded: a common species scores
near 1, a rare visitor near 0. Its authors recommend 0.1 for a species list, the score
of a species reported on about 0.3 % of eBird checklists. At the location of the
example above, in week 20, 0.03 keeps 367 of its 17,612 classes and 0.1 keeps 280.

.. _geo-sessions:

Predict for many locations
--------------------------

``predict`` loads and unloads the model on every call. For many locations or weeks, open
a session with :meth:`~birdnet.GeoModelV3_0.predict_session` and call its
:meth:`~birdnet.GeoPredictionSession.run` for each:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   with model.predict_session(min_confidence=0.1) as session:
     for latitude in (30.0, 40.0, 50.0):
       for longitude in (-110.0, -90.0, -70.0):
         result = session.run(latitude, longitude, week=20)
         print(latitude, longitude, len(result.to_set()))

``predict_session`` takes ``min_confidence``, ``half_precision`` and ``device`` for
every run, and ``run`` the location, ``week`` and ``year_round_aggregation``. ``run``
outside the ``with`` block raises :exc:`RuntimeError` (:ref:`api-geo-sessions`).

.. versionchanged:: 1.7.0
   ``run`` outside the ``with`` block, and entering a session that is already open,
   raise :exc:`RuntimeError`.

.. _geo-export:

Export the species
------------------

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   result.to_csv("results/species.csv", sort_by="confidences")
   result.to_txt("results/species.txt")
   result.save("results/species.npz")

   loaded = birdnet.GeoPredictionResult.load("results/species.npz")
   print(loaded.week, len(loaded.to_set()))

:meth:`~birdnet.GeoPredictionResult.to_csv` writes the label and the score of each kept
class, :meth:`~birdnet.GeoPredictionResult.to_txt` the labels alone, one per line.
:meth:`~birdnet.GeoPredictionResult.save` writes the whole result, masked classes
included, and :meth:`~birdnet.GeoPredictionResult.load` reads it back
(:ref:`result-formats-geo`).

.. _geo-backends:

Choose a backend and a device
-----------------------------

The backend is the third argument of :func:`~birdnet.load`, and of
:func:`~birdnet.load_custom` for a custom geo model
(:ref:`custom-classifiers-other-models`):

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, precisions, runtime, devices

* The 3.0 model on ``tf`` needs TensorFlow 2.18 or 2.19
  (:ref:`support-matrix-geo-3-0-tf`).
* The 4.0 files for ``tf`` and ``pb`` take one row a call, so a prediction for the
  whole year calls them once for each week, where ``onnx`` and ``pt`` take the 48 weeks
  in one call.
* A device the backend cannot use raises :exc:`ValueError` when a session is created
  (:ref:`backends-device-geo-perch`). The GPU guide shows
  :ref:`a geo model on a GPU <gpus-geo-perch>`.
* ``pb`` sets ``CUDA_VISIBLE_DEVICES`` in your process and leaves it set
  (:ref:`environment-set`), so next to acoustic analyses on a GPU, run the geo model
  on ``onnx`` or ``pt``.

.. versionchanged:: 1.7.0
   On the ``tf`` backend a device other than ``"CPU"`` raises :exc:`ValueError` when
   the session is created.
