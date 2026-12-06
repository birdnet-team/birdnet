Species by location
===================

The geo model, which predicts the species expected at a location and week, scores each
of its classes for a latitude, a longitude and a week of the year, or for the whole
year. It runs in your process, blocks the thread that calls it and starts no process,
so a script that loads it with :func:`~birdnet.load` needs no main guard. To restrict
an acoustic analysis to the species it returns, see :doc:`/guides/location-filter`.

.. _geo-predict:

Predict for one location
------------------------

Load the model once, then call ``predict`` with a latitude, a longitude and a week:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   print(len(result.to_set()), "of", result.n_species, "classes kept")
   print(result.to_dataframe(sort_by="confidences").tail(3))

It prints how many classes reached the threshold, and the three of them with the lowest
scores:

.. code-block:: text

   467 of 14082 classes kept
                                    species_name  confidence
   464     Haploa lecontei_Leconte's Haploa Moth    0.030558
   465  Hesperiphona vespertina_Evening Grosbeak    0.030407
   466    Vespula flavopilosa_Downy Yellowjacket    0.030271

:meth:`~birdnet.GeoModelV3_0.predict` takes the latitude and the longitude first, by
position only, in decimal degrees: the latitude from -90 (south) to 90 (north), the
longitude from -180 (west) to 180 (east), both ends included. Each may be an ``int``, a
``float`` or a NumPy integer or float. Other values raise:

* a coordinate out of range: :exc:`ValueError`, such as :errmsg:`Value for 'latitude'
  is invalid! It needs to be in interval [-90, 90].`;
* a coordinate of another type, such as a string: :exc:`TypeError`, for the latitude
  :errmsg:`latitude must be a float`.

The :class:`~birdnet.GeoPredictionResult` holds a score for every class of the model, in
the model's order: :attr:`~birdnet.GeoPredictionResult.species_list`,
:attr:`~birdnet.GeoPredictionResult.species_probs` and
:attr:`~birdnet.GeoPredictionResult.species_masked` have one entry per class:

.. bn-model-facts::
   :models: GeoModelV3_0, GeoModelV2_4
   :rows: classes

Its exports and :meth:`~birdnet.GeoPredictionResult.to_set` hold only the classes that
reached the threshold (`Set the threshold`_). The result stores the location as a 32-bit
float, so its :attr:`~birdnet.GeoPredictionResult.longitude` reads
``-76.44999694824219`` for ``-76.45``: match results to your sites by your own
coordinates, not by these values.

Both versions take the same keyword arguments, with the same defaults:

.. bn-parameter-defaults::
   :classes: GeoModelV3_0
   :parameters: week, year_round_aggregation, min_confidence, half_precision, device

``half_precision=True`` stores the scores as float16. The language of the common names
in the labels is the ``lang`` argument of :func:`~birdnet.load`
(:ref:`species-lists-languages`).

.. _geo-weeks:

Choose a week or the whole year
-------------------------------

``week`` takes an integer from 1 to 48, a Python ``int`` or a NumPy integer. Other
values raise:

* an integer outside 1 to 48, such as week 52 of a calendar: :exc:`ValueError`,
  :errmsg:`Value for 'week' is invalid! It needs to be either None or in interval [1,
  48].` (:issue:`7`);
* a float, even ``20.0``: :exc:`TypeError`, :errmsg:`Value for 'week' is invalid! It
  must be an integer.`

The weeks are not calendar weeks. As the `BirdNET-Analyzer documentation
<https://birdnet-team.github.io/BirdNET-Analyzer/>`__ states, they are counted four to a
month, from 1 to 48, so the third week of May is week 19: the week is
``(month - 1) * 4`` plus the week within the month, 1 to 4. Neither that documentation
nor birdnet says which days of a month fall into which of its four weeks, and birdnet
has no function that converts a date into a week. One reasonable choice counts days 1 to
7 as the first week of a month and day 22 to its end as the fourth:

.. code-block:: python

   import datetime


   def geo_week(date: datetime.date) -> int:
     return (date.month - 1) * 4 + min((date.day - 1) // 7, 3) + 1


   print(geo_week(datetime.date(2026, 5, 15)))

It prints ``19``.

Without ``week``, or with ``week=None``, the model predicts for the whole year, and the
result's :attr:`~birdnet.GeoPredictionResult.week` is ``-1``. The two versions do this
differently:

* **3.0** runs the model for each of the 48 weeks, in one batch, and combines the 48
  scores of each class as ``year_round_aggregation`` says: ``"max"``, the default, keeps
  the highest, ``"average"`` the mean.
* **2.4** runs once, on the model's own input for the whole year, and ignores
  ``year_round_aggregation``.

With the 3.0 model, ``year_round_aggregation`` decides which classes reach the
threshold:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   for aggregation in ("max", "average"):
     result = model.predict(42.5, -76.45, year_round_aggregation=aggregation)
     print(aggregation, result.week, len(result.to_set()))

.. code-block:: text

   max -1 572
   average -1 478

With ``"max"`` a class is kept when it reaches the threshold in at least one week. With
``"average"`` its mean over the 48 weeks must reach it, so a class with high scores in
only part of the year can drop out: 94 did in this run.

``year_round_aggregation`` is checked even when ``week`` is given. Another value raises
:exc:`ValueError`: :errmsg:`Value for 'year_round_aggregation' is invalid! It must be
either 'max' or 'average'.`

.. _geo-threshold:

Set the threshold
-----------------

``min_confidence`` is the threshold: a class is kept when its score equals it or is
higher, and masked when its score is lower. It defaults to 0.03 and takes a value from
0.0, which keeps every class, up to but not including 1.0. A number outside that range
raises :exc:`ValueError`: :errmsg:`Value for 'min_confidence' is invalid! It needs to be
in interval [0.0, 1.0).`

:attr:`~birdnet.GeoPredictionResult.species_probs` keeps the score of every class,
masked or not. To compare thresholds, predict once with ``min_confidence=0.0`` and
count:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20, min_confidence=0.0)
   for threshold in (0.01, 0.03, 0.1, 0.5):
     print(threshold, int((result.species_probs >= threshold).sum()))

.. code-block:: text

   0.01 535
   0.03 467
   0.1 374
   0.5 236

Each count is the number of classes that ``predict`` keeps with that
``min_confidence``. ``species_probs`` and the ``confidence`` column of the exports hold
scores, from 0 to 1 for the official models, that rank the classes, not probabilities
of occurrence. A threshold chosen for one version does not carry over to the other,
which scores the same species at the same place and week differently
(:ref:`scores-transfer`).

The 2.4 model has the 11 classes of BirdNET 2.4 that are not species, such as
``Dog_Dog`` and ``Engine_Engine`` (:ref:`models-classes`). They score far below 0.03, so
the default threshold leaves them out (:issue:`6`);
:ref:`Limit an analysis to a location <location-filter-sound-classes>` shows how to keep
them in a species list. The highest of them scored 0.0027 in this run, over 20,825
predictions on each of the ``tf`` and ``pb`` backends: every 10 degrees of latitude
from -80 to 80 and every 15 degrees of longitude from -180 to 180, each in all 48 weeks
and for the whole year. The 3.0 model has species only.

.. _geo-sessions:

Predict for many locations
--------------------------

``predict`` loads the model, runs one prediction and unloads the model again, on every
call. For many locations or weeks, open a session with
:meth:`~birdnet.GeoModelV3_0.predict_session` and call its
:meth:`~birdnet.GeoPredictionSession.run` for each, so that the model loads once:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   with model.predict_session(min_confidence=0.1) as session:
     for latitude in (30.0, 40.0, 50.0):
       for longitude in (-110.0, -90.0, -70.0):
         result = session.run(latitude, longitude, week=20)
         print(latitude, longitude, len(result.to_set()))

It prints the number of classes kept at each point of the grid:

.. code-block:: text

   30.0 -110.0 357
   30.0 -90.0 265
   30.0 -70.0 25
   40.0 -110.0 261
   40.0 -90.0 279
   40.0 -70.0 59
   50.0 -110.0 220
   50.0 -90.0 260
   50.0 -70.0 258

A session follows these rules (:ref:`the API reference <api-geo-sessions>` gives the
complete contract):

* ``predict_session`` takes ``min_confidence``, ``half_precision`` and ``device`` for
  every run of the session, so another threshold needs another session. ``run`` takes
  the location, ``week`` and ``year_round_aggregation``, and returns a new result each
  time.
* Entering the ``with`` block loads the model into your process, and leaving it unloads
  the model; the runtime stays imported (:ref:`processes-your-process`). A session can
  be entered again later.
* ``run`` outside the block raises :exc:`RuntimeError` (:errmsg:`This session is not
  open: call run() inside a 'with session:' block.`), and so does entering a session
  that is already open.

.. versionchanged:: next
   ``run`` outside the ``with`` block, and entering a session that is already open,
   raise :exc:`RuntimeError`.

.. _geo-export:

Export the species
------------------

The exports create no folder, so create the folder ``results`` before you run this
script:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   result.to_csv("results/species.csv", sort_by="confidences")
   result.to_txt("results/species.txt")
   result.save("results/species.npz")

   loaded = birdnet.GeoPredictionResult.load("results/species.npz")
   print(loaded.week, len(loaded.to_set()))

It writes three files and prints ``20 467``, the week and the number of classes kept,
read back from the ``.npz`` file. The exports hold the kept classes in these forms:

* :meth:`~birdnet.GeoPredictionResult.to_csv` writes the label and the score of each,
  :meth:`~birdnet.GeoPredictionResult.to_txt` the labels alone, one per line, and
  :meth:`~birdnet.GeoPredictionResult.to_set` returns the labels as a set.
* :meth:`~birdnet.GeoPredictionResult.to_dataframe`,
  :meth:`~birdnet.GeoPredictionResult.to_arrow_table` and
  :meth:`~birdnet.GeoPredictionResult.to_structured_array` return the same two columns,
  ``species_name`` and ``confidence``.
* All of them but ``to_set`` take ``sort_by``: ``"species"``, the default, orders by
  label, which for official labels is by scientific name; ``"confidences"`` by score,
  highest first; ``None`` keeps the model's order.

:meth:`~birdnet.GeoPredictionResult.save` writes the whole result, masked classes
included, and :meth:`~birdnet.GeoPredictionResult.load` reads it back.
:ref:`Result formats <result-formats-geo>` gives the columns, dtypes and file formats.

Each label has the form ``Scientific name_Common name`` (:ref:`species-lists-labels`).
A set from ``to_set`` or a file from ``to_txt`` can restrict an acoustic analysis as its
``custom_species_list``, but the labels of the 3.0 geo and acoustic models differ:
:ref:`Limit an analysis to a location <location-filter-3-0>` matches them.

.. _geo-backends:

Choose a backend and a device
-----------------------------

The backend is the third argument of :func:`~birdnet.load`, and of
:func:`~birdnet.load_custom`, which loads a custom geo model into the same two classes
(:ref:`custom-classifiers-other-models`). Both take these combinations:

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, precisions, runtime, devices

* The 3.0 model on ``tf`` needs TensorFlow 2.18 or 2.19, which have no wheels for Python
  3.13 and newer or for an Intel Mac, and does not run on LiteRT
  (:ref:`support-matrix-geo-3-0-tf`).
* ``device`` is one string: ``"CPU"``, ``"GPU"`` or ``"GPU:N"``. The ``tf`` backend
  takes ``"CPU"`` only, and on a Mac ``onnx`` and ``pt`` refuse every GPU device. A
  device the backend cannot use raises :exc:`ValueError` when a session is created or
  entered, which ``predict`` does at its start, before it checks the location and the
  week (:ref:`backends-device-geo-perch`, :ref:`api-geo-check-order`). The GPU guide
  shows :ref:`a geo model on a GPU <gpus-geo-perch>`.
* On a GPU, the 3.0 model on ``pb`` raises :exc:`RuntimeError` in ``run`` while
  TensorFlow's oneDNN optimizations are on: :ref:`turn them off <gpus-onednn>`.
* ``pb`` sets ``CUDA_VISIBLE_DEVICES`` in your process and leaves it set, so processes
  started later with ``spawn`` or ``fork``, the workers of an acoustic analysis
  included, inherit it (:ref:`environment-set`). Next to acoustic analyses on a GPU,
  run the geo model on ``onnx`` or ``pt``
  (:ref:`known limitation <known-limitations-geo-pb-cuda>`).

.. versionchanged:: next
   On the ``tf`` backend a device other than ``"CPU"`` raises :exc:`ValueError` when
   the session is created.
