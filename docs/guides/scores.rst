Scores and thresholds
=====================

An acoustic prediction gives each segment a value for every class of the model. This
page explains what that value is for each model, export and option, and how thresholds,
``top_k`` and the species list combine to decide which classes a result keeps. A score
ranks how strongly a segment matches a class: it is not the probability that a
detection is correct.

.. _scores-per-model:

Check what a model returns
--------------------------

Every official model except Perch v2 returns scores between 0 and 1 by default; Perch v2
returns logits, the values before a sigmoid. BirdNET 3.0 and the Raven exports of custom
classifiers apply the sigmoid inside the model graph and hand birdnet scores, not
logits. Where the sigmoid runs decides what each score option does:

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 25 25 25 25

   * -
     - BirdNET 2.4
     - BirdNET 3.0, Raven exports
     - Perch v2
   * - Default
     - scores from birdnet's sigmoid
     - scores from the model's own sigmoid
     - logits
   * - ``apply_sigmoid=False``
     - logits
     - the same scores
     - logits (the default)
   * - ``sigmoid_sensitivity``
     - shifts the logits before the sigmoid
     - shifts logits recovered from the scores
     - applies with ``apply_sigmoid=True`` only
   * - ``apply_softmax=True``
     - softmax of the logits; needs ``apply_sigmoid=False``
     - :exc:`ValueError`
     - softmax of the logits

A custom classifier follows the column of the model it was trained on. Two cases need
care:

* A Raven export applies the sigmoid itself, so even one trained on BirdNET 2.4 follows
  the Raven exports column. :func:`~birdnet.load_custom` loads a Raven export for the
  ``pb`` backend with ``is_raven=True``, its default for version ``"2.4"``.
* birdnet assumes the sigmoid is in the graph of every model on 3.0. A custom ``pt`` or
  ``onnx`` file on 3.0 that outputs logits therefore returns them unchanged by default,
  and the thresholds then compare logits.

The defaults of ``predict``, which ``predict_arrays`` and ``predict_session`` share:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: top_k, default_confidence_threshold, apply_sigmoid, sigmoid_sensitivity,
      apply_softmax

The values are stored in :attr:`~birdnet.AcousticPredictionResultBase.species_probs`
and in the ``confidence`` column of every export. Whatever their names suggest, both
hold what the first table shows: scores, logits or softmax values. A result does not
record which options produced it (:ref:`result-formats-not-recorded`), so keep them
with it (:ref:`Work with results <results-settings>`).

With ``half_precision=True`` the values are cast to float16 before birdnet's sigmoid or
softmax runs, so the sigmoid, the softmax and the thresholds all work on float16 values.
The CSV export rounds the values to six decimals.

.. _scores-sensitivity:

Adjust the sensitivity
----------------------

``sigmoid_sensitivity`` moves every score up or down, so that more or fewer classes
reach a threshold. On :repo-raw:`the example recording <example/soundscape.wav>`,
BirdNET 3.0 keeps 86 detections at the default sensitivity and 200 at 1.25, which is
every slot of its 40 segments:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     for sensitivity in (1.0, 1.25):
       result = model.predict("soundscape.wav", sigmoid_sensitivity=sensitivity)
       rows = result.to_structured_array()
       best = rows[rows["start_time"] == 60][0]
       score = round(float(best["confidence"]), 3)
       print(sensitivity, len(rows), best["species_name"], score)

.. code-block:: text

   1.0 86 Junco hyemalis_Dark-eyed Junco 0.819
   1.25 200 Junco hyemalis_Dark-eyed Junco 0.982

birdnet computes each score as ``sigmoid(clip(logit + 10 * (s - 1), -15, 15))``, with
``s`` the sensitivity:

* ``s`` is a number from 0.5 to 1.5, and ``None`` means 1.0. A number outside that
  range raises :exc:`ValueError` with
  :errmsg:`sigmoid sensitivity must be in the range [0.5, 1.5]`.
* Above 1.0 the scores rise, below it they fall: a logit of 0 gives 0.9933 at 1.5 and
  0.0067 at 0.5.
* The clip keeps a float32 score between 3.06e-7 and 0.99999964, so birdnet's sigmoid
  never returns exactly 0 or 1. In float16, with ``half_precision=True``, the upper
  bound rounds to 1.0.
* For a model with the sigmoid in its graph, birdnet first recovers each logit from its
  score as ``log(p) - log1p(-p)``. At 1.0 it leaves those scores as they are.
* With ``apply_sigmoid=False`` the sensitivity is ignored, and not checked.

.. versionchanged:: 1.3.0
   ``sigmoid_sensitivity`` applies to the models with the sigmoid in their graph.

.. _scores-softmax:

Use a softmax
-------------

``apply_softmax=True`` turns the logits of each segment into a softmax over all classes
of the model, so the values of a segment sum to 1. It runs before the species list
applies, so a list does not rescale them. It needs logits:

* BirdNET 2.4, and custom classifiers on 2.4 except Raven exports: pass
  ``apply_sigmoid=False`` too. With both ``True`` the call raises :exc:`ValueError`
  with :errmsg:`apply_sigmoid and apply_softmax cannot both be True`.
* Perch v2: pass ``apply_softmax=True`` alone, since its ``apply_sigmoid`` is ``False``
  by default.
* BirdNET 3.0, custom classifiers on 3.0 and Raven exports, which have the sigmoid in
  their graph: the call raises :exc:`ValueError` whatever ``apply_sigmoid`` is, with
  :errmsg:`apply_softmax is not supported for …: the export applies a sigmoid inside
  the model graph, and the logits recovered from its scores are infinite wherever a
  score saturates, which a softmax turns into NaN.`

The example runs BirdNET 2.4 on the ``tf`` backend with its default library, which needs
TensorFlow (:ref:`installation-extras`):

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "2.4", "tf")
     result = model.predict("soundscape.wav", apply_sigmoid=False, apply_softmax=True)
     rows = result.to_structured_array()
     for row in rows[rows["start_time"] == 60]:
       print(row["species_name"], round(float(row["confidence"]), 3))

.. code-block:: text

   Junco hyemalis_Dark-eyed Junco 0.581

The thresholds compare softmax values: in this segment only the junco reaches the
default 0.1.

.. versionadded:: 1.0.0
   ``apply_softmax``.

.. _scores-thresholds:

Set thresholds
--------------

``default_confidence_threshold`` (0.1 by default, for every model) is the lowest value
a class needs in a segment: a value equal to it or above is kept, a value below it is
masked. ``None`` sets no default threshold. ``custom_confidence_thresholds`` maps labels
to thresholds that replace the default for those classes; they apply also when the
default is ``None``.

* Every threshold is compared with whatever the result holds: a score, a logit or a
  softmax value, as `Check what a model returns`_ shows.
* There is no range check. Any real number works, negative ones and ``-inf`` included,
  so 0.5 meant as a score is accepted for logits without a warning.
  ``default_confidence_threshold="0.5"`` raises :exc:`TypeError` with
  :errmsg:`default confidence threshold must be a number`.
* Each key of ``custom_confidence_thresholds`` must match a label of the model's
  ``species_list`` exactly, in the language the model was loaded with
  (:ref:`species-lists-filter`). Another key raises :exc:`ValueError` with
  :errmsg:`species '…' is not available in the model`.

.. warning::

   Perch v2's default threshold of 0.1 is a logit: it equals a score of about 0.525.
   A default ``predict`` of the example recording keeps all 120 slots, five in each of
   its 24 segments, because every one of them holds a logit above 6.7. Pass
   ``apply_sigmoid=True`` to compare scores, or give the thresholds as logits
   (:ref:`perch-scores`).

.. _scores-top-k:

Limit the classes per segment
-----------------------------

``top_k`` (default 5) is the number of slots per segment: the best-scoring classes
among those that pass the thresholds and the species list.

* A number must be a Python ``int`` from 1 to the model's number of classes, its
  ``n_species``. A NumPy integer or a float raises :exc:`TypeError` with
  :errmsg:`top k must be an integer`, a number out of range :exc:`ValueError` with
  :errmsg:`top k must be in the range [1, …]`.
* The default 5 therefore fails for a custom classifier with fewer than five classes:
  pass ``top_k=None`` or a smaller number.
* ``None`` sets no limit, so the result's arrays get one slot per class: 11,725 per
  segment for BirdNET 3.0. Together with ``default_confidence_threshold=None``, and
  without a species list or per-class thresholds, it gives the value of every class in
  every segment.
* The slots of a segment are in no particular order, also with ``None``: rank them by
  ``species_probs`` and read their classes from ``species_ids``
  (:ref:`results-arrays`).

.. _scores-combine:

Combine the filters
-------------------

In each segment birdnet masks every class that is not in ``custom_species_list``
(:ref:`species-lists-filter`) or whose value is below its threshold, then fills the
``top_k`` slots with the best of the rest. A segment therefore yields from 0 to
``top_k`` detections: ``top_k`` never brings back a class the threshold masked
(:issue:`27`). For the best ``top_k`` classes whatever their scores, pass
``default_confidence_threshold=None`` and no ``custom_confidence_thresholds``.

The example keeps four species and gives the House Finch a stricter threshold:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict(
       "soundscape.wav",
       top_k=3,
       default_confidence_threshold=0.1,
       custom_confidence_thresholds={"Haemorhous mexicanus_House Finch": 0.6},
       custom_species_list=[
         "Cyanocitta cristata_Blue Jay",
         "Haemorhous mexicanus_House Finch",
         "Cardinalis cardinalis_Northern Cardinal",
         "Turdus migratorius_American Robin",
       ],
     )
     rows = result.to_structured_array()
     for row in rows[rows["start_time"] == 60]:
       print(row["species_name"], round(float(row["confidence"]), 3))

.. code-block:: text

   Cyanocitta cristata_Blue Jay 0.812
   Cardinalis cardinalis_Northern Cardinal 0.124

The five best classes of the segment from 60 to 63 s, and what the filters do with
them:

.. list-table::
   :header-rows: 1

   * - Class
     - Score
     - In the list
     - Threshold
     - Result
   * - Dark-eyed Junco
     - 0.819
     - no
     - 0.1
     - masked
   * - Blue Jay
     - 0.812
     - yes
     - 0.1
     - kept
   * - House Finch
     - 0.537
     - yes
     - 0.6
     - masked
   * - Northern Cardinal
     - 0.124
     - yes
     - 0.1
     - kept
   * - American Robin
     - 0.046
     - yes
     - 0.1
     - masked

Two classes pass, so ``top_k=3`` returns two rows for this segment. Had ``top_k``
picked first, the junco, the jay and the finch would have taken the three slots, and
only the jay would remain.

.. _scores-transfer:

Choose thresholds per model
---------------------------

A threshold belongs to one model file, with its release, precision and backend, and to
one set of score options. Choose it again when any of them changes:

* **Another model.** The same sound gets other scores: in the segment from 60 to 63 s
  of the example recording, BirdNET 3.0 (``onnx``) scores the Blue Jay 0.812 and
  BirdNET 2.4 (``tf``) 0.023. Perch v2's sigmoid scores crowd near 1: its five best
  classes from 60 to 65 s all score above 0.9998.
* **Another precision or backend.** The files of one model score the same audio
  differently: in one run, the ``int8`` file of BirdNET 2.4 on LiteRT differed from its
  ``fp32`` file by up to 0.24 (:ref:`known-limitations-numeric`).
* **Other score options.** ``sigmoid_sensitivity`` and ``apply_softmax`` change every
  value of a model, so a threshold chosen with one setting does not carry over to
  another.
* **A new release of the model.** Its scores change, as the acoustic 3.0 model's did in
  :ref:`birdnet 1.5.0 <changelog-v1-5-0>`. Read :ref:`Upgrading <upgrading-find>`
  before you reuse thresholds chosen with an older birdnet.

The geo model, which predicts the species expected at a location and week, differs
between its versions as well. At latitude 42.5, longitude -76.45 in week 20, the 2.4
geo model (``tf``) gives the Blue Jay 0.892 and the 3.0 geo model (``onnx``) 0.9997.
Its threshold is ``min_confidence`` (:ref:`geo-threshold`).
