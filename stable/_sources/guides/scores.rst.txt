Scores and thresholds
=====================

An acoustic prediction gives each segment a value for every class; thresholds,
``top_k`` and the species list decide which classes a result keeps. A score ranks how
strongly a segment matches a class: it is not the probability that a detection is
correct.

.. _scores-per-model:

Check what a model returns
--------------------------

Scores run from 0 to 1; logits are the values before the sigmoid. Where the sigmoid
runs, in birdnet or inside the model graph, decides what each option returns:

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

A custom classifier follows the column of the model it was trained on, and a Raven
export the middle column (:doc:`/guides/custom-classifiers`).

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: top_k, default_confidence_threshold, apply_sigmoid, sigmoid_sensitivity,
      apply_softmax

:attr:`~birdnet.AcousticPredictionResultBase.species_probs` and the ``confidence``
column hold what the table shows: scores, logits or softmax values. With
``half_precision=True`` the sigmoid, the softmax and the thresholds work on float16
values. A result does not record the options, so keep them with it
(:ref:`results-settings`).

.. _scores-sensitivity:

Adjust the sensitivity
----------------------

``sigmoid_sensitivity``, from 0.5 to 1.5, moves every score up or down, so that more or
fewer classes reach a threshold:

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
``s`` the sensitivity. ``None`` means 1.0. With ``apply_sigmoid=False`` the sensitivity
is ignored.

.. versionchanged:: 1.3.0
   ``sigmoid_sensitivity`` applies to the models with the sigmoid in their graph.

.. _scores-softmax:

Use a softmax
-------------

``apply_softmax=True`` turns the logits of each segment into a softmax over all classes
of the model, so the values of a segment sum to 1, before the species list applies.
Which models allow it is in the table above. The example needs TensorFlow
(:ref:`installation-extras`):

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

.. versionadded:: 1.0.0
   ``apply_softmax``.

.. _scores-thresholds:

Set thresholds
--------------

``default_confidence_threshold`` is the lowest value a class needs in a segment: a
value equal to it or above is kept. ``None`` sets no default threshold.
``custom_confidence_thresholds`` maps labels to thresholds that replace the default
for those classes. Its keys must match labels of the model's ``species_list`` exactly,
in the language the model was loaded with (:ref:`species-lists-filter`).

A threshold is compared with whatever the result holds, a score, a logit or a softmax
value, and there is no range check: 0.5 meant as a score is accepted for logits without
a warning.

.. warning::

   Perch v2's default threshold of 0.1 is a logit: it equals a score of about 0.525, so
   a default ``predict`` of the example recording keeps every slot. Pass
   ``apply_sigmoid=True`` to compare scores, or give the thresholds as logits
   (:ref:`perch-scores`).

.. _scores-top-k:
.. _scores-combine:

Limit the classes per segment
-----------------------------

In each segment birdnet masks every class that is not in ``custom_species_list`` or
whose value is below its threshold, then fills the ``top_k`` slots with the best of the
rest. A segment therefore yields from 0 to ``top_k`` detections: ``top_k`` never brings
back a class the threshold masked.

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

The Dark-eyed Junco, best in this segment at 0.819, is not in the list, and the House
Finch at 0.537 misses its threshold of 0.6, so two classes fill the three slots.

* ``top_k`` is a Python ``int`` from 1 to the model's number of classes, so the default
  5 fails for a custom classifier with fewer classes.
* ``top_k=None`` keeps every class that passes, in arrays as wide as the segment with
  the most detections needs. With ``default_confidence_threshold=None`` and no species
  list or per-class thresholds, the result holds the value of every class in every
  segment.
* The slots of a segment are in no particular order (:ref:`results-arrays`).

.. versionchanged:: 1.7.0
   With ``top_k=None`` the arrays were as wide as the class list.

.. _scores-transfer:

Choose thresholds per model
---------------------------

A threshold belongs to one model file, with its release, precision and backend, and to
one set of score options. Choose it again when any of them changes. In the segment from
60 to 63 s, BirdNET 3.0 scores the Blue Jay 0.812 and BirdNET 2.4 0.023; the files of
one model score the same audio differently (:ref:`faq-score-differences`); and a
new release changes the scores, as in :ref:`birdnet 1.5.0 <changelog-v1-5-0>`
(:ref:`upgrading-find`).
