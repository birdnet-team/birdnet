Perch v2
========

Perch v2 is a bioacoustics model by Google that identifies species and other sounds.
Load it with :func:`~birdnet.load_perch_v2`; its ``predict`` methods return logits by
default, not scores between 0 and 1.

.. _perch-requirements:

Check the requirements
----------------------

Perch v2 runs on TensorFlow 2.20 or newer (``birdnet[tf]``, :ref:`installation-extras`),
and not on an Intel Mac. :func:`~birdnet.load_perch_v2` checks both before it downloads
anything (:ref:`loading-check-order`). It has one backend:

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices

.. _perch-load:

Load and run the model
----------------------

.. code-block:: python

   import birdnet

   DEVICE = "CPU"  # or "GPU", for the build and the analysis alike

   if __name__ == "__main__":
     model = birdnet.load_perch_v2(DEVICE)
     result = model.predict("soundscape.wav", device=DEVICE, apply_sigmoid=True)
     result.to_csv("results/perch.csv")

* The ``device`` of ``load_perch_v2``, ``"CPU"`` (the default) or ``"GPU"``, chooses
  one of two builds, which the first call for it downloads (:ref:`model-cache-fill`).
* An analysis runs on the ``device`` of its own call, ``"CPU"`` by default, so pass
  the same one (:ref:`backends-device`, :ref:`gpus-geo-perch`).
* The model analyzes segments of 5 s: its methods take no ``segment_size_s``, and
  ``overlap_duration_s`` must be below 5 s.

.. versionchanged:: 1.1.0
   ``device`` of ``load_perch_v2`` defaults to ``"CPU"``.

.. bn-model-facts::
   :models: AcousticModelPerchV2
   :rows: version, classes, sample-rate, segment, embeddings

The API reference lists :ref:`how its methods differ
<acoustic-model-perch-v2-differences>` from those of the BirdNET models.

.. _perch-scores:

Choose logits, scores or softmax values
---------------------------------------

By default the ``predict`` methods pass the model's logits on unchanged, so
:attr:`~birdnet.AcousticPredictionResultBase.species_probs`, the ``confidence`` column
and the default threshold of 0.1 are logits too:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelPerchV2
   :parameters: apply_sigmoid, sigmoid_sensitivity, apply_softmax,
      default_confidence_threshold

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_perch_v2()
     options = {
       "logits": {},
       "sigmoid": {"apply_sigmoid": True},
       "softmax": {"apply_softmax": True},
     }
     for name, kwargs in options.items():
       result = model.predict("soundscape.wav", top_k=3, **kwargs)
       rows = result.to_structured_array()
       print(name, len(rows))
       for row in rows[rows["start_time"] == 60]:
         print(" ", row["species_name"], round(float(row["confidence"]), 6))

.. code-block:: text

   logits 72
     Cyanocitta cristata 12.344622
     Junco hyemalis 12.204552
     Haemorhous mexicanus 9.263124
   sigmoid 72
     Cyanocitta cristata 0.999996
     Junco hyemalis 0.999995
     Haemorhous mexicanus 0.999905
   softmax 34
     Cyanocitta cristata 0.445763
     Junco hyemalis 0.387501

* **Logits**, the default. For a threshold on a score ``p``, pass the logit
  ``log(p / (1 - p))``: 0 for 0.5, about 2.2 for 0.9.
* **Scores**, with ``apply_sigmoid=True``. ``sigmoid_sensitivity`` shifts the logits
  before this sigmoid.
* **Softmax values**, with ``apply_softmax=True``, not combined with
  ``apply_sigmoid=True``. The values of each segment sum to 1 over all classes
  (:ref:`scores-per-model`).

.. versionchanged:: 1.4.0
   ``apply_sigmoid=True`` needs no ``sigmoid_sensitivity``: its default ``None`` means
   1.0.

.. _perch-labels:

Read the labels
---------------

Perch v2 has one set of labels and no ``lang``. A species is named by its scientific
name alone, such as ``Cyanocitta cristata``, and a sound class by its FSD50K name, with
``_`` between the words, such as ``Acoustic_guitar``:

.. code-block:: python

   import birdnet

   model = birdnet.load_perch_v2()
   labels = model.species_list
   print(model.n_species, labels[0], labels.index("Cyanocitta cristata"))

   sounds = [label for label in labels if " " not in label]
   print(len(sounds), sounds[:3])

   birdnet_24 = ["Cyanocitta cristata_Blue Jay", "Accipiter cooperii_Cooper's Hawk"]
   names = [label.split("_", 1)[0] for label in birdnet_24]
   print([name for name in names if name not in labels])

.. code-block:: text

   14795 Abavorana luctuosa 3799
   198 ['Accelerating_and_revving_and_vroom', 'Accordion', 'Acoustic_guitar']
   ['Accipiter cooperii']

Species labels are two words and sound class labels contain no space, so
``" " in label`` tells them apart. Species lists and per-class thresholds name these
labels exactly, and Perch v2 may spell a scientific name differently from BirdNET:
``Astur cooperii`` where BirdNET 2.4 has ``Accipiter cooperii``
(:ref:`species-lists-match`).

.. _perch-embeddings:

Compute embeddings
------------------

``encode``, ``encode_arrays`` and ``encode_session`` work as for the BirdNET models,
with one embedding per 5 s segment (:doc:`/guides/embeddings`).
