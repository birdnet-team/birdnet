Limit an analysis to a location
===============================

To keep only the species expected at the place and week of a recording, ask the geo
model, which predicts the species expected at a location and week, and pass the labels
it keeps as the acoustic model's ``custom_species_list``.

.. _location-filter-4-0:

Filter a BirdNET 3.0 analysis with the geo 4.0 model
----------------------------------------------------

The geo 4.0 model has a class for 11,655 of the 11,709 species of BirdNET 3.0, under the
same label in every language. :meth:`~birdnet.AcousticModelV3_0.species_list_for` turns
its prediction into the labels of BirdNET 3.0:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     geo = birdnet.load("geo", "4.0", "onnx")
     acoustic = birdnet.load("acoustic", "3.0", "onnx")
     expected = geo.predict(42.5, -76.45, week=20, min_confidence=0.1)
     species = acoustic.species_list_for(expected)
     print(len(expected.to_set()), "expected,", len(species), "in BirdNET 3.0")
     if not species:
       raise SystemExit("No species to keep: an empty list would keep every class.")
     result = acoustic.predict("soundscape.wav", custom_species_list=species)
     print(len(result.to_dataframe()), "detections")

.. code-block:: text

   280 expected, 223 in BirdNET 3.0
   84 detections

``min_confidence=0.1`` is the threshold that the model's authors recommend for a
species list (:ref:`geo-threshold`). Keeping only the geo labels that BirdNET 3.0 also
has would lose some classes where they occur: the geo 4.0 model divides a few of the
species that BirdNET 3.0 was trained on into several, such as one split since, and
BirdNET 3.0 has one class for all of them. In Utah (39, -113) in week 16 the geo model
keeps ``Cistothorus paludicola_Western Marsh Wren`` and not
``Cistothorus palustris_Eastern Marsh Wren``, which is BirdNET 3.0's only Marsh Wren
class. ``species_list_for`` keeps such a class. It never keeps the sound classes
(`Keep the sound classes`_) or the 54 species of BirdNET 3.0 that the geo model has no
class for.

.. versionchanged:: 1.8.0
   The example uses ``species_list_for``. It kept the geo labels that BirdNET 3.0 also
   has, which dropped the Marsh Wren in Utah and the Willet in North Dakota.

.. _location-filter-3-0:

Filter a BirdNET 3.0 analysis
-----------------------------

The two 3.0 models name some species differently, and the geo model has species that
the acoustic model lacks. Passed as they are, its labels make ``predict`` raise
:exc:`ValueError`. Save this script as ``location_filter.py``: the other BirdNET 3.0
scripts on this page import its ``match_labels``.

.. code-block:: python

   from collections import Counter

   import birdnet


   def match_labels(labels, geo, acoustic):
     by_scientific = {label.split("_", 1)[0]: label for label in acoustic.species_list}
     by_english = {label.split("_", 1)[1]: label for label in acoustic.species_list}
     # The 3.0 geo model gives some English names to two species.
     english_count = Counter(label.split("_", 1)[1] for label in geo.species_list)
     matched = set()
     for label in labels:
       scientific, english = label.split("_", 1)
       match = by_scientific.get(scientific)
       if match is None and english_count[english] == 1:
         match = by_english.get(english)
       if match is not None:
         matched.add(match)
     return matched


   if __name__ == "__main__":
     geo = birdnet.load("geo", "3.0", "onnx")
     acoustic = birdnet.load("acoustic", "3.0", "onnx")
     expected = geo.predict(42.5, -76.45, week=20).to_set()
     species = match_labels(expected, geo, acoustic)
     print(len(expected), "expected,", len(species), "in BirdNET 3.0")
     if not species:
       raise SystemExit("No species to keep: an empty list would keep every class.")
     result = acoustic.predict("soundscape.wav", custom_species_list=species)
     print(len(result.to_dataframe()), "detections")

.. code-block:: text

   467 expected, 367 in BirdNET 3.0
   86 detections

``match_labels`` looks each geo label up by scientific name and then by English name
(:ref:`species-lists-match`), and drops a label that matches neither way: here 100
insects, amphibians and mammals that match no class of BirdNET 3.0. The script stops on
an empty list, which would keep every class (:ref:`species-lists-filter`).

.. versionchanged:: 1.5.0
   The acoustic 3.0 labels come from the model's own label file instead of the taxonomy
   shared with the geo model, so the two 3.0 models can name a species differently.

.. _location-filter-2-4:

Filter a BirdNET 2.4 analysis
-----------------------------

The geo 2.4 model has the labels of BirdNET 2.4 in the same order, so its labels
restrict a 2.4 analysis as they are. Both models run on ``tf``, which needs
``birdnet[tf]`` (:ref:`installation-extras`).

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     geo = birdnet.load("geo", "2.4", "tf")
     acoustic = birdnet.load("acoustic", "2.4", "tf")
     geo.predict(42.5, -76.45, week=20).to_txt("results/species.txt")
     result = acoustic.predict(
       "soundscape.wav", custom_species_list="results/species.txt"
     )
     print(result.to_dataframe()["species_name"].value_counts())

.. code-block:: text

   species_name
   Haemorhous mexicanus_House Finch               13
   Junco hyemalis_Dark-eyed Junco                  5
   Cyanocitta cristata_Blue Jay                    4
   Poecile atricapillus_Black-capped Chickadee     3
   Spinus tristis_American Goldfinch               3
   Baeolophus bicolor_Tufted Titmouse              1
   Name: count, dtype: int64

:meth:`~birdnet.GeoPredictionResult.to_set` returns the same labels as a set. When the
geo model keeps no class, the empty set lifts the filter, while the empty file makes
``predict`` raise :exc:`ValueError`.

.. _location-filter-sound-classes:

Keep the sound classes
----------------------

A location filter also removes the classes that are not species, such as engines and
sirens, although they can be heard anywhere. The geo 3.0 and 4.0 models have species
only, and the geo 2.4 model scores its sound classes below the default threshold
(:ref:`geo-threshold`). Add the classes your analysis must keep from the acoustic
model's own labels (:ref:`models-classes`), where they carry their English name before
the ``_`` in every language:

.. code-block:: python

   import birdnet

   from location_filter import match_labels

   SOUNDS = {"Engine", "Gun", "Siren"}

   geo = birdnet.load("geo", "3.0", "onnx")
   acoustic = birdnet.load("acoustic", "3.0", "onnx")
   expected = geo.predict(42.5, -76.45, week=20).to_set()
   sounds = {
     label for label in acoustic.species_list if label.split("_", 1)[0] in SOUNDS
   }
   species = match_labels(expected, geo, acoustic) | sounds
   print(len(species), sorted(sounds))

.. code-block:: text

   370 ['Engine_Engine', 'Gun_Gun', 'Siren_Siren']

For BirdNET 2.4, put its own class names in ``SOUNDS``, such as ``Human vocal`` or
``Noise``. ``min_confidence=0.0`` is no remedy: a 2.4 list then restricts nothing, and a
3.0 list still holds no sound class.

.. _location-filter-languages:

Use another language
--------------------

For BirdNET 2.4, load both models with the same ``lang``. For BirdNET 3.0, match in
``en_us``, since ``match_labels`` needs English names, and take the label at the same
position from a model loaded in your language (:ref:`species-lists-languages`). With the
geo 4.0 model, load the acoustic model in your language:
:meth:`~birdnet.AcousticModelV3_0.species_list_for` matches by scientific name, so the
script above keeps the same 223 species whatever the ``lang`` of either model.

.. _location-filter-weeks:

Analyze recordings from many weeks
----------------------------------

:meth:`~birdnet.AcousticModelV3_0.predict_session` keeps its species list for the
session's whole life, so recordings from several weeks or places need one of these:

* **One list per week.** Group the recordings by place and week and run one analysis
  per group.
* **One list for the deployment.** Join the lists of the weeks it spans, or predict
  with ``week=None`` for the whole year (:ref:`geo-weeks`): one run, a looser filter.
* **No list.** Analyze once and drop the rows of species not expected afterwards. In a
  segment where unexpected classes took ``top_k`` slots, this keeps fewer detections
  than a run with the list (:ref:`scores-combine`).
