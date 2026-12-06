Limit an analysis to a location
===============================

An acoustic model scores every class it knows, wherever a recording was made. To keep
only the species expected at the place and week of a recording, ask the geo model, which
predicts the species expected at a location and week, and pass the labels it keeps as
the acoustic model's ``custom_species_list``. birdnet has no single call for both steps.
The 2.4 labels work as they are when both models use the same ``lang``; the 3.0 labels
must be matched first.

.. _location-filter-3-0:

Filter a BirdNET 3.0 analysis
-----------------------------

The geo and the acoustic 3.0 model name some species differently, and the geo model has
species that the acoustic model lacks. Passed as they are, its labels make ``predict``
raise :exc:`ValueError` with :errmsg:`species '…' is not available in the model`
(:ref:`known limitation <known-limitations-geo-species>`).

Save this script as ``location_filter.py``. Its function ``match_labels`` turns geo
labels into acoustic labels, and the other BirdNET 3.0 scripts on this page import it,
so keep them in the same folder.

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

It prints the number of classes the geo model expects, how many of them the list keeps,
and the number of detections:

.. code-block:: text

   467 expected, 367 in BirdNET 3.0
   86 detections

``match_labels`` looks each geo label up among the acoustic labels by scientific name
and, where that fails, by English name (:ref:`species-lists-match`). It skips an
English name that the geo model gives to two species, and drops a label that matches
neither way.

In this run the geo model expects 467 classes in week 20 at latitude 42.5, longitude
-76.45. Of these, 362 have the same label in BirdNET 3.0, four match by scientific name
and one, the Winter Wren, by English name. The other 100 are insects, amphibians and
mammals that match no class of BirdNET 3.0. The filter keeps all 86 detections of an
unfiltered run, since every species detected in the recording is expected there.

The script stops when the list is empty, because an empty collection keeps every class
(:ref:`species-lists-filter`, :ref:`known limitation
<known-limitations-empty-species-set>`). To use a list again later, write it to a
species list file (:ref:`species-lists-files`).

.. versionchanged:: 1.5.0
   The acoustic 3.0 labels come from the model's own label file instead of the taxonomy
   shared with the geo model, so the two 3.0 models can name a species differently.

Perch v2 names a species by its scientific name alone, so look up the part of each geo
label before its first ``_`` among the Perch v2 labels (:ref:`perch-labels`). Of the
14,082 labels of the 3.0 geo model, 12,223 match a label of the Perch v2 CPU build that
way.

.. _location-filter-2-4:

Filter a BirdNET 2.4 analysis
-----------------------------

The geo 2.4 model has the labels of BirdNET 2.4, in the same order and in every
language, so the labels it keeps restrict a 2.4 analysis as they are when both models
are loaded with the same ``lang``. This script writes them to a species list file with
:meth:`~birdnet.GeoPredictionResult.to_txt` and passes the file's path.

Before you run it:

* create the folder ``results``: ``to_txt`` does not create it;
* install ``birdnet[tf]`` (:ref:`installation-extras`): both models run on the ``tf``
  backend with its default library, which needs TensorFlow.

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

Without the list, the same run also reports seven detections of five classes that the
geo model does not expect there in week 20: two each of Merlin and ``Engine_Engine``,
and one each of Chestnut-winged Cuckoo, Pygmy Nuthatch and Hawfinch. To keep
``Engine_Engine``, see `Keep the sound classes`_.

:meth:`~birdnet.GeoPredictionResult.to_set` returns the same labels as a set, which
``custom_species_list`` takes as well. The two differ when the geo model keeps no class:
the empty set lifts the filter, while the file then holds no label and ``predict``
raises :exc:`ValueError` with :errmsg:`Species list '…' is empty!`.
``custom_species_list`` reads a file as UTF-8, so leave the ``encoding`` of ``to_txt``
at its default.

.. _location-filter-sound-classes:

Keep the sound classes
----------------------

A location filter also removes the classes that are not species, such as engines and
sirens, although they can be heard anywhere (:issue:`6`):

* The geo 3.0 model has species only, so its list never holds any of the 16 sound
  classes of BirdNET 3.0. People and dogs are species in both 3.0 models
  (``Homo sapiens_Human``, ``Canis familiaris_Domestic Dog``), so the list holds them
  only where the geo model expects them.
* The geo 2.4 model has the 11 classes of BirdNET 2.4 that are not species, but scores
  them far below the default ``min_confidence`` of 0.03 (:ref:`geo-threshold`), so its
  list leaves them out.

Add the classes your analysis must keep from the acoustic model's own labels
(:ref:`the models reference <models-classes>` lists them for each model). Such a class
carries its English name before the ``_`` in every language, as in ``Engine_Motor`` in
German (:ref:`species-lists-labels`), so this script selects the classes by that name:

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

The list holds the 367 matched species and the three sound classes. For BirdNET 2.4,
put its own class names in ``SOUNDS``, such as ``Human vocal`` or ``Noise``.

Passing ``min_confidence=0.0`` to the geo model is no remedy: it keeps every class, so a
2.4 list then restricts nothing, and a 3.0 list holds every species the two models share
but still no sound class.

.. _location-filter-languages:

Use another language
--------------------

For BirdNET 2.4, load both models with the same ``lang``. For BirdNET 3.0, match in
``en_us`` and translate the result. The English-name step of ``match_labels`` needs
English names, and in every language the two 3.0 models take their common names from
different sources (:ref:`species-lists-fallbacks`).

A class keeps its position in every language (:ref:`species-lists-languages`), so this
script matches with a model loaded in ``en_us`` and takes the label at the same position
from one loaded in German:

.. code-block:: python

   import birdnet

   from location_filter import match_labels

   if __name__ == "__main__":
     geo = birdnet.load("geo", "3.0", "onnx")
     english = birdnet.load("acoustic", "3.0", "onnx")
     german = birdnet.load("acoustic", "3.0", "onnx", lang="de")
     expected = geo.predict(42.5, -76.45, week=20).to_set()
     species = [
       german.species_list[english.species_list.index(label)]
       for label in match_labels(expected, geo, english)
     ]
     if not species:
       raise SystemExit("No species to keep: an empty list would keep every class.")
     result = german.predict("soundscape.wav", custom_species_list=species)
     print(result.to_dataframe()["species_name"].value_counts().head(3))

.. code-block:: text

   species_name
   Haemorhous mexicanus_Hausgimpel    36
   Cyanocitta cristata_Blauhäher      14
   Junco hyemalis_Winterammer         11
   Name: count, dtype: int64

.. _location-filter-weeks:

Analyze recordings from many weeks
----------------------------------

A session keeps its species list for its whole life:
:meth:`~birdnet.AcousticModelV3_0.predict_session` takes ``custom_species_list``, and
the session's ``run`` takes only the inputs. Recordings from several weeks or places
therefore need one of three approaches:

* **One list per week.** Group the recordings by place and week and run one analysis
  for each group. Each list fits its recordings, but each ``predict`` starts and stops
  its processes again.
* **One list for the deployment.** Join the lists of the weeks it spans, or predict for
  the whole year with ``week=None``: one run, and a looser filter. With the default
  ``year_round_aggregation="max"``, the 3.0 geo model keeps a class for the whole year
  when it keeps it in at least one week (:ref:`geo-weeks`).
* **No list.** Analyze once without a list and drop the rows of species not expected
  afterwards, which lets you change the filter without a new run. Dropping rows cannot
  refill slots: in a segment where unexpected classes took some of the ``top_k`` slots,
  you can keep fewer detections than a run with the list gives (:ref:`scores-combine`).

This script takes the first approach and writes one CSV file per group into the folder
``results``. Before you run it:

* create the folder ``results``:
  :meth:`~birdnet.AcousticPredictionResultBase.to_csv` does not create it;
* replace the entries of ``RECORDINGS`` with your files, each with its place and its
  week, which :ref:`Species by location <geo-weeks>` shows how to count from a date.

.. code-block:: python

   import birdnet

   from location_filter import match_labels

   # Latitude, longitude and week of each recording.
   RECORDINGS = {
     "recordings/site-a.wav": (42.5, -76.45, 20),
     "recordings/site-b.wav": (42.5, -76.45, 24),
   }

   if __name__ == "__main__":
     geo = birdnet.load("geo", "3.0", "onnx")
     acoustic = birdnet.load("acoustic", "3.0", "onnx")
     groups = {}
     for path, place in RECORDINGS.items():
       groups.setdefault(place, []).append(path)
     with geo.predict_session() as session:
       for (latitude, longitude, week), paths in groups.items():
         expected = session.run(latitude, longitude, week=week).to_set()
         species = match_labels(expected, geo, acoustic)
         if not species:
           raise SystemExit(f"No species to keep in week {week}.")
         result = acoustic.predict(paths, custom_species_list=species)
         result.to_csv(f"results/{latitude}_{longitude}_{week}.csv", silent=True)
         n_detections = len(result.to_dataframe())
         print(f"week {week}: {len(species)} species, {n_detections} detections")

It prints a line for each group. In this run both files were copies of the example
recording:

.. code-block:: text

   week 20: 367 species, 86 detections
   week 24: 344 species, 86 detections
