Species lists and languages
===========================

A model names each of its classes with a label, such as
``Cyanocitta cristata_Blue Jay``, in the language you load it with. Species lists and
per-species thresholds match these labels as exact strings, so build them from the
model's own labels.

.. _species-lists-labels:

Read the labels of a model
--------------------------

.. code-block:: python

   import birdnet

   model = birdnet.load("acoustic", "3.0", "onnx")
   labels = model.species_list
   print(model.n_species, labels[0])

   label = "Cyanocitta cristata_Blue Jay"
   print(label in labels, labels.index(label))
   scientific, common = label.split("_", 1)
   print(scientific, "|", common)

.. code-block:: text

   11725 Abeillia abeillei_Emerald-chinned Hummingbird
   True 3205
   Cyanocitta cristata | Blue Jay

:attr:`~birdnet.AcousticModelV3_0.species_list` is an ordered set of the labels in the
order of the model's outputs, in every language and with every backend.

* The labels of BirdNET 3.0, BirdNET 2.4 and the geo models, which predict the species
  expected at a location and week, join a scientific and a common name with exactly one
  ``_``. The scientific name identifies a class in every language; the common name
  follows ``lang``.
* The classes that are not species carry their English name first, as in
  ``Engine_Motor`` in German (:ref:`models-classes`).
* Perch v2 labels are scientific names and sound class names (:ref:`perch-labels`).
* Some labels in languages other than ``en_us`` contain a comma: split a label at its
  ``_``, never at a comma, and read birdnet's CSV exports with a CSV parser.

.. _species-lists-languages:

Choose a language
-----------------

``lang``, a keyword argument of :func:`birdnet.load`, chooses the language of the common
names and defaults to ``"en_us"``. A class keeps its position in every language:

.. code-block:: python

   import birdnet

   english = birdnet.load("acoustic", "3.0", "onnx")
   german = birdnet.load("acoustic", "3.0", "onnx", lang="de")
   i = english.species_list.index("Cyanocitta cristata_Blue Jay")
   print(german.species_list[i])

.. code-block:: text

   Cyanocitta cristata_Blauhäher

Each model version has its own languages (:data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4`,
:data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`); another code raises :exc:`ValueError`.
:func:`~birdnet.load_custom` and :func:`~birdnet.load_perch_v2` take no ``lang``.

.. bn-languages::

.. _species-lists-fallbacks:

Check how complete a language is
--------------------------------

Where a language has no name for a class, its label silently carries another one:

* BirdNET 3.0 reads ``pt_pt``, ``es_ec``, ``es_es``, ``es_mx`` and ``zh`` from the base
  language next (``pt``, ``es``, the other Chinese column), and English last.
* The 4.0 geo model reads the same base languages next, and English last: in every
  language but ``en_us``, between 3,607 (``cs``) and 9,159 (``cy``) of its 17,612
  labels are English.
* The 3.0 geo model falls back to English, in ``pt_pt``, ``es_ec``, ``es_es`` and
  ``es_mx`` also for many classes that the base language names: prefer ``pt`` or
  ``es`` for the geo 3.0 model.
* In the 2.4 models, 12 languages have more than 5,000 of their 6,522 labels in English:
  ``af``, ``ar``, ``da``, ``fi``, ``hu``, ``it``, ``ko``, ``pt``, ``ro``, ``sl``,
  ``th`` and ``zh``.

.. versionchanged:: 1.5.1
   BirdNET 3.0 reads the base language before English for ``pt_pt``, ``es_ec``,
   ``es_es``, ``es_mx`` and ``zh``, so species lists and per-species thresholds written
   with the earlier labels of these languages no longer match.

The Polish 2.4 label file repeats a label at line 3214: birdnet uses the English label,
``Lichmera limbata_Indonesian Honeyeater``, and logs a warning at every load.

.. versionchanged:: 1.4.0
   The Polish 2.4 label file is repaired when it is read, so ``predict`` works with
   ``lang="pl"``.

.. _species-lists-filter:

Restrict a prediction to species
--------------------------------

``custom_species_list`` of every acoustic ``predict``, ``predict_arrays`` and
``predict_session`` keeps the classes it names and masks the others. Build it from the
model's own labels, here by scientific name in German:

.. code-block:: python

   import birdnet

   WANTED = ["Poecile atricapillus", "Cyanocitta cristata", "Cardinalis cardinalis"]

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx", lang="de")
     by_scientific = {label.split("_", 1)[0]: label for label in model.species_list}
     missing = [name for name in WANTED if name not in by_scientific]
     if missing:
       raise SystemExit(f"Not in this model: {missing}")
     species = [by_scientific[name] for name in WANTED]
     result = model.predict("soundscape.wav", custom_species_list=species)
     print(result.to_dataframe()["species_name"].value_counts())

.. code-block:: text

   species_name
   Cyanocitta cristata_Blauhäher            14
   Cardinalis cardinalis_Rotkardinal         9
   Poecile atricapillus_Schwarzkopfmeise     5
   Name: count, dtype: int64

* A ``str`` or a :class:`pathlib.Path` is the path of a species list file, never a
  label. Any other collection, such as a list or a set, holds the labels.
* Each label must equal a label of the model's ``species_list`` character for
  character, or ``predict`` raises :exc:`ValueError`.
* ``top_k`` and the thresholds apply to the classes the list keeps
  (:ref:`scores-combine`).

.. warning::

   An empty collection keeps every class, as ``None`` does. Check a list your code
   computes before you pass it, so that an empty one does not lift the filter.

:doc:`/guides/location-filter` builds the list from the species expected at a place and
week.

.. _species-lists-files:

Write a species list file
-------------------------

A species list file, such as :repo:`example/species_list.txt`, holds one label per line,
encoded in UTF-8; a byte order mark ("UTF-8 with BOM") at its start is skipped. Each
line is a label exactly as it stands, so a space at the end of a line other than the
last or an empty line between two labels fails the check. A repeated line counts once.
A file that cannot be read or holds no label raises :exc:`ValueError`.
:func:`~birdnet.load_custom` reads its labels file by the same rules
(:ref:`custom-classifiers-labels`).

.. versionchanged:: 1.7.0
   A byte order mark at the start of the file is skipped; it was read as part of the
   first label.

.. _species-lists-raven:

Use a Raven label file
----------------------

A file named exactly ``label_names.csv``, the label file of a Raven export from
BirdNET-Analyzer, is read as CSV rows of an id and a label, both as a
``custom_species_list`` and by :func:`~birdnet.load_custom`. A label that contains a
comma must be in double quotes.

.. versionchanged:: 1.2.0
   ``label_names.csv`` is read as rows of an id and a label.

.. _species-lists-match:

Move a list to another model
----------------------------

Labels change between models: the 2.4 geo model has the labels of BirdNET 2.4 in the
same order, but BirdNET 3.0 keeps 5,128 of its 6,522 labels, the 3.0 geo model
10,750 of the 11,725 of BirdNET 3.0, and the 4.0 geo model 11,655. Match a list to the new model's labels by
scientific name first and by English name for the rest. The example moves the
repository's 2.4 list, :repo-raw:`species_list.txt <example/species_list.txt>`, to
BirdNET 3.0:

.. code-block:: python

   from pathlib import Path

   import birdnet

   model = birdnet.load("acoustic", "3.0", "onnx")
   by_scientific = {label.split("_", 1)[0]: label for label in model.species_list}
   by_english = {label.split("_", 1)[1]: label for label in model.species_list}

   ported = []
   for label in Path("species_list.txt").read_text(encoding="utf-8").splitlines():
     scientific, english = label.split("_", 1)
     match = by_scientific.get(scientific) or by_english.get(english)
     if match is None:
       print("no match:", label)
     else:
       ported.append(match)
       if match != label:
         print(label, "->", match)
   Path("species_list_3_0.txt").write_text("\n".join(ported), encoding="utf-8")

.. code-block:: text

   Accipiter cooperii_Cooper's Hawk -> Astur cooperii_Cooper's Hawk
   Columba livia_Rock Pigeon -> Columba livia_Rock Dove
   Corvus corax_Common Raven -> Corvus corax_Northern Raven
   Dryobates villosus_Hairy Woodpecker -> Leuconotopicus villosus_Hairy Woodpecker
   Larus argentatus_Herring Gull -> Larus argentatus_European Herring Gull
   Sturnus vulgaris_European Starling -> Sturnus vulgaris_Common Starling

A match by name does not prove that both models mean the same species: check the lines
it prints. The 3.0 geo model gives 13 English names to two species each, so match
against its labels by scientific name only (:ref:`location-filter-3-0`).
