Species lists and languages
===========================

A model names each of its classes with a label, such as
``Cyanocitta cristata_Blue Jay``, in the language you load it with. Species lists and
per-species thresholds match these labels as exact strings: a label that another
language, model or version writes differently raises :exc:`ValueError` with
:errmsg:`species '…' is not available in the model`. This page describes the labels and
languages of each model, and how to build a species list that matches them.

.. _species-lists-labels:

Read the labels of a model
--------------------------

A model's :attr:`~birdnet.AcousticModelV3_0.species_list` holds its labels in the order
of its outputs: the label at position ``i`` names output ``i``, in every language and
with every backend. It is an ordered set: ``in`` tests for a label, ``index`` returns a
label's position, and ``species_list[i]`` returns the label at position ``i``.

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

A prediction result uses the same positions: its
:attr:`~birdnet.AcousticPredictionResultBase.species_ids` index its
:attr:`~birdnet.AcousticPredictionResultBase.species_list`, a NumPy string array of all
the model's labels in the model's order.

The labels of BirdNET 3.0, BirdNET 2.4 and the geo model, which predicts the species
expected at a location and week, join a scientific name and a common name with ``_``:

* Each label holds exactly one ``_``, in every language of this release's label files,
  so ``label.split("_", 1)`` returns the two names.
* The scientific name is the same in every language, and no two labels of a model share
  one, so it identifies a class within a model. The common name is in the language
  chosen with ``lang``.
* Some species carry their scientific name twice, such as
  ``Tanna viridis_Tanna viridis``.
* The classes that are not species carry their English name first: ``Engine_Engine``,
  or ``Engine_Motor`` in German. :ref:`The models reference <models-classes>` lists
  them.

Perch v2 labels are scientific names and sound class names, without a common name or a
language. Some sound class names contain ``_`` themselves, such as ``Acoustic_guitar``
(:ref:`perch-labels`). A custom model's labels are the lines of its species list file
(`Write a species list file`_).

Labels change between models. The 2.4 geo model has exactly the labels of BirdNET 2.4,
in the same order. BirdNET 3.0 has 5,128 of the 6,522 labels of BirdNET 2.4, and the
3.0 geo model 10,750 of the 11,725 labels of BirdNET 3.0, counted in ``en_us``.
`Move a list to another model`_ shows how to match the others.

.. _species-lists-languages:

Choose a language
-----------------

``lang``, a keyword argument of :func:`birdnet.load`, chooses the language of the
common names, for an acoustic model and a geo model alike. It defaults to ``"en_us"``.
A class keeps its position in every language, so its label in another language is the
label at the same position:

.. code-block:: python

   import birdnet

   english = birdnet.load("acoustic", "3.0", "onnx")
   german = birdnet.load("acoustic", "3.0", "onnx", lang="de")
   i = english.species_list.index("Cyanocitta cristata_Blue Jay")
   print(german.species_list[i])

.. code-block:: text

   Cyanocitta cristata_Blauhäher

Each model version has its own languages:

.. bn-languages::

In code they are :data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4` and
:data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`. :func:`~birdnet.load` raises
:exc:`ValueError` for a code the version does not have, such as ``lang="it"`` for a 3.0
model: :errmsg:`Language '…' is not supported by model v…. Available languages are: …`.
:func:`~birdnet.load_custom` and :func:`~birdnet.load_perch_v2` take no ``lang``.

.. _species-lists-fallbacks:

Check how complete a language is
--------------------------------

Every label carries a common name. Where a language has no name for a class, the label
silently carries another one:

* BirdNET 3.0 takes the name from the language's column of its label file. For
  ``pt_pt``, ``es_ec``, ``es_es``, ``es_mx`` and ``zh`` it reads the base language's
  column next (``pt``, ``es``, and for ``zh`` the file's other Chinese column), and the
  English name last.
* The 3.0 geo model takes the name from its taxonomy, and the English name where the
  taxonomy has none. For ``pt_pt``, ``es_ec``, ``es_es`` and ``es_mx`` the taxonomy
  itself holds the English name of many classes that ``pt`` or ``es`` name, so 1,118
  (``pt_pt``) to 1,852 (``es_ec``) of the 14,082 labels are in English where the base
  language has a name of its own (:ref:`known-limitations-geo-regional-languages`).
* The 2.4 models read the names from the label files of their download. Apart from
  ``en_uk``, 12 of these files have more than 5,000 of their 6,522 labels in English,
  equal to the ``en_us`` label: ``af``, ``ar``, ``da``, ``fi``, ``hu``, ``it``, ``ko``,
  ``pt``, ``ro``, ``sl``, ``th`` and ``zh``.

.. versionchanged:: 1.5.1
   BirdNET 3.0 reads the base language before English for ``pt_pt``, ``es_ec``,
   ``es_es``, ``es_mx`` and ``zh``, so species lists and per-species thresholds written
   with the earlier labels of these languages no longer match.

The counts above come from the label files of this release. To check a language
yourself, compare its labels with those of ``en_us`` position by position: an equal
label carries the English name, because the language has none or uses the same one.

.. code-block:: python

   import birdnet

   english = birdnet.load("acoustic", "3.0", "onnx").species_list
   for lang in ("de", "pt_pt"):
     labels = birdnet.load("acoustic", "3.0", "onnx", lang=lang).species_list
     same = sum(a == b for a, b in zip(labels, english))
     print(lang, same, "of", len(labels), "labels equal the en_us label")

.. code-block:: text

   de 1126 of 11725 labels equal the en_us label
   pt_pt 2403 of 11725 labels equal the en_us label

One label file is repaired as birdnet reads it: the Polish file of the 2.4 models
(``lang="pl"``) repeats a label at line 3214, where the English file names
*Lichmera limbata*. birdnet uses the English label there,
``Lichmera limbata_Indonesian Honeyeater``, and logs a warning at every load
(:ref:`logging-see-records`): :errmsg:`Label file '…' of the … repeats '…' at line …;
the English label '…' is used there.` :ref:`The cache reference <cache-label-check>`
describes how birdnet checks every label file it loads.

.. versionchanged:: 1.4.0
   The Polish 2.4 label file is repaired when it is read, so ``predict`` works with
   ``lang="pl"``.

.. _species-lists-filter:

Restrict a prediction to species
--------------------------------

``custom_species_list`` keeps the classes it names and masks the others in every
segment. :meth:`~birdnet.AcousticModelV3_0.predict`,
:meth:`~birdnet.AcousticModelV3_0.predict_arrays` and
:meth:`~birdnet.AcousticModelV3_0.predict_session` of every acoustic model take it.
Build it from the model's own labels, so that it is in the model's language and
version. The example looks the species up by scientific name in a model loaded in
German:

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

It prints the number of detections of each species:

.. code-block:: text

   species_name
   Cyanocitta cristata_Blauhäher            14
   Cardinalis cardinalis_Rotkardinal         9
   Poecile atricapillus_Schwarzkopfmeise     5
   Name: count, dtype: int64

The rules of ``custom_species_list``:

* A ``str`` or a :class:`pathlib.Path` is the path of a species list file, never a
  label. ``custom_species_list="Cyanocitta cristata_Blue Jay"`` looks for a file of
  that name and raises :exc:`ValueError`.
* Any other collection, such as a list, a set or a tuple, holds the labels. A generator
  is not a collection and raises :exc:`TypeError`, and so does an entry that is not a
  ``str``.
* Each label must equal a label of the model's ``species_list``, character for
  character. A label that another language or model version writes differently, a
  label with a space at its end, or a scientific name alone raises :exc:`ValueError`
  with :errmsg:`species '…' is not available in the model`. The message names the
  first label that fails, in the order of the list or the file.
* A label may appear more than once.
* birdnet checks the list in your own process when the session is created, so
  ``predict`` raises before it starts any process.

.. warning::

   An empty collection keeps every class, as ``None`` does. Check a list your code
   computes before you pass it, so that an empty one does not lift the filter.

The list masks classes without removing them: ``top_k`` and the thresholds apply to the
classes it keeps (:ref:`scores-combine`), and the result keeps every label in its
``species_list`` and ``n_species``. The keys of ``custom_confidence_thresholds`` must
match labels in the same way (:ref:`scores-thresholds`). A location filter takes the
list from the geo model's species at a location and week, :ref:`for BirdNET 3.0
<location-filter-3-0>` and :ref:`for BirdNET 2.4 <location-filter-2-4>`.

.. _species-lists-files:

Write a species list file
-------------------------

A species list file holds one label per line, encoded in UTF-8. Pass its path as
``custom_species_list``. To write one from a list of labels, join them with line feeds
and write the text as UTF-8, as the script in `Move a list to another model`_ does.

birdnet removes the whitespace at the start and the end of the whole file and splits the
rest into lines with :meth:`str.splitlines`, so ``\n``, ``\r\n`` and ``\r`` all end a
line. Each line is then a label exactly as it stands, so these fail the check against
the model's labels:

* a space at the end of any line but the last;
* an empty line between two labels, which is read as the label ``''``;
* a byte order mark at the start of the file, as in a file saved as "UTF-8 with BOM";
* the last line, when its label ends in whitespace itself and loses it: the 2.4 ``es``
  label of *Horornis canturians* ends in a no-break space.

A repeated line counts once. Two kinds of file raise :exc:`ValueError`:

* a file that cannot be read, because it is missing, a folder or not UTF-8, with
  :errmsg:`Failed to read species list from '…'. Ensure it is a valid text file.` and
  the original error chained as its cause;
* a file without a label, with :errmsg:`Species list '…' is empty!`.

The repository's :repo:`example/species_list.txt` is such a file: 48 labels of
BirdNET 2.4 in ``en_us``, six of which BirdNET 3.0 names differently.

:func:`~birdnet.load_custom` reads the species list file of a custom model by the same
rules, but there a missing file or a folder raises :exc:`ValueError` with
:errmsg:`Species list file '…' does not exist!`. Each line of that file names one output
of the model, so a repeated line leaves the list one label short
(:ref:`custom-classifiers-labels`).

.. _species-lists-raven:

Use a Raven label file
----------------------

A file named exactly ``label_names.csv``, the label file of a Raven export from
BirdNET-Analyzer, is read as CSV with one row per class: an id and a label, of which
birdnet keeps the label. This holds for ``custom_species_list`` and for the species
list of :func:`~birdnet.load_custom`.

* The name is compared case-sensitively: a ``Label_Names.csv`` is read as a plain
  species list file, so each of its lines, id included, is a label.
* The file is read as UTF-8, or as cp1252 when it is not valid UTF-8.
* Empty rows are skipped. A row with more or fewer than two fields raises the
  :exc:`ValueError` of a file that cannot be read (`Write a species list file`_), with
  a :exc:`ValueError` as its cause: :errmsg:`'…' is not a Raven label file: expected
  rows of an id and a label.`
* A label that contains a comma must be in double quotes, by the rules of CSV.

.. versionchanged:: 1.2.0
   ``label_names.csv`` is read as rows of an id and a label.

.. _species-lists-match:

Move a list to another model
----------------------------

A list written for one model fails on another wherever the two name a species
differently. Match it to the new model's labels by scientific name first and, for a
list in ``en_us``, by English name for the rest. The example moves the repository's
2.4 list, :repo-raw:`species_list.txt <example/species_list.txt>`, to BirdNET 3.0 and
writes the result to a new file. Save the list in the folder you run the script from:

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

Four species have a new English name and two a new genus, so neither name alone finds
all six. A match by name does not prove that both models mean the same species: check
the lines it prints.

English names are unique in BirdNET 2.4 and BirdNET 3.0, but the 3.0 geo model gives 13
of them to two species each, so match against its labels by scientific name only.
:ref:`The location filter for BirdNET 3.0 <location-filter-3-0>` matches the geo
model's species with an acoustic model's.

.. _species-lists-commas:

Handle labels with commas
-------------------------

Split a label at its ``_``, never at a comma, and read birdnet's CSV exports with a CSV
parser: they enclose labels that contain a comma in double quotes (:ref:`acoustic CSV
<result-formats-csv>`, :ref:`geo CSV <result-formats-geo>`). In a species list file a
comma is part of the label; in a ``label_names.csv`` the label needs double quotes
(`Use a Raven label file`_).

No label of an official model contains a double quote. No ``en_us`` label contains a
comma, but some labels in other languages do, such as
``Molothrus ater_Коровий трупиал, буроголовый желтушник`` of the 3.0 geo model in
``ru``. Counted in the label files of this release:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Model
     - Labels with a comma
   * - BirdNET 2.4 and the 2.4 geo model
     - ``pl`` 1, ``ru`` 8, ``th`` 16
   * - The 3.0 geo model
     - ``ru`` 10, ``lt`` 2, and 1 each in ``ca``, ``cy``, ``de``, ``es``, ``fi``,
       ``fr``, ``pl`` and ``pt``
   * - BirdNET 3.0 and Perch v2
     - none
