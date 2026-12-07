Models
======

The facts of the acoustic models BirdNET 3.0, BirdNET 2.4 and Perch v2, and of the two
versions of the geo model, which predicts the species expected at a location and week.
A model version such as BirdNET 3.0 and a birdnet release such as birdnet 1.6.0 are two
different numbers. :doc:`/get-started/choose-a-model` helps you choose.

.. _models-facts:

Model facts
-----------

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2

.. bn-model-facts::
   :models: GeoModelV3_0, GeoModelV2_4
   :rows: version, classes

Version
   What a result records as ``model_version``.

Classes
   The outputs of the official model, species and other classes alike. A custom
   classifier keeps its own count in ``n_species``.

Sample rate
   The rate birdnet resamples every input to.

Segment length, samples per segment
   The audio the model scores at once, as a row of samples, not a spectrogram
   (:ref:`segments-cut`). BirdNET 3.0 has no fixed input length: ``segment_size_s``
   sets it (:ref:`segments-length`), and 3 s is the default. BirdNET 2.4 and Perch v2
   take their length only.

.. _models-classes:

Classes
-------

BirdNET 3.0
   11,709 animal species: 9,788 birds, and insects, amphibians, mammals, fish, reptiles
   and one spider. Its 16 other classes are sounds that are not animals: Aircraft,
   Boat, Chainsaw, Engine, Explosion, Fire, Fireworks, Gun, Hammer, Motor vehicle,
   Music, Power tool, Sawing, Siren, Train and Vehicle horn. People and dogs are species
   classes: ``Homo sapiens_Human`` and ``Canis familiaris_Domestic Dog``.

BirdNET 2.4
   6,511 species, 6,421 of them birds, and 11 classes that are not species: Dog,
   Engine, Environmental, Fireworks, Gun, Human non-vocal, Human vocal, Human whistle,
   Noise, Power tools and Siren.

Perch v2
   14,597 species from iNaturalist 2024 and 198 sound-event classes from FSD50K, such as
   Accordion, Aircraft and Dog.

Geo 3.0
   14,082 species of birds, insects, amphibians and mammals, and no other classes.

Geo 2.4
   The 6,522 classes of BirdNET 2.4, its 11 classes that are not species included.

.. _models-in-code:

Facts in code
-------------

Each row of the tables is a classmethod of the model class, such as
:meth:`~birdnet.AcousticModelV3_0.get_n_classes`, that downloads and loads nothing, so
an application can show the facts before the first download. The geo classes have
:meth:`~birdnet.GeoModelV3_0.get_version`, :meth:`~birdnet.GeoModelV3_0.get_n_classes`
and :meth:`~birdnet.GeoModelV3_0.get_model_type`.

.. versionadded:: 1.4.0
   ``get_n_classes()``, and the names :class:`~birdnet.AcousticModelV3_0` and
   :class:`~birdnet.GeoModelV3_0` in ``birdnet``.

A loaded model, acoustic or geo, adds
:attr:`~birdnet.AcousticModelV3_0.species_list`, the labels in the order of the
model's outputs as an ordered set; :attr:`~birdnet.AcousticModelV3_0.n_species`, the
number of distinct labels; :attr:`~birdnet.AcousticModelV3_0.is_custom_model`; and
:attr:`~birdnet.AcousticModelV3_0.model_path`, the file or SavedModel folder in the
:ref:`model cache <cache-layout>`, or the path given to :func:`~birdnet.load_custom`.

.. _models-birdnet-3-0:

BirdNET 3.0
-----------

Published by the BirdNET team as *BirdNET+ V3.0 Global 12K*. ``birdnet.load("acoustic",
"3.0", backend)`` returns an :class:`~birdnet.AcousticModelV3_0` on ``tf``, ``pb``,
``pt`` and ``onnx``.

* **Segments.** Of any length: ``segment_size_s`` sets it, 3 s by default. The ``pb``
  export takes 3 s only (:ref:`support-matrix-official-limits`).
* **Scores.** The sigmoid is inside the model graph, so it returns scores
  (:ref:`scores-per-model`).
* **Embeddings.** On every backend.
* **Labels.** From the model's own label file, in every language. The geo 3.0 model
  names some species differently (`Geo 3.0`_).
* **Architecture.** The
  `birdnet-V3.0-dev repository <https://github.com/birdnet-team/birdnet-V3.0-dev>`__
  describes it, with its training, code examples and benchmarks.
* **Files.** Release 3.0.1, from
  `Zenodo, DOI 10.5281/zenodo.24362980 <https://doi.org/10.5281/zenodo.24362980>`__.

.. _models-birdnet-2-4:

BirdNET 2.4
-----------

The BirdNET model of June 2023 and the oldest that birdnet offers.
``birdnet.load("acoustic", "2.4", backend)`` returns an
:class:`~birdnet.AcousticModelV2_4` on ``tf`` and ``pb``.

* **Segments.** Always 3 s: its methods take no ``segment_size_s``.
* **Scores.** The model outputs logits, which birdnet's sigmoid turns into scores by
  default (``apply_sigmoid=True``).
* **Embeddings.** On both backends.
* **Labels.** The label files of the geo 2.4 model, in every language.
* **Architecture.** An EfficientNetB0-like backbone of 0.826 GFLOPs on two mel
  spectrograms that the model computes from each segment
  (`architecture notes <https://github.com/birdnet-team/BirdNET-Analyzer/issues/177#issuecomment-1772538736>`__).
* **Files.** From
  `Zenodo, DOI 10.5281/zenodo.15050749 <https://doi.org/10.5281/zenodo.15050749>`__.
  The ``fp32`` file of the ``tf`` backend is
  :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].file_size | MB`.

Its scores and thresholds do not carry over to BirdNET 3.0 (:ref:`scores-transfer`), and
a custom classifier trained on BirdNET 2.4 loads into this class.

.. _models-perch-v2:

Perch v2
--------

A bioacoustics model by Google, called Perch 2.0 in its paper.
:func:`birdnet.load_perch_v2` returns an :class:`~birdnet.AcousticModelPerchV2` on
``pb`` only, with TensorFlow 2.20 or newer, not on an Intel Mac
(:ref:`support-matrix-perch-v2`).

* **Segments.** Always 5 s.
* **Scores.** Logits by default (``apply_sigmoid=False``), so the default threshold of
  0.1 is a logit too (:ref:`perch-scores`).
* **Embeddings.** ``encode`` works.
* **Labels.** No ``lang``. A species is its scientific name alone, an FSD50K class its
  name with underscores (``Acoustic_guitar``), so a label does not split into a
  scientific and a common name (:ref:`perch-labels`).
* **Files.** One export for the CPU and one for the GPU, chosen by the ``device`` of
  :func:`~birdnet.load_perch_v2` (:ref:`perch-load`).
* **Sources.** The paper
  `Perch 2.0: The Bittern Lesson for Bioacoustics <https://arxiv.org/abs/2508.04665>`__,
  the model on
  `Kaggle <https://www.kaggle.com/models/google/bird-vocalization-classifier>`__ and its
  code in `perch-hoplite <https://github.com/google-research/perch-hoplite>`__.

.. _models-geo:

Geo models
----------

The geo model takes a latitude, a longitude and a week from 1 to 48, or no week for the
whole year, and returns a score for each class. It runs in the calling process.
:doc:`/guides/geo` explains its use, :doc:`/guides/location-filter` how its species
restrict an acoustic analysis.

Geo 3.0
^^^^^^^

``birdnet.load("geo", "3.0", backend)`` returns a :class:`~birdnet.GeoModelV3_0` on
``tf``, ``pb``, ``pt`` and ``onnx``; ``tf`` needs TensorFlow 2.18 or 2.19
(:ref:`support-matrix-geo-3-0-tf`).

* **Release.** v3.0.4 of the BirdNET+ geomodel, from its
  `GitHub release <https://github.com/birdnet-team/geomodel/releases/tag/v3.0.4>`__,
  the release that birdnet 1.0.0 added.
* **Whole year.** Without a week the model runs once for each of the 48 weeks, and
  ``year_round_aggregation`` takes the maximum of a species' scores (``"max"``, the
  default) or their mean (``"average"``).
* **Labels.** Species and order from the model's label file, common names from the
  geomodel's taxonomy; a species without a name in a language gets its English one.
* **Names against BirdNET 3.0.** 124 of the 10,874 species both 3.0 models share by
  scientific name differ in their English name (:ref:`birdnet 1.5.0
  <changelog-v1-5-0>`), about 40 more birds in their scientific name, such as the
  Eurasian Wren: ``Nannus troglodytes`` in the acoustic, ``Troglodytes troglodytes`` in
  the geo model.

Geo 2.4
^^^^^^^

``birdnet.load("geo", "2.4", backend)`` returns a :class:`~birdnet.GeoModelV2_4` on
``tf`` and ``pb``.

* **Release.** The species range model V2.4 - V2 of January 2024, based on eBird data
  (`discussion post <https://github.com/birdnet-team/BirdNET-Analyzer/discussions/234>`__),
  from the Zenodo record of BirdNET 2.4.
* **Whole year.** Without a week the model runs once on its own whole-year input, so
  ``year_round_aggregation`` has no effect.
* **Labels.** Those of BirdNET 2.4, so its species restrict an acoustic 2.4 analysis as
  they are, with the same ``lang``.

.. _models-labels:

Labels and languages
--------------------

A label of an official BirdNET model has the form ``Scientific name_Common name``, the
common name in the language of ``lang`` (default ``"en_us"``): 29 languages for the 3.0
models (:data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`), 27 for the 2.4 models
(:data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4`), none for Perch v2.
:doc:`/guides/species-lists` gives the languages and the rules of the labels.

.. _models-releases:

Model releases
--------------

A model version names a family of files, and your birdnet release decides which BirdNET
3.0 files you run:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 78

   * - birdnet
     - BirdNET 3.0 files
   * - :ref:`1.0.0 <changelog-v1-0-0>` to 1.4.0
     - A preview of the model. Its results, species lists and embeddings do not carry
       over to later files.
   * - :ref:`1.5.0 <changelog-v1-5-0>`
     - The final release, with 11,725 classes where the preview had 11,560, in another
       order and with updated names. Its labels come from its own label file, no longer
       from the taxonomy of the geo model. It is licensed under the Apache License 2.0.
   * - :ref:`1.5.1 <changelog-v1-5-1>` and later
     - Release 3.0.1: the same weights, classes and labels, exported again. Scores on
       the example recording moved by about 0.0001 at most, up to 0.02 for the
       ``fp16`` ``onnx`` file, which is mixed precision. The ``onnx`` and ``pb`` files
       no longer return NaN for digital silence.

``model_version`` names the model version only, such as ``"3.0"``, so keep the birdnet
release with your results. Files of an earlier release stay in the app data folder
until you delete them (:ref:`cache-clean-up`).

.. _models-licenses:

Sources and licenses
--------------------

birdnet downloads each official model on first use (:ref:`cache-inventory`).

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 20 36 44

   * - Model
     - License
     - Files
   * - BirdNET 3.0
     - `Apache License 2.0 <https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md>`__,
       with an
       `acceptable use policy <https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md>`__
     - `Zenodo, DOI 10.5281/zenodo.24362980 <https://doi.org/10.5281/zenodo.24362980>`__
   * - Geo 3.0
     - Apache License 2.0, with the same acceptable use policy
     - `geomodel release v3.0.4 <https://github.com/birdnet-team/geomodel/releases/tag/v3.0.4>`__
       on GitHub
   * - BirdNET 2.4 and geo 2.4
     - `CC BY-NC-SA 4.0 <https://creativecommons.org/licenses/by-nc-sa/4.0/>`__
     - `Zenodo, DOI 10.5281/zenodo.15050749 <https://doi.org/10.5281/zenodo.15050749>`__
   * - Perch v2
     - Its own license, which its
       `model page <https://www.kaggle.com/models/google/bird-vocalization-classifier>`__
       states
     - Two SavedModels on ``tuc.cloud``

The BirdNET team considers educational and research purposes non-commercial use. The
source code of birdnet is licensed under the MIT License (:repo:`LICENSE.md`).

.. _models-citing:

Citation
--------

To cite birdnet, cite the BirdNET paper:

.. code-block:: text

   @article{kahl2021birdnet,
     title={BirdNET: A deep learning solution for avian diversity monitoring},
     author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
     journal={Ecological Informatics},
     volume={61},
     pages={101236},
     year={2021},
     publisher={Elsevier}
   }

Also name the birdnet release, the model with the source of its files, and the settings
that differ from the defaults, for example "birdnet 1.6.0 with BirdNET 3.0, files of
release 3.0.1 (DOI 10.5281/zenodo.24362980), on the ``onnx`` backend in ``fp32``".
