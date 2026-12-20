Models
======

The facts of the acoustic models BirdNET 3.0, BirdNET 2.4 and Perch v2, and of the three
versions of the geo model, which predicts the species expected at a location and week.
A model version such as BirdNET 3.0 and a birdnet release such as birdnet 1.6.0 are two
different numbers. :doc:`/get-started/choose-a-model` helps you choose.

.. _models-facts:

Model facts
-----------

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2

.. bn-model-facts::
   :models: GeoModelV4_0, GeoModelV3_0, GeoModelV2_4
   :rows: version, classes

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

Geo 4.0
   17,612 species of birds, mammals, amphibians, insects, reptiles and fish, and no
   other classes. 11,655 of them are species of BirdNET 3.0, under the same labels.

Geo 3.0
   14,082 species of birds, insects, amphibians and mammals, and no other classes.

Geo 2.4
   The 6,522 classes of BirdNET 2.4, its 11 classes that are not species included.

:doc:`/guides/species-lists` gives the labels of the classes and their languages.

.. _models-background:

Background
----------

BirdNET 3.0
   Published by the BirdNET team as *BirdNET+ V3.0 Global 12K*. The
   `birdnet-V3.0-dev repository <https://github.com/birdnet-team/birdnet-V3.0-dev>`__
   describes its architecture and training, with code examples and benchmarks.

BirdNET 2.4
   The BirdNET model of June 2023 and the oldest that birdnet offers: an
   EfficientNetB0-like backbone of 0.826 GFLOPs on two mel spectrograms that the model
   computes from each segment
   (`architecture notes <https://github.com/birdnet-team/BirdNET-Analyzer/issues/177#issuecomment-1772538736>`__).

Perch v2
   A bioacoustics model by Google, called Perch 2.0 in its paper,
   `Perch 2.0: The Bittern Lesson for Bioacoustics <https://arxiv.org/abs/2508.04665>`__.
   The model is on
   `Kaggle <https://www.kaggle.com/models/google/bird-vocalization-classifier>`__ and
   its code in `perch-hoplite <https://github.com/google-research/perch-hoplite>`__.

Geo 4.0
   Published by the BirdNET team as *BirdNET+ Geomodel V4.0 Global 17K*. Its scores
   follow how often a species is reported, learned from the share of eBird checklists
   for birds and of observer-days on naturalist platforms for the other groups
   (`release notes <https://github.com/birdnet-team/geomodel/releases/tag/v4.0>`__).
   Its species and English names are those of the BirdNET+ taxonomy v0.5; birdnet takes
   the names in the other languages from the taxonomy release v0.6-Dec2026.

Geo 3.0
   The BirdNET+ geomodel. 124 of the 10,874 species that it shares with BirdNET 3.0 by
   scientific name differ in their English name (:ref:`birdnet 1.5.0
   <changelog-v1-5-0>`), and about 40 more birds in their scientific name, such as the
   Eurasian Wren: ``Nannus troglodytes`` in the acoustic, ``Troglodytes troglodytes``
   in the geo model (:doc:`/guides/location-filter`).

Geo 2.4
   The species range model V2.4 - V2 of January 2024, based on eBird data
   (`discussion post <https://github.com/birdnet-team/BirdNET-Analyzer/discussions/234>`__).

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
   * - Geo 4.0
     - Apache License 2.0, with an acceptable use policy, both in its release; its
       names in languages other than English come from taxonomy data under
       `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`__
     - `geomodel release v4.0 <https://github.com/birdnet-team/geomodel/releases/tag/v4.0>`__
       on GitHub; the names from
       `birdnet-taxonomy release v0.6-Dec2026 <https://github.com/birdnet-team/birdnet-taxonomy/releases/tag/v0.6-Dec2026>`__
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

The label files that birdnet generates for the geo 4.0 model in languages other than
``en_us`` are adapted from that taxonomy data. If you share them, its license applies,
which asks for the credit *BirdNET+ Taxonomy v0.6-Dec2026,
https://birdnet.cornell.edu/taxonomy, CC BY-SA 4.0*.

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
