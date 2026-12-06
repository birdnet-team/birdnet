Models
======

birdnet runs three acoustic models, BirdNET 3.0, BirdNET 2.4 and Perch v2, and two
versions of the geo model, which predicts the species expected at a location and week.
This page lists the facts of each: classes, input, embeddings, labels, file releases,
license and citation. A model version such as BirdNET 3.0 and a release of the library
such as birdnet 1.6.0 are two different numbers.
:doc:`/get-started/choose-a-model` helps you choose between the models.

.. _models-facts:

Model facts
-----------

The tables are generated from the model classes of the birdnet release this page
documents. Each class states these facts through classmethods that need no download
(:ref:`models-in-code`). The acoustic models:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2

The geo models take a location and a week instead of audio, so two of these facts apply
to them:

.. bn-model-facts::
   :models: GeoModelV3_0, GeoModelV2_4
   :rows: version, classes

Version
   The version a result records as ``model_version``
   (:meth:`~birdnet.AcousticModelV3_0.get_version`).

Classes
   The number of outputs of the official model, species and other classes alike
   (:meth:`~birdnet.AcousticModelV3_0.get_n_classes`). A custom classifier loaded into
   the same class keeps its own count in ``n_species``.

Sample rate
   The rate birdnet resamples every input to
   (:meth:`~birdnet.AcousticModelV3_0.get_sample_rate`).

Segment length, samples per segment
   The audio the model scores at once, in seconds
   (:meth:`~birdnet.AcousticModelV3_0.get_segment_size_s`) and in samples
   (:meth:`~birdnet.AcousticModelV3_0.get_segment_size_samples`). It reaches the model
   as a row of samples at its sample rate, not as a spectrogram. For BirdNET 3.0 it is
   the default, and other lengths work on some backends (:ref:`models-birdnet-3-0`);
   the other two models take this length only. :ref:`The segments guide <segments-cut>`
   shows how a recording becomes segments.

Embedding size
   The number of values in the embedding that ``encode`` returns for each segment
   (:meth:`~birdnet.AcousticModelV3_0.get_embeddings_dim`).

Lowest and highest bandpass frequency
   The range in Hz that ``bandpass_fmin`` and ``bandpass_fmax`` accept
   (:meth:`~birdnet.AcousticModelV3_0.get_sig_fmin`,
   :meth:`~birdnet.AcousticModelV3_0.get_sig_fmax`). It limits these filter arguments
   only.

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

The facts of the tables come from classmethods of the model classes. A loaded model adds
attributes that depend on its files and its language.

Classmethods
^^^^^^^^^^^^

The classmethods download and load nothing, so an application can show the facts before
the first download, for example in a menu of models:

.. code-block:: python

   import birdnet

   acoustic = (
     birdnet.AcousticModelV3_0,
     birdnet.AcousticModelV2_4,
     birdnet.AcousticModelPerchV2,
   )
   for model_class in acoustic:
     print(
       model_class.__name__,
       model_class.get_version(),
       model_class.get_n_classes(),
       model_class.get_sample_rate(),
       model_class.get_segment_size_s(),
       model_class.get_embeddings_dim(),
     )

   for model_class in (birdnet.GeoModelV3_0, birdnet.GeoModelV2_4):
     print(model_class.__name__, model_class.get_version(), model_class.get_n_classes())

.. code-block:: text

   AcousticModelV3_0 3.0 11725 32000 3.0 1280
   AcousticModelV2_4 2.4 6522 48000 3.0 1024
   AcousticModelPerchV2 v2 14795 32000 5.0 1536
   GeoModelV3_0 3.0 14082
   GeoModelV2_4 2.4 6522

The acoustic classes have all eight classmethods named under :ref:`models-facts`. The
geo classes have :meth:`~birdnet.GeoModelV3_0.get_version` and
:meth:`~birdnet.GeoModelV3_0.get_n_classes`, and
:meth:`~birdnet.GeoModelV3_0.get_model_type`, which returns ``"geo"``.

.. versionadded:: 1.4.0
   ``get_n_classes()``, and the names :class:`~birdnet.AcousticModelV3_0` and
   :class:`~birdnet.GeoModelV3_0` in ``birdnet``.

Attributes of a loaded model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`birdnet.load` starts no process, so this script needs no main guard:

.. code-block:: python

   import birdnet

   model = birdnet.load("acoustic", "3.0", "onnx")
   print(type(model).__name__, model.n_species, model.is_custom_model)
   print(model.model_path.name)
   print(model.species_list[0])
   print(model.species_list.index("Cyanocitta cristata_Blue Jay"))

.. code-block:: text

   AcousticModelV3_0 11725 False
   model-fp32-1486452fd754.onnx
   Abeillia abeillei_Emerald-chinned Hummingbird
   3205

:attr:`~birdnet.AcousticModelV3_0.species_list`
   The labels in the order of the model's outputs: the label at position ``i`` names
   output ``i``. An ordered set, which supports ``in``, indexing by position and
   ``index(label)``.

:attr:`~birdnet.AcousticModelV3_0.n_species`
   The number of labels. For an official model it equals ``get_n_classes()``; for a
   custom model it is the number of distinct labels in its species list file.

:attr:`~birdnet.AcousticModelV3_0.is_custom_model`
   ``True`` for a model loaded with :func:`birdnet.load_custom`.

:attr:`~birdnet.AcousticModelV3_0.model_path`
   The model file, or the SavedModel folder for ``pb`` and Perch v2. An official
   model's path lies in the :ref:`model cache <cache-layout>`; a custom model's is the
   path given to :func:`~birdnet.load_custom`.

The geo models have the same four attributes.

.. _models-birdnet-3-0:

BirdNET 3.0
-----------

The BirdNET team publishes BirdNET 3.0 as *BirdNET+ V3.0 Global 12K*.
``birdnet.load("acoustic", "3.0", backend)`` returns an
:class:`~birdnet.AcousticModelV3_0` for the ``tf``, ``pb``, ``pt`` and ``onnx``
backends; :doc:`/reference/support-matrix` gives their precisions and limits.

* **Segments.** 3 s by default. ``segment_size_s`` of the analysis methods sets another
  length on the backends where the support matrix says "any (default 3 s)"
  (:ref:`support-matrix-official-limits`).
* **Scores.** The model applies the sigmoid inside its graph and returns scores between
  0 and 1, which birdnet passes on unchanged at the default options
  (:ref:`scores-per-model`).
* **Embeddings.** ``encode`` works on every backend.
* **Labels.** The labels in every language come from the model's own label file. The
  geo 3.0 model names some species differently (`Geo 3.0`_).
* **Architecture.** The
  `birdnet-V3.0-dev repository <https://github.com/birdnet-team/birdnet-V3.0-dev>`__
  describes its architecture and training, with code examples and benchmarks.
* **Files.** Release 3.0.1 of the files, from
  `Zenodo, DOI 10.5281/zenodo.24362980 <https://doi.org/10.5281/zenodo.24362980>`__.

.. _models-birdnet-2-4:

BirdNET 2.4
-----------

BirdNET 2.4 is the BirdNET model of June 2023 and the oldest that birdnet offers:
:func:`birdnet.load` takes the versions ``"2.4"`` and ``"3.0"`` only.
``birdnet.load("acoustic", "2.4", backend)`` returns an
:class:`~birdnet.AcousticModelV2_4` for the ``tf`` and ``pb`` backends.

* **Segments.** Always 3 s: its methods take no ``segment_size_s``.
* **Scores.** The model outputs logits, which birdnet's sigmoid turns into scores by
  default (``apply_sigmoid=True``).
* **Embeddings.** ``encode`` works on both backends.
* **Labels.** The same label files as the geo 2.4 model, in every language.
* **Architecture.** As the
  `BirdNET-Analyzer documentation <https://birdnet-team.github.io/BirdNET-Analyzer/>`__
  gives it, with the details in the
  `architecture notes <https://github.com/birdnet-team/BirdNET-Analyzer/issues/177#issuecomment-1772538736>`__:

  * an EfficientNetB0-like backbone of 0.826 GFLOPs;
  * as its input, two mel spectrograms that the model computes from each segment, with
    96 mel bins and a resolution of 96x511 pixels each: 0 Hz to 3 kHz with nfft 2048
    and hop size 278, and 500 Hz to 15 kHz with nfft 1024 and hop size 280;
  * the audio normalized to the range -1 to 1 first, and the magnitudes scaled
    non-linearly as described by
    `Schlüter 2018 <http://ceur-ws.org/Vol-2125/paper_181.pdf>`__.
* **Files.** From
  `Zenodo, DOI 10.5281/zenodo.15050749 <https://doi.org/10.5281/zenodo.15050749>`__.
  The ``fp32`` file of the ``tf`` backend is
  :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].file_size | MB`.

Work that started with BirdNET 2.4 can stay with it: its scores and thresholds do not
carry over to BirdNET 3.0 (:ref:`scores-transfer`), and a custom classifier trained on
BirdNET 2.4 loads into this class.

For a model older than BirdNET 2.4, the section "Older BirdNET models" of the
`BirdNET-Analyzer documentation <https://birdnet-team.github.io/BirdNET-Analyzer/>`__
says that BirdNET-Analyzer runs the models V1.1 to V2.1 and V2.3 as a custom classifier,
and that V2.2 cannot be loaded.

.. _models-perch-v2:

Perch v2
--------

Perch v2 is a bioacoustics model by Google, called Perch 2.0 in its paper.
:func:`birdnet.load_perch_v2` returns an :class:`~birdnet.AcousticModelPerchV2`. It
runs on the ``pb`` backend only, with TensorFlow 2.20 or newer, and not on an Intel Mac
(:ref:`support-matrix-perch-v2`).

* **Segments.** Always 5 s.
* **Scores.** The model outputs logits, and birdnet returns them as they are by default
  (``apply_sigmoid=False``), so the default threshold of 0.1 is a logit too
  (:ref:`perch-scores`).
* **Embeddings.** ``encode`` works.
* **Labels.** There is no ``lang``. A species is named by its scientific name alone,
  and an FSD50K class by its FSD50K name with underscores between the words
  (``Acoustic_guitar``). Splitting a Perch v2 label at its first underscore therefore
  does not give a scientific and a common name (:ref:`perch-labels`).
* **Version.** :meth:`~birdnet.AcousticModelPerchV2.get_version` returns ``"v2"``,
  which results record as ``model_version``. It is not one of the values of
  :data:`birdnet.ACOUSTIC_MODEL_VERSIONS`, although that is the annotated return type.
* **Files.** Two exports, one for the CPU and one for the GPU: the ``device`` of
  :func:`~birdnet.load_perch_v2` chooses which is downloaded (:ref:`perch-load`).
* **Sources.** The paper
  `Perch 2.0: The Bittern Lesson for Bioacoustics <https://arxiv.org/abs/2508.04665>`__,
  the model on
  `Kaggle <https://www.kaggle.com/models/google/bird-vocalization-classifier>`__ and its
  code in `perch-hoplite <https://github.com/google-research/perch-hoplite>`__.

.. _models-geo:

Geo models
----------

The geo model exists in versions 3.0 and 2.4. It takes a latitude, a longitude and a
week from 1 to 48, or no week for the whole year, and returns a score for each of its
classes. It runs in the calling process. :doc:`/guides/geo` explains its inputs and
threshold, and :doc:`/guides/location-filter` how its species restrict an acoustic
analysis.

Geo 3.0
^^^^^^^

``birdnet.load("geo", "3.0", backend)`` returns a :class:`~birdnet.GeoModelV3_0` for
the ``tf``, ``pb``, ``pt`` and ``onnx`` backends.

* **Release.** Release v3.0.4 of the BirdNET+ geomodel, from its
  `GitHub release <https://github.com/birdnet-team/geomodel/releases/tag/v3.0.4>`__.
* **Whole year.** Without a week the model runs once for each of the 48 weeks, in one
  batch, and ``year_round_aggregation`` combines the 48 scores of each species: their
  maximum with ``"max"``, the default, or their mean with ``"average"``.
* **Labels.** The species and their order come from the model's label file, the
  common name in each language from the geomodel's taxonomy, joined on the species
  code. A species the taxonomy does not name in a language gets its English name.
* **Names against BirdNET 3.0.** 124 of the 10,874 species that the acoustic and the
  geo 3.0 model share by scientific name differ in their English name, as the changelog
  of :ref:`birdnet 1.5.0 <changelog-v1-5-0>` counts them. About 40 more birds differ in
  their scientific name: the Eurasian Wren is ``Nannus troglodytes`` in the acoustic
  and ``Troglodytes troglodytes`` in the geo model.
* **TensorFlow.** The ``tf`` backend needs TensorFlow 2.18 or 2.19
  (:ref:`support-matrix-geo-3-0-tf`).

Geo 2.4
^^^^^^^

``birdnet.load("geo", "2.4", backend)`` returns a :class:`~birdnet.GeoModelV2_4` for
the ``tf`` and ``pb`` backends.

* **Release.** The species range model V2.4 - V2 of January 2024, based on eBird data,
  which a
  `discussion post <https://github.com/birdnet-team/BirdNET-Analyzer/discussions/234>`__
  describes. Its files come from the same Zenodo record as BirdNET 2.4.
* **Whole year.** Without a week the model runs once, on its own input for the whole
  year, so ``year_round_aggregation`` has no effect.
* **Labels.** The label files of BirdNET 2.4, in every language. The labels a
  prediction keeps can therefore restrict an acoustic 2.4 analysis as they are, when
  both use the same ``lang``.

.. _models-labels:

Labels and languages
--------------------

Every label of an official BirdNET model, acoustic or geo, has the form
``Scientific name_Common name``, with the common name in the language that the ``lang``
argument of :func:`birdnet.load` chooses. ``lang`` defaults to ``"en_us"``
(:data:`~birdnet.MODEL_LANGUAGE_EN_US`). The languages offered:

* the 3.0 models, acoustic and geo: 29, listed in
  :data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`;
* the 2.4 models, acoustic and geo: 27, listed in
  :data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4`;
* Perch v2: none, :func:`~birdnet.load_perch_v2` takes no ``lang``.

:doc:`/guides/species-lists` names the languages and gives the rules of the labels: the
name a class that is not a species carries, the name a label carries where a language
has none for a class, and how to pass labels to an analysis.

.. _models-releases:

Model releases
--------------

A model version such as BirdNET 3.0 names a family of files, and new files have been
released under the same version. Each birdnet release downloads the files its code
names, so your birdnet release decides which BirdNET 3.0 files you run:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 78

   * - birdnet
     - BirdNET 3.0 files
   * - :ref:`1.0.0 <changelog-v1-0-0>` to 1.4.0
     - A preview of the model.
   * - :ref:`1.5.0 <changelog-v1-5-0>`
     - The final release, with 11,725 classes where the preview had 11,560, in another
       order and with updated names. Its labels come from its own label file, no longer
       from the taxonomy of the geo model. It is licensed under the Apache License 2.0.
   * - :ref:`1.5.1 <changelog-v1-5-1>` and later
     - Release 3.0.1 of the files: the same weights, classes and labels, exported
       again. The ``onnx`` and ``pb`` files no longer return NaN for a segment of
       digital silence, and the ``fp16`` ``onnx`` file is mixed precision.

What carries over between these releases, as the changelog records it:

* From the preview to the final release, nothing: class indices, labels, scores and
  embeddings all differ. Results, species lists and stored embeddings made with the
  preview do not carry over.
* From the final release to release 3.0.1, scores on the example recording moved by
  about 0.0001 at most, and by up to 0.02 for the ``fp16`` ``onnx`` file.

The ``model_version`` of a result names the model version only, such as ``"3.0"``, so
keep the birdnet release with your results.

When a birdnet release changed the acoustic 3.0 files, as 1.5.0 and 1.5.1 did, it
downloaded the new ones on first use and left the old ones in the app data folder until
you delete them. :ref:`The cache reference <cache-clean-up>` says which files are safe
to delete.

The geo 3.0 model is release v3.0.4 of the geomodel, the release that birdnet 1.0.0
added.

.. _models-licenses:

Sources and licenses
--------------------

birdnet downloads each official model on first use from the source in the Files column;
:ref:`the cache reference <cache-inventory>` lists every file it downloads.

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

To cite birdnet in a publication, cite the BirdNET paper:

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
``importlib.metadata.version("birdnet")`` returns the release that is installed; an
editable install reports the version it was installed with.
