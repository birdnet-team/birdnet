Constants and types
===================

The arguments of :func:`~birdnet.load` and :func:`~birdnet.load_custom` that take a
fixed set of strings, such as ``backend`` and ``lang``, have exported names for their
values: a ``Literal`` type for annotations and a ``VALID_`` list for checks at run time.
Three constants hold the defaults of ``precision``, ``lang`` and ``library``. This page
lists the names with their values, by argument.

.. currentmodule:: birdnet

``version`` has one pair of names for the acoustic models and another for the geo
model, which predicts the species expected at a location and week; ``lang`` has a pair
for each version:

.. list-table::
   :header-rows: 1

   * - Argument
     - Type and list
     - Default
   * - ``model_type``
     - :data:`~birdnet.MODEL_TYPES`, :data:`~birdnet.VALID_MODEL_TYPES`
     - required
   * - ``version`` of an acoustic model
     - :data:`~birdnet.ACOUSTIC_MODEL_VERSIONS`,
       :data:`~birdnet.VALID_ACOUSTIC_MODEL_VERSIONS`
     - required
   * - ``version`` of a geo model
     - :data:`~birdnet.GEO_MODEL_VERSIONS`, :data:`~birdnet.VALID_GEO_MODEL_VERSIONS`
     - required
   * - ``backend``
     - :data:`~birdnet.MODEL_BACKENDS`, :data:`~birdnet.VALID_MODEL_BACKENDS`
     - required
   * - ``precision``
     - :data:`~birdnet.MODEL_PRECISIONS`, :data:`~birdnet.VALID_MODEL_PRECISIONS`
     - :data:`~birdnet.MODEL_PRECISION_FP32`
       (:bn-const:`birdnet.MODEL_PRECISION_FP32 | code`)
   * - ``lang`` of a 2.4 model
     - :data:`~birdnet.MODEL_LANGUAGES_V2_4`,
       :data:`~birdnet.VALID_MODEL_LANGUAGES_V2_4`
     - :data:`~birdnet.MODEL_LANGUAGE_EN_US`
       (:bn-const:`birdnet.MODEL_LANGUAGE_EN_US | code`)
   * - ``lang`` of a 3.0 model
     - :data:`~birdnet.MODEL_LANGUAGES_V3_0`,
       :data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`
     - :data:`~birdnet.MODEL_LANGUAGE_EN_US`
       (:bn-const:`birdnet.MODEL_LANGUAGE_EN_US | code`)
   * - ``library``
     - :data:`~birdnet.LIBRARY_TYPES`, :data:`~birdnet.VALID_LIBRARY_TYPES`
     - :data:`~birdnet.LIBRARY_TF_DEFAULT`
       (:bn-const:`birdnet.LIBRARY_TF_DEFAULT | code`)
   * - ``classifier_type``
     - :data:`~birdnet.CUSTOM_CLASSIFIER_TYPES`,
       :data:`~birdnet.VALID_CUSTOM_CLASSIFIER_TYPES`
     - :bn-const:`birdnet.globals.CUSTOM_CLASSIFIER_REPLACE | code`

:data:`~birdnet.MODEL_LANGUAGES` and :data:`~birdnet.VALID_MODEL_LANGUAGES` hold the
language codes of both versions and belong to no argument (`Languages`_).
:data:`~birdnet.DownloadStatus` and :data:`~birdnet.DownloadProgressCallback` are
exported types of the download progress API, documented under
:ref:`api-progress-downloads`.

.. versionadded:: 1.4.0
   The names with an entry on this page are importable from ``birdnet``.

.. _constants-types-and-lists:

Types, lists and defaults
-------------------------

The names of one argument hold the same values and serve different purposes:

* The ``Literal`` type, such as :data:`~birdnet.MODEL_BACKENDS`, is for annotations in
  your code. A type checker then accepts only its values: ``"ONNX"`` is an error for a
  variable annotated ``MODEL_BACKENDS``. The type is not a class, so ``isinstance``
  raises :exc:`TypeError` with it.
* The ``VALID_`` list, such as :data:`~birdnet.VALID_MODEL_BACKENDS`, is for checks at
  run time and for menus. It equals :func:`typing.get_args` of its type as a
  ``list[str]``: the same values in the order the type declares, which is not always
  alphabetical (:bn-const:`birdnet.VALID_MODEL_BACKENDS | list`). The messages of the
  list checks name the values in that order. To a type checker a value taken from
  the list is a ``str``, not a value of the ``Literal`` type (:ref:`typing-narrow`).
* The three defaults are strings declared ``Final``, so a type checker reads
  :data:`~birdnet.MODEL_PRECISION_FP32` as the literal ``"fp32"``.

The signatures of ``load``, ``load_custom`` and ``inspect_custom_tflite`` annotate
these arguments as ``str``, except ``library`` and ``classifier_type``, which ``load``
and ``load_custom`` take through ``**model_kwargs: object``. A type checker reads the
type stub that ships with birdnet instead, which types them with literal values
(:ref:`typing-load`). In the public API, ``get_version()`` of the model classes,
``get_model_type()`` of the geo model classes and :attr:`CustomTFLiteInfo.version
<birdnet.CustomTFLiteInfo.version>` are annotated with these types, so their entries
link here.

.. _constants-combinations:

Combinations the lists do not cover
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A list holds the values of one argument for every model, not for one combination:
``"int8"`` is in :data:`~birdnet.VALID_MODEL_PRECISIONS`, but the acoustic 3.0 ``onnx``
model refuses it. Three values that pass their list checks can still fail together:

.. code-block:: python

   import birdnet

   version, backend, lang = "2.4", "onnx", "de"

   # Each value is in the list of its argument,
   print(version in birdnet.VALID_ACOUSTIC_MODEL_VERSIONS)
   print(backend in birdnet.VALID_MODEL_BACKENDS)
   print(lang in birdnet.VALID_MODEL_LANGUAGES_V2_4)

   # but BirdNET 2.4 has no onnx backend.
   try:
     birdnet.load("acoustic", version, backend, lang=lang)
   except ValueError as error:
     print(error)

.. code-block:: text

   True
   True
   True
   Unsupported backend 'onnx' for acoustic model v2.4. Supported backends are: tf, pb.

``load`` checks the combination in steps of its own (:ref:`loading-check-order`), and
:doc:`/reference/support-matrix` lists the combinations.

.. _constants-shared-lists:

Shared list objects
^^^^^^^^^^^^^^^^^^^

Change a copy of a ``VALID_`` list, made with ``list(...)`` or ``sorted(...)``, not the
list itself. Every ``VALID_`` list except ``VALID_MODEL_LANGUAGES`` is the object that
``load``, ``load_custom`` and :func:`~birdnet.inspect_custom_tflite` check against, so
a change to it holds for the rest of the process. After
``birdnet.VALID_MODEL_BACKENDS.remove("onnx")``, ``load`` refuses ``"onnx"``; after
``birdnet.VALID_MODEL_BACKENDS.sort()``, its message for an unknown backend lists the
backends in the new order.

Model types
-----------

``model_type`` is the first argument of ``load`` and ``load_custom``: ``"acoustic"``
for a model that identifies species in audio, ``"geo"`` for the geo model. Perch v2 has
its own loader, :func:`~birdnet.load_perch_v2`, without this argument.

.. autodata:: MODEL_TYPES

   The type of ``model_type``, and the return type of ``get_model_type()`` of
   :class:`~birdnet.GeoModelV2_4` and :class:`~birdnet.GeoModelV3_0`.

.. autodata:: VALID_MODEL_TYPES

   The values of :data:`MODEL_TYPES`. ``load`` and ``load_custom`` raise
   :exc:`ValueError` for a ``model_type`` that is not in this list.

Versions
--------

``version`` is the second argument of ``load`` and ``load_custom``, with names of its
own for the acoustic and the geo models. Perch v2 is loaded without a version; its
:meth:`~birdnet.AcousticModelPerchV2.get_version` returns ``"v2"``, which is not one of
the acoustic versions although the method is annotated with their type.

.. autodata:: ACOUSTIC_MODEL_VERSIONS

   The type of ``version`` for an acoustic model, the return type of ``get_version()``
   of :class:`~birdnet.AcousticModelV2_4` and :class:`~birdnet.AcousticModelV3_0`, and
   the type of :attr:`CustomTFLiteInfo.version <birdnet.CustomTFLiteInfo.version>`.

.. autodata:: VALID_ACOUSTIC_MODEL_VERSIONS

   The values of :data:`ACOUSTIC_MODEL_VERSIONS`. ``load`` and ``load_custom`` raise
   :exc:`ValueError` for an acoustic model whose ``version`` is not in this list, except
   for the ``"auto"`` that ``load_custom`` takes (`Values without an exported type`_).

.. autodata:: GEO_MODEL_VERSIONS

   The type of ``version`` for a geo model, and the return type of ``get_version()`` of
   :class:`~birdnet.GeoModelV2_4` and :class:`~birdnet.GeoModelV3_0`.

.. autodata:: VALID_GEO_MODEL_VERSIONS

   The values of :data:`GEO_MODEL_VERSIONS`. ``load`` and ``load_custom`` raise
   :exc:`ValueError` for a geo model whose ``version`` is not in this list.

Backends
--------

``backend``, the third argument of ``load`` and ``load_custom``, is the format of the
model file and the runtime that runs it. Each version offers some of the backends;
:doc:`/reference/support-matrix` lists which.

.. autodata:: MODEL_BACKENDS

   The type of ``backend``.

.. autodata:: VALID_MODEL_BACKENDS

   The values of :data:`MODEL_BACKENDS`. ``load`` and ``load_custom`` raise
   :exc:`ValueError` for a ``backend`` that is not in this list.

Precisions
----------

``precision``, a keyword argument of ``load`` and ``load_custom``, is the numeric
precision of the model file. Every model and backend offers ``"fp32"``;
:doc:`/reference/support-matrix` lists those that also offer ``"fp16"`` or ``"int8"``.

.. autodata:: MODEL_PRECISIONS

   The type of ``precision``.

.. autodata:: VALID_MODEL_PRECISIONS

   The values of :data:`MODEL_PRECISIONS`. ``load`` and ``load_custom`` raise
   :exc:`ValueError` for a ``precision`` that is not in this list.

.. autodata:: MODEL_PRECISION_FP32

   The default ``precision`` of ``load`` and ``load_custom``.

.. _constants-languages:

Languages
---------

``lang``, a keyword argument of ``load``, is the language of the species names in the
model's ``species_list``. Each version has its own codes, which its acoustic and its geo
model share; some exist in one version only, such as ``en_uk`` in 2.4 and ``pt_pt`` in
3.0. ``load_custom`` and ``load_perch_v2`` take no ``lang``.
:doc:`/guides/species-lists` lists the languages with their names and the rules for
their labels.

.. autodata:: MODEL_LANGUAGES_V2_4

   The type of ``lang`` for a 2.4 model.

.. autodata:: VALID_MODEL_LANGUAGES_V2_4

   The values of :data:`MODEL_LANGUAGES_V2_4`. ``load`` raises :exc:`ValueError` for a
   2.4 model whose ``lang`` is not in this list.

.. autodata:: MODEL_LANGUAGES_V3_0

   The type of ``lang`` for a 3.0 model.

.. autodata:: VALID_MODEL_LANGUAGES_V3_0

   The values of :data:`MODEL_LANGUAGES_V3_0`. ``load`` raises :exc:`ValueError` for a
   3.0 model whose ``lang`` is not in this list.

.. autodata:: MODEL_LANGUAGES

   Every code of either version: the union of :data:`MODEL_LANGUAGES_V2_4` and
   :data:`MODEL_LANGUAGES_V3_0`. No argument takes this type, and
   :func:`typing.get_args` returns its two ``Literal`` types, not the codes, which
   :data:`VALID_MODEL_LANGUAGES` holds.

.. autodata:: VALID_MODEL_LANGUAGES

   Every code of either version, once: the codes of 2.4 in their order, then those that
   only 3.0 has. birdnet checks no argument against this list, so ``load`` can refuse a
   code from it for the version you load.

.. autodata:: MODEL_LANGUAGE_EN_US

   The default ``lang`` of ``load``, a code of both versions.

TFLite libraries
----------------

``library`` chooses the interpreter that runs a TFLite file: ``"tflite"``, which is part
of TensorFlow, or ``"litert"``, the ``ai-edge-litert`` package, which needs no
TensorFlow. ``load`` and ``load_custom`` take it as a keyword argument with
``backend="tf"`` only, and :func:`~birdnet.inspect_custom_tflite` takes it as well. The
geo 3.0 ``tf`` model runs on ``"tflite"`` only (:ref:`support-matrix-geo-3-0-tf`).
:ref:`Backends and devices <backends-tf>` describes the two interpreters.

.. autodata:: LIBRARY_TYPES

   The type of ``library``.

.. autodata:: VALID_LIBRARY_TYPES

   The values of :data:`LIBRARY_TYPES`. ``load`` and ``load_custom`` with
   ``backend="tf"``, and ``inspect_custom_tflite``, raise :exc:`ValueError` for a
   ``library`` that is not in this list.

.. autodata:: LIBRARY_TF_DEFAULT

   The default ``library`` of ``load`` and ``load_custom`` with ``backend="tf"``, and
   of ``inspect_custom_tflite``.

Custom classifier types
-----------------------

``classifier_type`` is a keyword argument of ``load_custom`` for an acoustic model with
``backend="tf"``. It is checked against its list and has no other effect: birdnet reads
the layout of a custom classifier from the file.

.. versionchanged:: 1.2.0
   ``classifier_type`` has no effect.

.. autodata:: CUSTOM_CLASSIFIER_TYPES

   The type of ``classifier_type``.

.. autodata:: VALID_CUSTOM_CLASSIFIER_TYPES

   The values of :data:`CUSTOM_CLASSIFIER_TYPES`. ``load_custom`` raises
   :exc:`ValueError` for a ``classifier_type`` that is not in this list.

.. _constants-not-exported:

Values without an exported type
-------------------------------

Some arguments and attributes take a fixed set of strings that birdnet exports no name
for. To annotate them, write a ``Literal`` type of your own: the names birdnet uses
inside are not part of the public API and can change in any release.

``version="auto"``
   ``load_custom`` takes it for an acoustic model with ``backend="tf"`` and reads the
   version from the file. ``load`` refuses it.

``year_round_aggregation``
   ``"max"``, the default, or ``"average"``, in
   :meth:`GeoModelV2_4.predict <birdnet.GeoModelV2_4.predict>`,
   :meth:`GeoModelV3_0.predict <birdnet.GeoModelV3_0.predict>` and
   :meth:`GeoPredictionSession.run <birdnet.GeoPredictionSession.run>`. birdnet types
   it with ``birdnet.globals.GEO_YEAR_ROUND_AGGREGATIONS`` and checks it against
   ``birdnet.globals.VALID_GEO_YEAR_ROUND_AGGREGATIONS``, which are internal.

:attr:`CustomTFLiteInfo.mode <birdnet.CustomTFLiteInfo.mode>`
   ``"replace"`` or ``"append"``, typed with the internal
   ``birdnet.acoustic.models.custom_tflite.CUSTOM_CLASSIFIER_MODES``. It describes the
   file; the four values of :data:`CUSTOM_CLASSIFIER_TYPES` select nothing.

``device`` of ``load_perch_v2``
   ``"CPU"`` or ``"GPU"``. The ``device`` of an analysis takes more forms, which
   :ref:`Backends and devices <backends-device>` describes.

Other arguments with fixed values list them in their own entries, such as
``show_stats`` of the acoustic analysis methods, ``compression`` of the acoustic
results' :meth:`~birdnet.AcousticPredictionResultBase.to_parquet` and ``sort_by`` of
the table and file exports of :class:`~birdnet.GeoPredictionResult`.
