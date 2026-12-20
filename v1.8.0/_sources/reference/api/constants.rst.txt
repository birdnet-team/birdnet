Constants and types
===================

The arguments of :func:`~birdnet.load` and :func:`~birdnet.load_custom` that take a
fixed set of strings have exported names for their values: a ``Literal`` type for
annotations and a ``VALID_`` list for checks at run time. Three constants hold the
defaults of ``precision``, ``lang`` and ``library``.

.. currentmodule:: birdnet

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

:data:`~birdnet.MODEL_LANGUAGES` and :data:`~birdnet.VALID_MODEL_LANGUAGES` belong to
no argument (`Languages`_). The types of the download progress API are documented under
:ref:`api-progress-downloads`.

.. versionadded:: 1.4.0
   The names with an entry on this page are importable from ``birdnet``.

.. _constants-types-and-lists:

Types, lists and defaults
-------------------------

* The ``Literal`` type, such as :data:`~birdnet.MODEL_BACKENDS`, is for annotations: a
  type checker accepts only its values. It is not a class, so ``isinstance`` raises
  :exc:`TypeError` with it.
* The ``VALID_`` list, such as :data:`~birdnet.VALID_MODEL_BACKENDS`, is for checks at
  run time and for menus. It holds the values of its type in the order the type
  declares them (:bn-const:`birdnet.VALID_MODEL_BACKENDS | list`). To a type checker a
  value taken from it is a ``str`` (:ref:`typing-narrow`).
* The three defaults are declared ``Final``, so a type checker reads
  :data:`~birdnet.MODEL_PRECISION_FP32` as the literal ``"fp32"``.

The signatures of the loaders annotate these arguments as ``str``; a type checker reads
the stub that ships with birdnet, which uses these types (:ref:`typing-load`).

.. _constants-combinations:

Combinations the lists do not cover
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A list holds the values of one argument for every model, so values that pass their
lists can still fail together: ``"int8"`` is in
:data:`~birdnet.VALID_MODEL_PRECISIONS`, but the acoustic 3.0 ``onnx`` model refuses it.
:doc:`/reference/support-matrix` lists the combinations.

.. _constants-shared-lists:

Shared list objects
^^^^^^^^^^^^^^^^^^^

Every ``VALID_`` list except ``VALID_MODEL_LANGUAGES`` is the object that the loaders
check against, so change a copy, not the list: after
``birdnet.VALID_MODEL_BACKENDS.remove("onnx")``, ``load`` refuses ``"onnx"``.

Model types
-----------

.. autodata:: MODEL_TYPES

   The type of ``model_type``, and the return type of ``get_model_type()`` of
   :class:`~birdnet.GeoModelV2_4`, :class:`~birdnet.GeoModelV3_0` and
   :class:`~birdnet.GeoModelV4_0`.

.. autodata:: VALID_MODEL_TYPES

   The values of :data:`MODEL_TYPES`.

Versions
--------

Perch v2 is loaded without a version; its
:meth:`~birdnet.AcousticModelPerchV2.get_version` returns ``"v2"``, which is not one of
the acoustic versions although the method is annotated with their type.

.. autodata:: ACOUSTIC_MODEL_VERSIONS

   The type of ``version`` for an acoustic model, the return type of ``get_version()``
   of :class:`~birdnet.AcousticModelV2_4` and :class:`~birdnet.AcousticModelV3_0`, and
   the type of :attr:`CustomTFLiteInfo.version <birdnet.CustomTFLiteInfo.version>`.

.. autodata:: VALID_ACOUSTIC_MODEL_VERSIONS

   The values of :data:`ACOUSTIC_MODEL_VERSIONS`. ``load_custom`` also takes
   ``"auto"`` (`Values without an exported type`_).

.. versionchanged:: 1.7.0
   ``"4.0"`` is a geo model version.

.. autodata:: GEO_MODEL_VERSIONS

   The type of ``version`` for a geo model, and the return type of ``get_version()`` of
   :class:`~birdnet.GeoModelV2_4`, :class:`~birdnet.GeoModelV3_0` and
   :class:`~birdnet.GeoModelV4_0`.

.. autodata:: VALID_GEO_MODEL_VERSIONS

   The values of :data:`GEO_MODEL_VERSIONS`.

Backends
--------

:doc:`/reference/support-matrix` lists the backends of each version.

.. autodata:: MODEL_BACKENDS

   The type of ``backend``.

.. autodata:: VALID_MODEL_BACKENDS

   The values of :data:`MODEL_BACKENDS`.

Precisions
----------

Every model and backend offers ``"fp32"``; :doc:`/reference/support-matrix` lists those
that also offer ``"fp16"`` or ``"int8"``.

.. autodata:: MODEL_PRECISIONS

   The type of ``precision``.

.. autodata:: VALID_MODEL_PRECISIONS

   The values of :data:`MODEL_PRECISIONS`.

.. autodata:: MODEL_PRECISION_FP32

   The default ``precision`` of ``load`` and ``load_custom``.

.. _constants-languages:

Languages
---------

Each version has its own codes, which its acoustic and its geo model share; the geo 4.0
model takes those of 3.0.
:doc:`/guides/species-lists` lists the languages and the rules for their labels.

.. autodata:: MODEL_LANGUAGES_V2_4

   The type of ``lang`` for a 2.4 model.

.. autodata:: VALID_MODEL_LANGUAGES_V2_4

   The values of :data:`MODEL_LANGUAGES_V2_4`.

.. autodata:: MODEL_LANGUAGES_V3_0

   The type of ``lang`` for a 3.0 model.

.. autodata:: VALID_MODEL_LANGUAGES_V3_0

   The values of :data:`MODEL_LANGUAGES_V3_0`.

.. autodata:: MODEL_LANGUAGES

   The union of :data:`MODEL_LANGUAGES_V2_4` and :data:`MODEL_LANGUAGES_V3_0`. No
   argument takes this type, and :func:`typing.get_args` returns its two ``Literal``
   types, not the codes.

.. autodata:: VALID_MODEL_LANGUAGES

   Every code of either version, once: the codes of 2.4, then those that only 3.0 has.
   No argument is checked against it, so ``load`` can refuse a code from it for the
   version you load.

.. autodata:: MODEL_LANGUAGE_EN_US

   The default ``lang`` of ``load``, a code of both versions.

TFLite libraries
----------------

``library`` chooses the interpreter of a TFLite file with ``backend="tf"``
(:ref:`backends-tf`).

.. autodata:: LIBRARY_TYPES

   The type of ``library``.

.. autodata:: VALID_LIBRARY_TYPES

   The values of :data:`LIBRARY_TYPES`.

.. autodata:: LIBRARY_TF_DEFAULT

   The default ``library`` of ``load``, ``load_custom`` and ``inspect_custom_tflite``.

Custom classifier types
-----------------------

``classifier_type`` of ``load_custom`` is checked against its list and has no other
effect: birdnet reads the layout of a custom classifier from the file.

.. versionchanged:: 1.2.0
   ``classifier_type`` has no effect.

.. autodata:: CUSTOM_CLASSIFIER_TYPES

   The type of ``classifier_type``.

.. autodata:: VALID_CUSTOM_CLASSIFIER_TYPES

   The values of :data:`CUSTOM_CLASSIFIER_TYPES`.

.. _constants-not-exported:

Values without an exported type
-------------------------------

birdnet exports no name for these values. To annotate them, write a ``Literal`` type of
your own: the names birdnet uses inside can change in any release.

``version="auto"``
   ``load_custom`` takes it for an acoustic model with ``backend="tf"``; ``load``
   refuses it.

``year_round_aggregation``
   ``"max"`` or ``"average"``, in the ``predict`` of the geo models and
   :meth:`GeoPredictionSession.run <birdnet.GeoPredictionSession.run>`.

:attr:`CustomTFLiteInfo.mode <birdnet.CustomTFLiteInfo.mode>`
   ``"replace"`` or ``"append"``.

``device`` of ``load_perch_v2``
   ``"CPU"`` or ``"GPU"``. The ``device`` of an analysis takes more forms
   (:ref:`backends-device`).
