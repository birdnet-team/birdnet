Typing and configuration
========================

birdnet exports the values of each argument of :func:`~birdnet.load` and
:func:`~birdnet.load_custom` that takes a fixed set of strings, such as ``backend`` and
``lang``: ``VALID_`` lists to check settings at run time and ``Literal`` types for
annotations. Only ``version="auto"`` of ``load_custom`` has no name. A type stub tells a
type checker which model class a loader call returns. This page uses them to check
settings, fill menus and write type-checked code that keeps to the public API;
:doc:`/reference/api/constants` lists every name with its values.

.. _typing-check-settings:

Check settings before loading
-----------------------------

Test each value against the ``VALID_`` list of its argument:

.. code-block:: python

   import birdnet

   LANGUAGES = {
     "2.4": birdnet.VALID_MODEL_LANGUAGES_V2_4,
     "3.0": birdnet.VALID_MODEL_LANGUAGES_V3_0,
   }


   def check(settings: dict[str, str]) -> list[str]:
     """Return a message for each value that is not in the list of its argument."""
     allowed = {
       "version": birdnet.VALID_ACOUSTIC_MODEL_VERSIONS,
       "backend": birdnet.VALID_MODEL_BACKENDS,
       "precision": birdnet.VALID_MODEL_PRECISIONS,
       # Each version has its own languages.
       "lang": LANGUAGES.get(settings["version"], birdnet.VALID_MODEL_LANGUAGES),
     }
     return [
       f"{key}: {settings[key]!r} is not one of {', '.join(values)}"
       for key, values in allowed.items()
       if settings[key] not in values
     ]


   # Values as a settings file or a form delivers them.
   settings = {"version": "3.0", "backend": "ONNX", "precision": "int16", "lang": "de"}
   for message in check(settings):
     print(message)

.. code-block:: text

   backend: 'ONNX' is not one of tf, pb, pt, onnx
   precision: 'int16' is not one of int8, fp16, fp32

Values that pass their lists can still fail together, such as ``"onnx"`` with BirdNET
2.4 (:ref:`constants-combinations`): ``load`` refuses the combination before it
downloads anything (:ref:`loading-check-order`).

.. _typing-menus:

Fill menus
^^^^^^^^^^

The same lists fill the menus of a user interface:

* Sort or filter a copy, such as ``sorted(birdnet.VALID_MODEL_LANGUAGES_V3_0)``: the
  loaders check against the lists themselves (:ref:`constants-shared-lists`).
* Preselect the defaults of ``precision``, ``lang`` and ``library``:
  :data:`~birdnet.MODEL_PRECISION_FP32`, :data:`~birdnet.MODEL_LANGUAGE_EN_US` and
  :data:`~birdnet.LIBRARY_TF_DEFAULT`.
* Take the backends and precisions of one version from
  :doc:`/reference/support-matrix`: no public name lists them.
* Take the names of the languages from :ref:`species-lists-languages`: birdnet has
  only their codes.
* Show the facts of a model before its download with the classmethods of its class
  (:ref:`models-in-code`).
* Find the installed runtimes the way :ref:`the installation check
  <installation-check>` does: no public function lists them.
  :ref:`The table of backends <backends-overview>` names the runtime of each backend.
* Leave out ``classifier_type``: ``load_custom`` checks it, but it selects nothing.

.. _typing-load:

Type-check calls to load
------------------------

birdnet ships the marker ``py.typed`` and the type stub ``birdnet/model_loader.pyi``,
which a type checker reads in place of the signatures of the loaders. The stub has
overloads of ``load`` and ``load_custom`` for each model type, version and backend:

* Literal arguments give the model class: ``birdnet.load("acoustic", "3.0", "onnx")``
  is an :class:`~birdnet.AcousticModelV3_0`, and ``load_custom`` with
  ``version="auto"`` an ``AcousticModelV2_4 | AcousticModelV3_0``.
* Each overload accepts only the ``precision``, ``lang`` and ``library`` values of its
  combination (the one for ``"auto"``, those of either version): ``precision="int8"``
  with the 3.0 ``onnx`` backend is a type error.
  :repo:`A test <src/birdnet_tests/model_loader_py/test_stub_overloads.py>` type-checks
  the combinations the loaders accept and some they refuse.
* A ``str`` matches no overload: mypy reports
  :extmsg:`No overload variant of "load" matches argument types "str", "str", "str"`
  and types the model as ``Any``. A variable assigned a literal, such as
  ``backend = "onnx"``, is a ``str`` to mypy too: annotate it as
  ``backend: birdnet.MODEL_BACKENDS = "onnx"`` or declare it ``Final``.
* A variable typed with an exported ``Literal`` type passes mypy 2.3.0 where each of its
  values has an overload for the other arguments, and the call gets the union of their
  classes. With ``version`` typed :data:`~birdnet.ACOUSTIC_MODEL_VERSIONS`,
  ``load("acoustic", version, "tf")`` is an ``AcousticModelV2_4 | AcousticModelV3_0``,
  and ``load("acoustic", version, "onnx")`` an error.

.. _typing-narrow:

Narrow strings from a settings file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A test with ``in`` against a ``VALID_`` list narrows nothing, because the lists are
typed ``list[str]`` (:ref:`constants-types-and-lists`). There are two ways to pass a
string from a file to ``load``:

* test it in a function that returns a :data:`typing.TypeGuard`, as ``is_backend``
  does below;
* where the file chooses version, backend and precision together, let ``load`` check
  the strings at run time and narrow the model with :func:`isinstance`, as
  ``load_acoustic`` does.

.. code-block:: python

   from collections.abc import Callable
   from typing import TypeGuard

   import birdnet

   AcousticModel = birdnet.AcousticModelV3_0 | birdnet.AcousticModelV2_4


   def is_backend(value: str) -> TypeGuard[birdnet.MODEL_BACKENDS]:
     return value in birdnet.VALID_MODEL_BACKENDS


   def load_3_0(backend: str) -> birdnet.AcousticModelV3_0:
     if not is_backend(backend):
       raise ValueError(f"not a backend: {backend!r}")
     # backend is a MODEL_BACKENDS from here on, which an overload accepts.
     return birdnet.load("acoustic", "3.0", backend)


   def load_acoustic(version: str, backend: str, precision: str) -> AcousticModel:
     # Strings match no overload, so load() checks them at run time instead.
     load: Callable[..., object] = birdnet.load
     model = load("acoustic", version, backend, precision=precision)
     if not isinstance(model, AcousticModel):
       raise TypeError(f"not an acoustic model: {type(model).__name__}")
     return model


   print(type(load_3_0("onnx")).__name__)
   print(type(load_acoustic("3.0", "onnx", "fp16")).__name__)

.. code-block:: text

   AcousticModelV3_0
   AcousticModelV3_0

mypy 2.3.0 with ``--strict`` reports no error in this script. Without ``is_backend`` it
reports the overload error above and
:extmsg:`Returning Any from function declared to return "AcousticModelV3_0"`.
``load_3_0`` passes no ``precision``, because with a backend typed
:data:`~birdnet.MODEL_BACKENDS` only ``"fp32"`` type-checks: ``pb`` and ``pt`` take no
other.

.. _typing-annotations:

Annotate models, sessions and results
-------------------------------------

The analysis methods of the models, and ``run`` and ``run_arrays`` of the sessions, are
annotated with the class they return.

.. versionchanged:: next
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the result class they return, in place of its base class.

Code that takes more than one class needs a union or a base class:

* any acoustic model: the union of the three model classes
  (:ref:`acoustic-models-any-class`);
* either session: the union of the two session classes, or
  ``AcousticSessionBase[Any, Any, Any]`` for code that only cancels or ends it
  (:ref:`api-sessions-base`);
* the file and the array variant of a result: the base class of its kind,
  :class:`~birdnet.AcousticPredictionResultBase` or
  :class:`~birdnet.AcousticEncodingResultBase` (:ref:`api-results-classes`);
* a prediction or an encoding result: the union of the two base classes, narrowed with
  :func:`isinstance` where a member differs (:ref:`api-results-any-kind`).

Before you call :meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files` on
a result typed with the base class, narrow it to its file variant with
:func:`isinstance`. Otherwise mypy reports
:extmsg:`"AcousticPredictionResultBase" has no attribute "get_unprocessed_files"`.

Test for Perch v2 with :func:`isinstance`, not with its version:
:meth:`~birdnet.AcousticModelPerchV2.get_version` returns ``"v2"``, a value its
annotation :data:`~birdnet.ACOUSTIC_MODEL_VERSIONS` lacks, so ``mypy --strict`` reports
``model.get_version() == "v2"`` as a ``comparison-overlap`` error.

.. _typing-public-api:

Depend on the public API only
-----------------------------

Import names from ``birdnet`` and use only those in ``birdnet.__all__``, which a test of
the repository pins (:ref:`api-changes-between-releases`). Any other name can change in
any release (:ref:`api-public-and-internal`), such as:

* ``DownloadError``: catch :exc:`ValueError`, and import it only where you must tell a
  failed download apart (:ref:`downloads-errors`);
* the internal names of values without an exported type, such as those of
  ``year_round_aggregation``: write a ``Literal`` type of your own
  (:ref:`constants-not-exported`);
* the classes of the statistics in :class:`~birdnet.AcousticProgressStats`: read their
  objects without importing the classes.

Require at least the newest release that the version notes on the API pages name for
what your code uses: ``birdnet>=1.4.0`` for the names on this page, the development
version for the annotations in the note under `Annotate models, sessions and results`_.
:ref:`The installation guide <installation-check>` shows how to read the installed
release.
