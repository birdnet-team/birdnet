Typing and configuration
========================

birdnet exports the values of each argument of :func:`~birdnet.load` and
:func:`~birdnet.load_custom` that takes a fixed set of strings, such as ``backend`` and
``lang``: ``VALID_`` lists to check settings at run time and ``Literal`` types for
annotations (:doc:`/reference/api/constants`).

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

The same lists fill the menus of a user interface: sort or filter a copy, since the
loaders check against the lists themselves (:ref:`constants-shared-lists`). No public
name lists the backends and precisions of one version
(:doc:`/reference/support-matrix`), the names of the languages
(:ref:`species-lists-languages`) or the installed runtimes (:ref:`installation-check`).

.. _typing-load:

Type-check calls to load
------------------------

birdnet ships ``py.typed`` and the stub ``birdnet/model_loader.pyi``, with overloads of
``load`` and ``load_custom`` for each model type, version and backend:

* Literal arguments give the model class: ``birdnet.load("acoustic", "3.0", "onnx")``
  is an :class:`~birdnet.AcousticModelV3_0`. Each overload accepts only the
  ``precision``, ``lang`` and ``library`` values of its combination.
* A ``str`` matches no overload: mypy reports an error and types the model as ``Any``.
  A variable assigned a literal is a ``str`` to mypy too: annotate it, as in
  ``backend: birdnet.MODEL_BACKENDS = "onnx"``, or declare it ``Final``.

.. _typing-narrow:

Narrow strings from a settings file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``VALID_`` lists are typed ``list[str]``, so a test with ``in`` narrows nothing. Use
a :data:`typing.TypeGuard`, as ``is_backend`` does, or narrow the model that ``load``
returns with :func:`isinstance`, as ``load_acoustic`` does:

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

``load_3_0`` passes no ``precision``: with a backend typed
:data:`~birdnet.MODEL_BACKENDS` only ``"fp32"`` type-checks.

.. _typing-annotations:

Annotate models, sessions and results
-------------------------------------

The analysis methods and the ``run`` methods of the sessions are annotated with the
class they return. For code that takes more than one class, use the unions and base
classes of the API reference (:ref:`acoustic-models-any-class`,
:ref:`api-sessions-base`, :ref:`api-results-classes`, :ref:`api-results-any-kind`), and
narrow with :func:`isinstance` before you call a member of one variant. Test for Perch
v2 with :func:`isinstance` too: its version, ``"v2"``, is not in
:data:`~birdnet.ACOUSTIC_MODEL_VERSIONS`.

.. versionchanged:: 1.7.0
   ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` are annotated with
   the result class they return, in place of its base class.

.. _typing-public-api:

Depend on the public API only
-----------------------------

Use only names from ``birdnet.__all__``: any other name, such as ``DownloadError``, can
change in any release (:ref:`api-public-and-internal`,
:ref:`api-changes-between-releases`).
