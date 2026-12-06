API reference
=============

.. toctree::
   :hidden:

   /reference/api/loading
   /reference/api/acoustic-models
   /reference/api/acoustic-model-v3-0
   /reference/api/acoustic-model-v2-4
   /reference/api/acoustic-model-perch-v2
   /reference/api/sessions
   /reference/api/results
   /reference/api/geo
   /reference/api/progress
   /reference/api/constants

The public API of birdnet is every name in ``birdnet.__all__``, with the members of
these names that the API pages document. You import each name from ``birdnet`` itself,
and removing one is a breaking change; everything else in the package is internal. This
page leads to the pages that document the names, lists every public name and explains
how to read an entry.

.. currentmodule:: birdnet

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/reference/api/loading`

      ``load``, ``load_custom``, ``load_perch_v2`` and ``inspect_custom_tflite``: the
      values they accept, the order of their checks and what they raise.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-models`

      What the three acoustic model classes share, and how the defaults of their
      analysis methods differ.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-v3-0`

      The BirdNET 3.0 model: its properties, its classmethods and its six analysis
      methods.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-v2-4`

      The BirdNET 2.4 model: its properties, its classmethods and its six analysis
      methods.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-perch-v2`

      The Perch v2 model: its properties, its classmethods and its six analysis
      methods, whose predictions are logits by default.

   .. container:: bn-card

      :doc:`/reference/api/sessions`

      The prediction and encoding sessions: the ``with`` block, ``run``,
      ``run_arrays``, ``cancel`` and ``end``.

   .. container:: bn-card

      :doc:`/reference/api/results`

      The six acoustic result classes: their arrays, their exports, and ``save`` and
      ``load``.

   .. container:: bn-card

      :doc:`/reference/api/geo`

      The geo model, which predicts the species expected at a location and week: its
      two classes, its session and its result with its exports.

   .. container:: bn-card

      :doc:`/reference/api/progress`

      ``AcousticProgressStats``, the download progress callbacks and their events, and
      ``get_package_logger``.

   .. container:: bn-card

      :doc:`/reference/api/constants`

      The ``Literal`` types, the ``VALID_`` lists and the defaults of the loaders'
      arguments, with their values.

.. _api-public-names:

Public names
------------

Every name in ``birdnet.__all__``, by kind and in alphabetical order, each linked to its
entry. Functions and classes come with the first sentence of their docstring, type
aliases and constants with their name only.

Functions
^^^^^^^^^

.. bn-api-index::
   :kinds: functions

Classes
^^^^^^^

Your code gets the objects of these classes from birdnet, not by calling a class, so the
entries show no constructor:

* models from :func:`~birdnet.load`, :func:`~birdnet.load_custom` and
  :func:`~birdnet.load_perch_v2`;
* sessions from the ``predict_session`` and ``encode_session`` methods of a model;
* results from the analysis methods of a model, from ``run`` and ``run_arrays`` of a
  session, and from the classmethod ``load`` of a result class, which reads a saved
  result;
* a :class:`~birdnet.CustomTFLiteInfo` from :func:`~birdnet.inspect_custom_tflite`;
* an :class:`~birdnet.AcousticProgressStats` or a :class:`~birdnet.DownloadProgress` as
  the argument of your progress callback.

:class:`~birdnet.AcousticPredictionResultBase` and
:class:`~birdnet.AcousticEncodingResultBase` hold what the file and the array variant of
their kind share: annotate code that takes either variant with them.
:class:`~birdnet.AcousticSessionBase` suits only code that cancels or ends a session;
code that uses the result of ``run`` takes the union of the two session classes
(:ref:`annotations for sessions <api-sessions-base>`).

.. bn-api-index::
   :kinds: classes

Type aliases
^^^^^^^^^^^^

Types for annotations. Most are ``Literal`` types that name the values a string argument
of the loaders accepts. Two belong to the download progress API:
:data:`~birdnet.DownloadStatus`, the status of a download event, and
:data:`~birdnet.DownloadProgressCallback`, the type of a download progress callback.

.. bn-api-index::
   :kinds: aliases

Constants
^^^^^^^^^

Each ``VALID_`` list holds the values of the ``Literal`` type whose name follows the
prefix (:data:`~birdnet.VALID_MODEL_BACKENDS` those of
:data:`~birdnet.MODEL_BACKENDS`), for validating input and building menus.
:data:`~birdnet.MODEL_PRECISION_FP32`, :data:`~birdnet.MODEL_LANGUAGE_EN_US` and
:data:`~birdnet.LIBRARY_TF_DEFAULT` are the defaults of ``precision``, ``lang`` and
``library``.

.. bn-api-index::
   :kinds: constants

.. _api-public-and-internal:

Public and internal names
-------------------------

Import a public name from ``birdnet``, not from the module that defines it, which the
Source link of an entry points into. These are internal, and a release can rename, move
or remove them:

* the modules of the package, such as ``birdnet.globals`` and ``birdnet.utils``, and
  every path through them, even to a public object: ``birdnet.globals.MODEL_BACKENDS``
  is the same object as ``birdnet.MODEL_BACKENDS``, but only the second name is public;
* names that ``birdnet`` holds but ``birdnet.__all__`` does not list, such as
  ``init_package_logger``;
* the members of public classes that the API pages do not document: the properties
  ``backend_type`` and ``backend_kwargs`` and the classmethods ``load`` and
  ``load_custom`` of the model classes. Load a model with :func:`birdnet.load`,
  :func:`birdnet.load_custom` or :func:`birdnet.load_perch_v2`; the classmethod
  ``load`` of a result class is public.

birdnet 1.4.0, for example, split ``birdnet.utils.helper`` into eight modules, and two
of its functions can no longer be imported from it
(:ref:`changelog <changelog-v1-4-0-changed>`).

To tell a public name from an internal one in code, look it up in ``birdnet.__all__``.
``hasattr`` is not enough, because ``birdnet`` also holds names it imports for its own
use:

.. code-block:: python

   import birdnet
   from birdnet import AcousticModelV3_0

   model = birdnet.load("acoustic", "3.0", "onnx")
   print(isinstance(model, AcousticModelV3_0))

   # Importable from birdnet, but internal.
   name = "init_package_logger"
   print(hasattr(birdnet, name), name in birdnet.__all__)

.. code-block:: text

   True
   True False

Some internal names appear in this documentation all the same:

* :class:`~birdnet.acoustic.inference.core.perf_tracker.BufferStats`,
  :class:`~birdnet.acoustic.inference.core.perf_tracker.ProducerStats` and
  :class:`~birdnet.acoustic.inference.core.perf_tracker.WorkerStats`, the types of
  three attributes of :class:`~birdnet.AcousticProgressStats`. You read their objects
  but cannot import them from ``birdnet``, so
  :ref:`Progress, downloads and logging <api-progress-stage-stats>` documents them under
  their module path.
* A name that a page needs where no public one does the job, such as one of the
  exception classes below. The page says that the name is not public.

.. _api-exceptions:

Exceptions
^^^^^^^^^^

birdnet exports no exception class. The classes it defines for its own errors derive
from a built-in exception and live in internal modules, outside ``birdnet.__all__``.
Two of them are raised to your code:

* ``birdnet.utils.downloads.DownloadError``, a :exc:`ValueError`, which some download
  failures raise (:ref:`loading-download-errors`);
* ``birdnet.core.coreml.CoreMLError``, a :exc:`RuntimeError`, which entering a session
  on a Mac's GPU raises when the model cannot be prepared for CoreML, such as for lack
  of disk space, or does not start with it (:ref:`mac-gpu-disk`,
  :ref:`mac-gpu-failures`).

Others arrive only as the ``__cause__`` of another exception, such as
``birdnet.acoustic.inference.process_manager.PipelineThreadError``, a
:exc:`RuntimeError`: the cause of the :exc:`RuntimeError` of a run whose progress
dispatcher thread ended without reporting an error (:ref:`errors-failed-run`).

Catch each by the built-in class it derives from, without importing it. The Raises
section of an entry names that class, and :ref:`Error handling <errors-phases>` says
which classes each phase of a run raises.

.. _api-changes-between-releases:

Changes between releases
------------------------

A test in the repository, :repo:`src/birdnet_tests/test_public_api.py`, compares
``birdnet.__all__`` with a fixed list, so no name enters or leaves the public API
unnoticed. No release since 1.0.0 has removed a name. Three releases added names, which
the changelog lists under Added:

* :ref:`birdnet 1.1.0 <changelog-v1-1-0-added>`: the download progress API, with
  :func:`~birdnet.set_download_progress_callback` and
  :func:`~birdnet.download_progress_callback`;
* :ref:`birdnet 1.2.0 <changelog-v1-2-0-added>`: :func:`~birdnet.inspect_custom_tflite`
  and the :class:`~birdnet.CustomTFLiteInfo` it returns;
* :ref:`birdnet 1.4.0 <changelog-v1-4-0-added>`: :class:`~birdnet.AcousticModelV3_0`,
  :class:`~birdnet.GeoModelV3_0`, :class:`~birdnet.AcousticSessionBase`, the
  ``Literal`` types, the ``VALID_`` lists and the three defaults
  (:ref:`how to import them <upgrading-public-names>`).

To read the installed release in code, call ``importlib.metadata.version("birdnet")``:
``birdnet`` has no ``__version__`` attribute.

.. _api-reading-an-entry:

Reading an entry
----------------

The entries of functions, classes and their members are generated from the docstrings
in the source, so ``help(birdnet.load)`` shows the same docstring, unrendered, in a
terminal. An entry has these parts:

Signature
   The parameters with their defaults, without types. A signature longer than 72
   characters lists one parameter per line. Parameters before ``/`` are
   positional-only, those after ``*`` keyword-only. For a geo model:

   * ``geo_model.predict(42.5, -76.45, week=20)`` works;
   * ``geo_model.predict(42.5, -76.45, 20)`` raises :exc:`TypeError`, because
     ``week`` is keyword-only;
   * ``geo_model.predict(latitude=42.5, longitude=-76.45)`` raises :exc:`TypeError`,
     because ``latitude`` and ``longitude`` are positional-only.

Parameters
   Each parameter with its type and what it does. The type comes from the annotation in
   the source. A type that birdnet exports, such as
   :data:`~birdnet.DownloadProgressCallback`, shows by its name and links to its entry,
   here and under Returns; a ``Literal`` type that birdnet does not export shows its
   values, such as ``'max' | 'average'``.

Returns
   The type of the return value and what it holds.

Raises
   The exception classes the docstring documents for the call, each with its condition.
   :doc:`/help/troubleshooting` catalogues the exact messages.

Example
   A short script, on the functions of :doc:`/reference/api/loading` and on the session
   classes.

Version notes
   "Added in version 1.2.0" or "Changed in version 1.4.0" names the release whose
   changelog records the change. "Added in the development version" marks a change that
   the changelog lists under Unreleased, which no release contains yet.

Source
   Opens the code of the object on GitHub, at the release this documentation
   describes, or at the main branch for the development version.

The annotations of :func:`~birdnet.load` and :func:`~birdnet.load_custom` are broader
than their contract: ``model_type``, ``version`` and ``backend`` are typed plain
``str``, and the return value is a base class that is not public. Their Returns entries
name the four model classes, one for each model type and version. A type checker reads
the type stub ``birdnet/model_loader.pyi`` instead, which gives the class for literal
arguments, and both BirdNET acoustic classes for ``load_custom`` with
``version="auto"`` (:ref:`typing-load`).
