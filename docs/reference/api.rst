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

The public API of birdnet is every name in ``birdnet.__all__``, with the members that
these pages document.

.. currentmodule:: birdnet

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/reference/api/loading`

      ``load``, ``load_custom``, ``load_perch_v2`` and ``inspect_custom_tflite``.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-models`

      What the three acoustic model classes share, and their differing defaults.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-v3-0`

      The BirdNET 3.0 model.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-v2-4`

      The BirdNET 2.4 model.

   .. container:: bn-card

      :doc:`/reference/api/acoustic-model-perch-v2`

      The Perch v2 model, whose predictions are logits by default.

   .. container:: bn-card

      :doc:`/reference/api/sessions`

      The prediction and encoding sessions.

   .. container:: bn-card

      :doc:`/reference/api/results`

      The acoustic result classes, their arrays and exports.

   .. container:: bn-card

      :doc:`/reference/api/geo`

      The geo model, which predicts the species expected at a location and week, with
      its session and result.

   .. container:: bn-card

      :doc:`/reference/api/progress`

      Progress updates, download progress callbacks and the package logger.

   .. container:: bn-card

      :doc:`/reference/api/constants`

      The ``Literal`` types, the ``VALID_`` lists and the defaults of the loaders.

.. _api-public-names:

Public names
------------

Every name in ``birdnet.__all__``, by kind, each linked to its entry.

Functions
^^^^^^^^^

.. bn-api-index::
   :kinds: functions

Classes
^^^^^^^

Your code gets these objects from birdnet, such as a model from a loader or a result
from an analysis, so the entries show no constructor.

.. bn-api-index::
   :kinds: classes

Type aliases
^^^^^^^^^^^^

Types for annotations, most of them the values of a string argument of the loaders.

.. bn-api-index::
   :kinds: aliases

Constants
^^^^^^^^^

The ``VALID_`` lists and the defaults of ``precision``, ``lang`` and ``library``.

.. bn-api-index::
   :kinds: constants

.. _api-public-and-internal:

Public and internal names
-------------------------

Import a public name from ``birdnet``, not from the module that defines it. These are
internal, and a release can rename, move or remove them:

* the modules of the package, such as ``birdnet.globals`` and ``birdnet.utils``, and
  every path through them, even to a public object;
* names that ``birdnet`` holds but ``birdnet.__all__`` does not list, such as
  ``init_package_logger``: test a name with ``name in birdnet.__all__``, not with
  ``hasattr``;
* the members of public classes that these pages do not document, such as
  ``backend_type``, ``backend_kwargs`` and the classmethods ``load`` and
  ``load_custom`` of the model classes.

birdnet exports no exception class: catch the built-in class that an entry's Raises
section names (:ref:`errors-phases`).

.. _api-changes-between-releases:

Changes between releases
------------------------

A test pins ``birdnet.__all__``, and no release since 1.0.0 has removed a name. The
changelog lists added names under Added, such as those of
:ref:`birdnet 1.4.0 <changelog-v1-4-0-added>` (:ref:`how to import them
<upgrading-public-names>`).

.. _api-reading-an-entry:

Reading an entry
----------------

Each entry is generated from the docstring, which ``help()`` shows in a terminal. In a
signature, parameters before ``/`` are positional-only and those after ``*``
keyword-only. Raises names the exception classes; :doc:`/help/troubleshooting` lists
their messages. "Added in the development version" marks a change that the changelog
lists under Unreleased.
