Loading models
==============

:func:`~birdnet.load` returns an official BirdNET model, :func:`~birdnet.load_custom` a
model from your own files and :func:`~birdnet.load_perch_v2` Google's Perch v2.
:func:`~birdnet.inspect_custom_tflite` describes a custom TFLite classifier before you
load it. None of them opens the model in your process; an analysis does
(:ref:`processes-your-process`).

.. currentmodule:: birdnet

The loaders compare string arguments as written: a version is a string (``"3.0"``,
never ``3.0``), and names are case-sensitive (``"CPU"``, never ``"cpu"``).

Official models
---------------

``load`` accepts these combinations, each in the precisions listed.
:doc:`/get-started/choose-a-model` helps you pick one.

.. bn-support-matrix::
   :columns: model-type, version, backend, precisions, returns

The source annotates ``load`` with a broader return type; a type checker reads the stub
that ships with birdnet, which gives the class of the Returns column for literal
arguments (:ref:`typing-load`).

.. autofunction:: load

Custom models
-------------

``load_custom`` reads a model and its labels from your files and never downloads. Its
keyword arguments differ between these combinations
(:doc:`/guides/custom-classifiers`):

.. bn-support-matrix::
   :kind: custom
   :columns: model-type, version, backend, arguments, precisions

.. autofunction:: load_custom

Perch v2
--------

Perch v2 has a loader of its own, without ``lang`` (:doc:`/guides/perch`).

.. autofunction:: load_perch_v2

Inspecting a TFLite classifier
------------------------------

``inspect_custom_tflite`` tells you which ``version`` a TFLite classifier needs and how
many lines its labels file must have. ``load_custom`` runs the same inspection for
``version="auto"`` and ``check_validity``.

.. autofunction:: inspect_custom_tflite

.. autoclass:: CustomTFLiteInfo

.. _loading-check-order:

Order of the checks
-------------------

Each loader raises at the first check that fails:

``load``
   ``model_type``, ``backend``, TensorFlow if the backend needs it, ``precision``,
   ``version``, ``lang``, the combination, ``library``, then the runtime. Only then
   does it download what is missing from the model cache, so a wrong argument never
   starts a download. Every check raises :exc:`ValueError`, except the one of the geo
   3.0 model on ``tf`` (:exc:`RuntimeError`).

``load_custom``
   The arguments, paths and runtime, then the checks that open the model: with
   ``version="auto"`` or ``check_validity``, each in a process of its own that waits at
   most :bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s, so call it
   under ``if __name__ == "__main__":`` (:ref:`processes-calls`). Every check raises
   :exc:`ValueError`, except the one of the geo 3.0 model on ``tf``. An error inside
   the process arrives as the ``__cause__``, and one whose class is not a Python
   builtin as a :exc:`RuntimeError` that names the class.

``load_perch_v2``
   Not an Intel Mac (:exc:`OSError`), ``device`` and TensorFlow (:exc:`ValueError`),
   TensorFlow 2.20 or newer (:exc:`RuntimeError`), which imports TensorFlow into your
   process, then the download.

.. _loading-download-errors:

Download errors
---------------

``load`` and ``load_perch_v2`` download in the calling thread; their Raises sections
list what a failed download raises. ``DownloadError`` is a :exc:`ValueError`, so a
handler for :exc:`ValueError` also catches a refused argument: catch ``DownloadError``
first to tell a failed download apart. Its ``status_code`` holds the HTTP status, or
``None`` when ``BIRDNET_OFFLINE`` refused the download. :doc:`/apps/downloads` shows
how to handle downloads in an application, and :doc:`/reference/cache` states the retry
and checksum rules.
