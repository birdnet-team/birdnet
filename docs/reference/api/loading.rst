Loading models
==============

Three functions return a model: :func:`~birdnet.load` an official BirdNET model,
:func:`~birdnet.load_custom` a model from your own files and
:func:`~birdnet.load_perch_v2` Google's Perch v2. A fourth,
:func:`~birdnet.inspect_custom_tflite`, describes a custom TFLite classifier before you
load it. None of them opens the model in your process; an analysis opens it when it
starts, and :ref:`Processes and the main guard <processes-your-process>` says in which
process.

.. currentmodule:: birdnet

The classes the loaders return are documented on :doc:`/reference/api/acoustic-models`
and :doc:`/reference/api/geo`. ``/`` and ``*`` in a signature mark positional-only and
keyword-only arguments (:ref:`api-reading-an-entry`), so
``load("acoustic", "3.0", "onnx", "fp16")`` raises :exc:`TypeError`. The four functions
compare string arguments as written: a version is a string (``"3.0"``, never ``3.0``),
and names are case-sensitive (``"CPU"``, never ``"cpu"``).

Official models
---------------

``load`` accepts these combinations of model type, version and backend, each in the
precisions listed. :doc:`/reference/support-matrix` adds the runtime and the limits of
each combination, and :doc:`/get-started/choose-a-model` helps you pick one.

.. bn-support-matrix::
   :columns: model-type, version, backend, precisions, returns

The source annotates ``load`` with a broader return type (:ref:`api-reading-an-entry`);
a type checker reads the stub that ships with birdnet instead, which gives the class of
the Returns column for literal arguments (:ref:`typing-load`).

.. autofunction:: load

Custom models
-------------

``load_custom`` reads a model and its labels from your files and never downloads. It
accepts these combinations; the keyword arguments it takes in ``**model_kwargs`` differ
between them, and so does the default of ``is_raven``.
:doc:`/guides/custom-classifiers` shows how to load each kind of export.

.. bn-support-matrix::
   :kind: custom
   :columns: model-type, version, backend, arguments, precisions

.. autofunction:: load_custom

Perch v2
--------

Perch v2 has a loader of its own: it comes as two TensorFlow SavedModels, one built for
the CPU and one for the GPU, with its own labels and no ``lang`` argument. The
:doc:`Perch v2 guide </guides/perch>` covers its requirements and its outputs, which are
logits by default.

.. autofunction:: load_perch_v2

Inspecting a TFLite classifier
------------------------------

``inspect_custom_tflite`` tells you, before you call ``load_custom``, which ``version``
a TFLite classifier needs and how many lines its labels file must have. ``load_custom``
runs the same inspection with ``version="auto"`` and, with ``check_validity``, on every
acoustic TFLite file except a 2.4 file in ``"fp16"`` or ``"int8"``.

.. autofunction:: inspect_custom_tflite

.. autoclass:: CustomTFLiteInfo

.. _loading-check-order:

Order of the checks
-------------------

Each loader checks in a fixed order and raises at the first check that fails, so a call
with several mistakes reports the first one in these lists.

Checks of ``load``
^^^^^^^^^^^^^^^^^^

1. ``model_type``.
2. ``backend``.
3. TensorFlow is installed, if the backend needs it: ``"pb"``, and ``"tf"`` without
   ``library`` or with ``library="tflite"``.
4. ``precision`` is one of :bn-const:`birdnet.globals.VALID_MODEL_PRECISIONS | list`.
5. ``version`` is a version of the model type.
6. ``lang`` is a language of that version.
7. The model offers ``backend``.
8. The model and backend offer ``precision``.
9. The keyword arguments: ``library`` only, and only with ``backend="tf"``.
10. The runtime of the backend:

    * ``"pt"``: PyTorch;
    * ``"onnx"``: a working ONNX Runtime;
    * ``"tf"``: the value of ``library``, then for the geo 3.0 model ``"tflite"`` and
      TensorFlow 2.18 or 2.19 (:exc:`RuntimeError`), then ``ai-edge-litert`` if
      ``library="litert"``.

11. The files missing from the model cache are downloaded, and the labels in ``lang``
    are read.

Steps 1 to 10 raise :exc:`ValueError`, except the geo 3.0 check, and read neither the
network nor the model cache: a wrong argument never starts a download.

Checks of ``load_custom``
^^^^^^^^^^^^^^^^^^^^^^^^^

1. ``model_type``, ``backend`` and TensorFlow, as in steps 1 to 3 of ``load``.
2. ``model`` exists, as a file or a folder.
3. ``species_list`` is a file.
4. ``precision`` is one of :bn-const:`birdnet.globals.VALID_MODEL_PRECISIONS | list`.
5. ``version``. With ``"auto"``, which only an acoustic model takes, the backend must be
   ``"tf"``, ``model`` a ``.tflite`` file and ``library`` usable; the file is then
   inspected in a subprocess, and its base version is used.
6. The version offers ``backend``, and the combination offers ``precision`` (for an
   acoustic ``"tf"`` model, in step 10).
7. ``model`` fits the backend: the suffix ``.tflite``, ``.pt`` or ``.onnx``, or a
   SavedModel folder with its files.
8. The keyword arguments the combination accepts.
9. The runtime, as in step 10 of ``load``.
10. The checks of an acoustic model's backend:

    * ``"tf"``: ``classifier_type``, then ``precision``. With ``check_validity``, a
      file that step 5 did not inspect is inspected now, unless it is a 2.4 file in
      ``"fp16"`` or ``"int8"``, which step 12 opens instead. An inspected file's base
      version must be ``version``, and with ``check_validity`` the labels are read and
      must number as many as the file's outputs.
    * ``"pb"``: ``is_raven`` is a :class:`bool`.

11. The labels are read, also with ``check_validity=False``: a file that cannot be read
    or is empty raises.
12. With ``check_validity``, a model whose outputs step 10 did not count is opened by
    its runtime in a subprocess, on the CPU, and its number of outputs compared with
    the number of labels.

Every check raises :exc:`ValueError`, except the geo 3.0 check in step 9.

Steps 5, 10 and 12 start a process and wait for it, at most
:bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s per check, so a script
calls ``load_custom`` under ``if __name__ == "__main__":`` (:ref:`processes-calls`).
An error inside that process arrives as the ``__cause__`` of the :exc:`ValueError`. If
its class is not a Python builtin, it arrives there as a :exc:`RuntimeError` that names
the class, so your process does not import the runtime to read it.

Checks of ``load_perch_v2``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. The machine is not an Intel Mac (:exc:`OSError`).
2. ``device`` is ``"CPU"`` or ``"GPU"`` (:exc:`ValueError`).
3. TensorFlow is installed (:exc:`ValueError`).
4. TensorFlow is 2.20 or newer (:exc:`RuntimeError`). This step imports TensorFlow into
   your process.
5. The model of ``device`` is downloaded if it is missing, and its labels are read.

.. _loading-download-errors:

Download errors
---------------

``load`` and ``load_perch_v2`` download what is missing from the model cache in the
calling thread. A download that fails raises one of these:

* ``DownloadError``, a subclass of :exc:`ValueError` in ``birdnet.utils.downloads``
  that is not part of the public API: ``BIRDNET_OFFLINE`` refuses the download, the
  server answers with a status other than 200, or the number of bytes received differs
  from the expected size. Its ``status_code`` holds the HTTP status, or ``None`` when
  ``BIRDNET_OFFLINE`` refused the download.
* :exc:`OSError`: a network error that outlasts the retries (the exceptions of
  ``requests`` are subclasses of :exc:`OSError`), a cache folder that cannot be
  written, or a :exc:`TimeoutError` while waiting for another process that downloads
  the same files.
* :exc:`RuntimeError`: a downloaded file does not match its checksum, or a label file
  fails its check.

A handler for :exc:`ValueError` around ``load`` therefore catches a failed download as
well as the errors of steps 1 to 10 in :ref:`the check order <loading-check-order>`,
except the geo 3.0 check, which raises :exc:`RuntimeError`. To tell a failed download
apart, catch ``DownloadError`` first.

:doc:`/apps/downloads` shows how to report and handle downloads in an application, and
:doc:`/reference/cache` states the retry, lock and checksum rules.
