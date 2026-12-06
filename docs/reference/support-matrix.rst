Support matrix
==============

This page lists every combination of model, version, backend and precision that
:func:`birdnet.load`, :func:`birdnet.load_custom` and :func:`birdnet.load_perch_v2`
accept, with the runtime each one needs and the limits it sets on an analysis. The
tables are generated from the code of this release. A load call outside them raises an
exception before anything is downloaded; :ref:`the API reference <loading-check-order>`
gives the order of the checks.

Official models
---------------

:func:`birdnet.load` accepts these combinations and returns the class in the Returns
column:

.. bn-support-matrix::
   :columns: model-type, version, backend, precisions, library, runtime, returns

Model
   ``acoustic`` for a model that identifies species in audio, ``geo`` for the geo
   model, which predicts the species expected at a location and week.

Precision
   The values of the ``precision`` keyword argument, which chooses the model file (see
   `Precisions`_).

Library
   The values of the ``library`` keyword argument, which chooses the interpreter of a
   ``tf`` file: ``"tflite"``, the default, is part of TensorFlow; ``"litert"`` is the
   ``ai-edge-litert`` package, which needs no TensorFlow (:ref:`backends-tf`).

Runtime
   The package the combination runs on. If it is not installed, :func:`~birdnet.load`
   raises :exc:`ValueError`. :ref:`The installation page <installation-runtimes>` says
   which install brings each runtime on which platform and Python.

A combination the table does not list raises :exc:`ValueError`. The one exception is
``library="litert"`` on the geo 3.0 ``tf`` model, described under
:ref:`support-matrix-geo-3-0-tf`. The first call below passes both keyword arguments;
the second asks for a backend that BirdNET 2.4 does not offer:

.. code-block:: python

   import birdnet

   model = birdnet.load("acoustic", "3.0", "tf", precision="fp16", library="litert")
   print(type(model).__name__)

   try:
     birdnet.load("acoustic", "2.4", "onnx")
   except ValueError as error:
     print(error)

.. code-block:: text

   AcousticModelV3_0
   Unsupported backend 'onnx' for acoustic model v2.4. Supported backends are: tf, pb.

.. _support-matrix-geo-3-0-tf:

Geo 3.0 on the ``tf`` backend
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geo 3.0 model on the ``tf`` backend needs TensorFlow 2.18 or 2.19 and does not run
on LiteRT. Otherwise :func:`~birdnet.load` and :func:`~birdnet.load_custom` raise
:exc:`RuntimeError`:

* with any other TensorFlow, :errmsg:`The geo model v3.0 TF backend requires
  TensorFlow …, but … is installed`;
* with ``library="litert"``, :errmsg:`The geo model v3.0 TF backend is not supported
  with ai_edge_litert`.

Those two TensorFlow versions have no wheels for Python 3.13 and newer or for an Intel
Mac. The ``pb`` backend runs the geo 3.0 model on the installed TensorFlow without a
version check, and ``onnx`` and ``pt`` need no TensorFlow.
:ref:`The installation page <installation-tensorflow>` shows how to pin a TensorFlow
version.

.. _support-matrix-official-limits:

Limits of the official models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The export each backend runs limits some arguments of an analysis. For the official
acoustic models:

.. bn-support-matrix::
   :model-type: acoustic
   :columns: version, backend, batch, segment, embeddings, sigmoid, devices

Batch size
   The largest ``batch_size``. ``1`` means a static batch dimension in the export;
   workers still run in parallel.

Segment
   The ``segment_size_s`` values accepted:

   * a plain length such as "3 s": the model's methods have no ``segment_size_s``
     argument;
   * "any (default 3 s)": any positive, finite length, except on a Mac's GPU (see
     `Devices`_); a length too short for the model fails the run instead
     (:ref:`known-limitations-short-segments`);
   * "3 s only": the export takes a fixed input of 3 s and refuses any other value.

Embeddings
   Whether ``encode``, ``encode_arrays`` and ``encode_session`` work.

Sigmoid in model
   * ``yes``: the export applies the sigmoid itself and outputs scores, and
     ``apply_softmax=True`` is refused;
   * ``no``: the model outputs logits, and ``apply_sigmoid`` decides whether birdnet
     turns them into scores.

   :ref:`The scores guide <scores-per-model>` explains both.

Devices
   The ``device`` values accepted, explained under `Devices`_.

The geo models take no batch size, segment length or embeddings; only the device limits
them:

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, devices

.. _support-matrix-perch-v2:

Perch v2
--------

:func:`birdnet.load_perch_v2` loads Google's Perch v2 model in one combination and
returns an :class:`~birdnet.AcousticModelPerchV2`. The columns mean what they mean for
the :ref:`official models <support-matrix-official-limits>`.

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices, batch, segment, embeddings, sigmoid

The ``device`` argument of :func:`~birdnet.load_perch_v2` chooses which of two builds of
the model is downloaded, not the device an analysis runs on
(:ref:`backends-device-geo-perch`).

Perch v2 does not run on an Intel Mac, where :func:`~birdnet.load_perch_v2` raises
:exc:`OSError` (:errmsg:`The Perch v2 model is not supported on Intel macOS
systems.`). With a TensorFlow older than 2.20 it raises :exc:`RuntimeError`.
:doc:`/guides/perch` explains its outputs, which are logits by default, and its labels.

Custom models
-------------

:func:`birdnet.load_custom` loads a model from your own files and downloads nothing. It
accepts these combinations and returns the same class as :func:`~birdnet.load` for the
model type and for the version given or read from the file.

.. bn-support-matrix::
   :kind: custom
   :columns: model-type, version, backend, precisions, arguments, runtime

The Extra arguments column lists the keyword arguments each combination takes; any
other raises :exc:`ValueError`.

``library``
   Works as for the official models.

``is_raven``
   ``True`` reads a Raven export of BirdNET-Analyzer, ``False`` a SavedModel in the
   layout of the official model. The default is ``True`` for version ``"2.4"`` and
   ``False`` for ``"3.0"``, as the Backend column marks.

``classifier_type``
   Checked against :data:`birdnet.VALID_CUSTOM_CLASSIFIER_TYPES`, but without effect:
   the layout of a classifier is read from its file.

``version="auto"`` reads the version from the file and works for acoustic ``tf`` models
only.

``model`` is the path of:

* ``tf``: a file with the suffix ``.tflite``;
* ``pb``: a SavedModel folder that holds ``saved_model.pb``,
  ``variables/variables.data-00000-of-00001`` and ``variables/variables.index``;
* ``pt``: a TorchScript file with the suffix ``.pt``;
* ``onnx``: a file with the suffix ``.onnx``.

The suffix must be lowercase: ``model.TFLITE`` is refused.
:ref:`The custom classifiers guide <custom-classifiers-exports>` shows which files of a
BirdNET-Analyzer export to pass.

.. _support-matrix-custom-limits:

Limits of the custom models
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The columns mean what they mean for the
:ref:`official models <support-matrix-official-limits>`. For a custom file, the Sigmoid
in model column gives what birdnet assumes: it does not check the outputs
(:ref:`scores-per-model`).

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :columns: version, backend, batch, segment, embeddings, sigmoid, devices

Where a cell says "depending on the file", :func:`~birdnet.load_custom` inspects the
``tf`` file and picks a backend by what it finds: whether the file exposes embeddings
and, on the 3.0 base, whether it fixes its input to 3 s.
:func:`birdnet.inspect_custom_tflite` reports both before you load the file.

The file is not inspected in two cases:

* With ``check_validity=False`` and an explicit version, the file is taken to expose
  embeddings and to take any input length. A file without embeddings then fails only
  in an analysis that encodes, and a file with a fixed input only in one with another
  segment length.
* With version ``"2.4"`` and ``precision="fp16"`` or ``"int8"``, the file is read in
  the tensor layout of the official quantized 2.4 files, and ``check_validity=True``
  only opens it and counts its outputs.

The custom geo models are limited by the device alone, as the official ones are:

.. bn-support-matrix::
   :kind: custom
   :model-type: geo
   :columns: version, backend, devices

A custom geo 3.0 ``pt`` model must return logits: the backend applies the sigmoid,
because the official TorchScript export ends without one.

.. _support-matrix-precisions:

Precisions
----------

``precision`` chooses a file. Each precision of an official model is a file and a
download of its own; for a custom model, pass the precision of your file. ``"fp32"`` is
the default and every combination offers it; ``"fp16"`` and ``"int8"`` exist where the
Precision columns list them.

``half_precision=True``, an argument of every analysis method of the acoustic and geo
models, chooses no file. It casts the outputs to ``float16`` after inference, so the
result stores scores or embeddings as ``float16``; the file and the inference stay the
same.

.. _support-matrix-devices:

Devices
-------

The Devices columns list the ``device`` values birdnet accepts for a combination.
:doc:`/reference/backends` gives the full grammar of ``device`` (``"GPU:1"``, a list of
devices for several workers) and the GPU providers.

CPU
   Every combination. The ``tf`` backend accepts ``"CPU"`` exactly, not ``"CPU:0"``.

GPU
   The ``pb``, ``pt`` and ``onnx`` backends, on a GPU that their runtime can use:
   :ref:`the backends reference <backends-overview>` names it for each. On a Mac,
   ``onnx`` runs on the GPU only as described under Mac GPU, and ``pt`` never does.
   :ref:`The GPU guide <gpus-install>` has the install commands.

Mac GPU
   :bdg-warning:`experimental` ``device="GPU"`` on a Mac with Apple silicon runs the
   official acoustic 3.0 model on the ``onnx`` backend in ``fp32`` through CoreML,
   with nothing to install beyond birdnet. It takes 3 s segments only, needs the
   ``spawn`` start method (birdnet's default) and an ONNX Runtime that has the CoreML
   provider, and takes no custom model (:ref:`mac-gpu-requirements`).
   :doc:`/deployment/mac-gpu` describes the path.

   .. versionadded:: next

.. _support-matrix-checks:

When a limit is checked
-----------------------

A request outside the tables fails at one of three moments: when the model is loaded,
when a session is created, or when the model runs.

When the model is loaded
^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~birdnet.load`, :func:`~birdnet.load_custom` and :func:`~birdnet.load_perch_v2`
check the combination, the precision, the keyword arguments and the runtime before
anything is downloaded, and raise :exc:`ValueError`. Three cases raise another type:

* :exc:`RuntimeError` for the geo 3.0 ``tf`` model on LiteRT or another TensorFlow;
* :exc:`RuntimeError` for Perch v2 on a TensorFlow older than 2.20;
* :exc:`OSError` for Perch v2 on an Intel Mac.

:func:`~birdnet.load_custom` also checks the paths and, with ``check_validity=True`` or
``version="auto"``, opens the model in a subprocess.

When a session is created
^^^^^^^^^^^^^^^^^^^^^^^^^

``predict``, ``predict_arrays``, ``encode``, ``encode_arrays``, ``predict_session`` and
``encode_session`` create a session. They raise :exc:`ValueError` for a
``batch_size``, ``segment_size_s`` or ``device`` outside its column, for encoding where
the Embeddings column says ``no``, and for ``apply_softmax=True`` where the sigmoid is
in the model. The geo models check the device in ``predict`` and ``predict_session``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - Request
     - Message
   * - ``batch_size`` above the Batch size column
     - :errmsg:`batch_size=… is not supported by the '…' backend of this model: its
       export has a static batch dimension of ….`
   * - ``segment_size_s`` other than 3 s where the column says "3 s only"
     - :errmsg:`segment_size_s=… is not supported by the '…' backend of this model:
       its export takes a fixed input of … samples (… s).`
   * - Encoding without embeddings
     - :errmsg:`loaded backend does not support embeddings`
   * - ``apply_softmax=True`` where the sigmoid is in the model
     - :errmsg:`apply_softmax is not supported for …: the export applies a sigmoid
       inside the model graph`
   * - A ``device`` other than ``"CPU"`` on ``tf``
     - :errmsg:`device '…' is not available for the '…' backend: its TFLite
       interpreter runs on the CPU only, so device must be 'CPU'`

When the model runs
^^^^^^^^^^^^^^^^^^^

Whether the GPU can be used shows only when the runtime opens the model, and what a
custom ``tf`` file loaded without inspection holds only when it runs a batch. For an
acoustic model, except with ``onnx`` on a Mac's GPU, both happen in a worker, which
fails the run with a :exc:`RuntimeError`; :ref:`the backends reference
<backends-device-checks>` says where a GPU that cannot be used raises, also on a Mac's
GPU and for a geo model.
