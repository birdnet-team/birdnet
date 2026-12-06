Support matrix
==============

Every combination of model, version, backend and precision that :func:`birdnet.load`,
:func:`birdnet.load_custom` and :func:`birdnet.load_perch_v2` accept, with its runtime
and the limits it sets on an analysis. The tables are generated from the code. A load
call outside them raises before anything is downloaded (:ref:`loading-check-order`).

Official models
---------------

.. bn-support-matrix::
   :columns: model-type, version, backend, precisions, library, runtime, returns

Any other combination raises :exc:`ValueError`, and so does a runtime that is not
installed (:ref:`installation-runtimes`). ``precision`` chooses the file
(`Precisions`_), ``library`` the interpreter of a ``tf`` file (:ref:`backends-tf`).

.. _support-matrix-platforms:

Platforms and versions
^^^^^^^^^^^^^^^^^^^^^^

A runtime runs only where it has wheels (:ref:`installation-runtimes`):

* **Python 3.15**: only the ``pt`` backend runs (``birdnet[pt]``), with the 3.0 models
  and custom ``pt`` models; not on an Intel Mac.
* **Intel Mac**: no LiteRT. ONNX Runtime runs on Python 3.11 to 3.13, TensorFlow 2.16
  and PyTorch on 3.11 and 3.12 only, so from Python 3.14 on nothing runs. Perch v2 does
  not run at all (`Perch v2`_).
* **TensorFlow**: the geo 3.0 model on ``tf`` needs 2.18 or 2.19
  (:ref:`support-matrix-geo-3-0-tf`) and Perch v2 2.20 or newer, so one environment
  cannot run both.

.. _support-matrix-geo-3-0-tf:

Geo 3.0 on the ``tf`` backend
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geo 3.0 model on the ``tf`` backend needs TensorFlow 2.18 or 2.19, which have no
wheels for Python 3.13 and newer or for an Intel Mac, and does not run on LiteRT.
Otherwise :func:`~birdnet.load` and :func:`~birdnet.load_custom` raise
:exc:`RuntimeError`:

* with any other TensorFlow, :errmsg:`The geo model v3.0 TF backend requires
  TensorFlow …, but … is installed`;
* with ``library="litert"``, :errmsg:`The geo model v3.0 TF backend is not supported
  with ai_edge_litert`.

The ``pb`` backend runs it without a version check, and ``onnx`` and ``pt`` need no
TensorFlow. To pin the version:

.. code-block:: bash

   pip install "birdnet[tf]" "tensorflow>=2.18,<2.20"

.. _support-matrix-official-limits:

Limits of the official models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. bn-support-matrix::
   :model-type: acoustic
   :columns: version, backend, batch, segment, embeddings, sigmoid, devices

Batch size
   The largest ``batch_size``. ``1`` is a static batch dimension of the export;
   workers still run in parallel.

Segment
   The ``segment_size_s`` values accepted. A plain length: the methods have no
   ``segment_size_s``. "any (default 3 s)": any positive, finite length, except on a
   Mac's GPU; one too short for the model fails the run
   (:ref:`known-limitations-short-segments`). "3 s only": the export takes a fixed
   input of 3 s and refuses any other value.

Embeddings
   Whether ``encode``, ``encode_arrays`` and ``encode_session`` work.

Sigmoid in model
   ``yes``: the export outputs scores, and ``apply_softmax=True`` is refused. ``no``:
   it outputs logits, and ``apply_sigmoid`` decides whether birdnet turns them into
   scores (:ref:`scores-per-model`).

The geo models are limited by the device alone:

.. bn-support-matrix::
   :model-type: geo
   :columns: version, backend, devices

.. _support-matrix-perch-v2:

Perch v2
--------

:func:`birdnet.load_perch_v2` loads Google's Perch v2 in one combination:

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices, batch, segment, embeddings, sigmoid

On an Intel Mac it raises :exc:`OSError` (:errmsg:`The Perch v2 model is not supported
on Intel macOS systems.`), with a TensorFlow older than 2.20 :exc:`RuntimeError`.
Its ``device`` argument chooses which build is downloaded
(:ref:`backends-device-geo-perch`). :doc:`/guides/perch` explains its outputs, which
are logits by default.

Custom models
-------------

:func:`birdnet.load_custom` loads your own files and downloads nothing. It returns the
class that :func:`~birdnet.load` returns for the model type and version.

.. bn-support-matrix::
   :kind: custom
   :columns: model-type, version, backend, precisions, arguments, runtime

A keyword argument outside the Extra arguments column raises :exc:`ValueError`.

``library``
   As for the official models.

``is_raven``
   ``True`` reads a Raven export of BirdNET-Analyzer, ``False`` a SavedModel in the
   layout of the official model. The Backend column marks the default.

``classifier_type``
   Checked against :data:`birdnet.VALID_CUSTOM_CLASSIFIER_TYPES`, but without effect:
   the layout of a classifier is read from its file.

``version="auto"`` reads the version from the file, for acoustic ``tf`` models only.
``model`` is a ``.tflite``, ``.pt`` or ``.onnx`` file, the suffix in lowercase, or for
``pb`` a SavedModel folder with ``saved_model.pb``,
``variables/variables.data-00000-of-00001`` and ``variables/variables.index``
(:ref:`custom-classifiers-exports`).

.. _support-matrix-custom-limits:

Limits of the custom models
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The columns are those of the official models. For a custom file, Sigmoid in model is
what birdnet assumes: it does not check the outputs.

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :columns: version, backend, batch, segment, embeddings, sigmoid, devices

Where a cell says "depending on the file", :func:`~birdnet.load_custom` inspects the
``tf`` file: whether it exposes embeddings and, on the 3.0 base, whether it fixes its
input to 3 s. :func:`birdnet.inspect_custom_tflite` reports both before loading. The
file is not inspected:

* with ``check_validity=False`` and an explicit version: it is taken to expose
  embeddings and take any input length, so a file that does not fails only in the
  analysis that needs it;
* with version ``"2.4"`` and ``precision="fp16"`` or ``"int8"``: it is read in the
  layout of the official quantized 2.4 files.

.. bn-support-matrix::
   :kind: custom
   :model-type: geo
   :columns: version, backend, devices

A custom geo 3.0 ``pt`` model must return logits: the backend applies the sigmoid.

.. _support-matrix-precisions:

Precisions
----------

``precision`` chooses a file: each precision of an official model is a download of its
own, and for a custom model you pass the precision of your file. ``"fp32"`` is the
default and always offered.

``half_precision=True`` of the analysis methods chooses no file: it casts the scores or
embeddings to ``float16`` after inference.

.. _support-matrix-devices:

Devices
-------

The Devices columns list the ``device`` values a combination accepts;
:ref:`backends-device` gives the grammar.

CPU
   Every combination. The ``tf`` backend accepts ``"CPU"`` exactly, not ``"CPU:0"``.

GPU
   ``pb``, ``pt`` and ``onnx``, on a GPU their runtime can use
   (:ref:`backends-overview`, :ref:`gpus-install`). On a Mac, ``onnx`` runs on the GPU
   only as Mac GPU, and ``pt`` never.

Mac GPU
   :bdg-warning:`experimental` ``device="GPU"`` on a Mac with Apple silicon runs the
   official acoustic 3.0 model on ``onnx`` in ``fp32`` through CoreML, with nothing to
   install beyond birdnet. It takes 3 s segments only, needs the ``spawn`` start method
   (birdnet's default) and an ONNX Runtime with the CoreML provider, and takes no
   custom model (:ref:`mac-gpu-requirements`).

   .. versionadded:: next

.. _support-matrix-checks:

When a limit is checked
-----------------------

When the model is loaded
   :func:`~birdnet.load`, :func:`~birdnet.load_custom` and
   :func:`~birdnet.load_perch_v2` check the combination, precision, keyword arguments
   and runtime before any download, and raise :exc:`ValueError`; the exceptions are
   the :exc:`RuntimeError` and :exc:`OSError` above. :func:`~birdnet.load_custom` also
   checks the paths and, with ``check_validity=True`` or ``version="auto"``, opens the
   model in a subprocess.

When a session is created
   ``predict``, ``encode``, their ``_arrays`` forms, ``predict_session`` and
   ``encode_session`` raise :exc:`ValueError` for a value outside the limit columns.
   The geo models check the device in ``predict`` and ``predict_session``.

When the model runs
   Whether a GPU can be used, and what a custom ``tf`` file loaded without inspection
   holds, show only here. In an acoustic worker that fails the run with a
   :exc:`RuntimeError` (:ref:`backends-device-checks`).

The messages of a session that refuses a request:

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
