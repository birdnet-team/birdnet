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
installed (:ref:`installation-runtimes`).

.. _support-matrix-platforms:

Platforms and versions
^^^^^^^^^^^^^^^^^^^^^^

A runtime runs only where it has wheels (:ref:`installation-runtimes`):

* **Python 3.15**: only the ``pt`` backend runs (``birdnet[pt]``), with the 3.0 models,
  the geo 4.0 model and custom ``pt`` models; not on an Intel Mac.
* **Intel Mac**: no LiteRT. ONNX Runtime runs on Python 3.11 to 3.13, TensorFlow 2.16
  and PyTorch on 3.11 and 3.12 only, so from Python 3.14 on nothing runs. TensorFlow
  2.16 cannot run the ``pb`` files of the acoustic 3.0 and geo 4.0 models. Perch v2
  does not run at all (`Perch v2`_).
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

A session refuses a value outside these limits with :exc:`ValueError` when it is
created (:ref:`troubleshooting-session`). The Mac GPU is :bdg-warning:`experimental`
(:doc:`/deployment/mac-gpu`). The geo models are limited by the device alone:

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

.. _support-matrix-custom-limits:

Limits of the custom models
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :columns: version, backend, batch, segment, embeddings, sigmoid, devices

birdnet does not check the outputs of a custom file: Sigmoid in model is what it
assumes. :func:`birdnet.inspect_custom_tflite` reports whether a ``tf`` file exposes
embeddings and fixes its input to 3 s.

.. bn-support-matrix::
   :kind: custom
   :model-type: geo
   :columns: version, backend, devices

A custom geo 3.0 ``pt`` model must return logits: the backend applies the sigmoid. A
custom geo 4.0 ``pt`` model returns scores, as its official file does. For a whole year,
a custom geo 4.0 model gets one row a call on ``tf`` and ``pb``, as the official files
need, and all 48 rows at once on ``onnx`` and ``pt``, so a file for those two needs a
batch dimension that is not fixed.
