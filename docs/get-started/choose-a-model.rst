Choose a model and backend
==========================

Decide which model, backend, precision and language an analysis uses before you write
it, and keep the choice for the whole project: scores, thresholds and species lists
belong to one model. The backend decides what you install and which devices, segment
lengths and batch sizes an analysis can use. This page helps you choose;
:doc:`/reference/support-matrix` lists every combination, and :func:`birdnet.load`
checks yours before it downloads anything.

.. _choose-a-model-acoustic:

Choose an acoustic model
------------------------

birdnet runs three acoustic models:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 18 82

   * - Model
     - Choose it for
   * - BirdNET 3.0
     - New work. Its classes are animal species, among them birds, insects,
       amphibians, mammals, fish and reptiles, plus 16 sounds that are not animals
       (:ref:`models-classes`). It runs on every backend, among them ``onnx``, whose
       runtime comes with the base install, and it is the only model whose segment
       length an analysis can change, on some backends.
   * - BirdNET 2.4
     - Work that started with it: its scores and thresholds do not carry over to
       BirdNET 3.0 (:ref:`scores-transfer`), and a custom classifier trained on it
       runs as a BirdNET 2.4 model (:doc:`/guides/custom-classifiers`). Its files are
       the smallest: the ``fp32`` TFLite file is
       :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].file_size | MB`,
       that of BirdNET 3.0
       :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp32"].file_size | MB`.
   * - Perch v2
     - Its species from iNaturalist 2024 and sound events from FSD50K, and its
       embeddings. It needs TensorFlow 2.20 or newer, does not run on an Intel Mac,
       returns logits by default and has no ``lang`` (:ref:`models-perch-v2`).

Their classes and input:

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: classes, sample-rate, segment, embeddings

Check the license before you choose: the models have different licenses
(:ref:`models-licenses`).

.. _choose-a-model-backend:

Choose a backend
----------------

The backend is the format of the model file and the runtime that runs it
(:ref:`backends-overview`). Pick it for an acoustic model by where the analysis runs:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 66

   * - Situation
     - Backend
   * - The base install, on the CPU
     - ``onnx`` for BirdNET 3.0; for BirdNET 2.4, ``tf`` with ``library="litert"``
       where the base install brings LiteRT (:ref:`installation-runtimes`)
   * - No TensorFlow and little memory, such as on a Raspberry Pi
     - ``tf`` with ``library="litert"``, which gave the smallest workers measured
       (:ref:`performance-backends`, :ref:`edge-install`)
   * - An NVIDIA GPU, BirdNET 3.0
     - ``onnx`` with ``onnxruntime-gpu``, or ``pt`` with a CUDA build of PyTorch, on
       Linux and Windows (:ref:`gpus-install`)
   * - An NVIDIA GPU, BirdNET 2.4 or Perch v2
     - ``pb`` with ``birdnet[and-cuda]``, on Linux: the only GPU backend of these
       models
   * - A GPU on Windows through DirectML
     - ``onnx`` with ``onnxruntime-directml``, for BirdNET 3.0; birdnet's tests do not
       run this path on a GPU
   * - The GPU of a Mac with Apple silicon
     - ``onnx``, for the official BirdNET 3.0 model in ``fp32`` only,
       :bdg-warning:`experimental` (:ref:`support-matrix-devices`,
       :ref:`mac-gpu-requirements`)
   * - Python 3.15
     - ``pt``, for BirdNET 3.0: no other runtime installs there
       (:ref:`installation-runtimes`)
   * - Perch v2
     - ``pb``, the only backend of :func:`~birdnet.load_perch_v2`

.. versionadded:: next
   The GPU of a Mac with Apple silicon.

The backends of one model also differ in their precisions and runtimes, and in the
batch sizes and segment lengths an analysis can ask for:

.. bn-support-matrix::
   :model-type: acoustic
   :columns: version, backend, precisions, runtime, batch, segment

A batch size of ``1`` still runs the workers in parallel, and "any (default 3 s)" means
that ``segment_size_s`` takes other lengths (:ref:`support-matrix-official-limits`).

For BirdNET 3.0 in ``fp32``, ``pb`` and ``pt`` barely change the scores: birdnet's tests
require their scores to stay within 0.0001 of those on ``onnx``, on the CPU. Which
backend runs fastest depends on the machine (:ref:`performance-backends`): measure it
on yours (:doc:`/deployment/benchmarking`).

.. _choose-a-model-precision:

Choose a precision
------------------

``precision`` chooses among the files of one backend: ``"fp32"``, the default, which
every combination has, or ``"fp16"`` or ``"int8"`` where the support matrix lists them
(for the acoustic models, the Precision column above). Each precision is a file and a
download of its own, with its own size on disk:

.. list-table::
   :header-rows: 1

   * - File
     - ``fp32``
     - ``fp16``
     - ``int8``
   * - BirdNET 3.0, ``onnx``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].file_size | MB`
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].file_size | MB`
     - –
   * - BirdNET 2.4, ``tf``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].file_size | MB`
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp16"].file_size | MB`
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].file_size | MB`

The precision also changes:

* **Memory.** The default worker count plans each worker with the size of its model on
  disk (:ref:`performance-default-workers`).
* **Scores.** Each file gives scores of its own: in one run on the example recording
  on an Apple M1, the ``int8`` file of BirdNET 2.4 on LiteRT differed from its ``fp32``
  file by up to 0.24. :ref:`Known limitations <known-limitations-numeric>` gives the
  conditions and more pairs. Choose thresholds with the precision you run.
* **Speed.** On ``tf``, the BirdNET 3.0 ``fp16`` and BirdNET 2.4 ``int8`` files run on
  the interpreter's builtin kernels, not on the XNNPACK delegate that runs the acoustic
  ``fp32`` files (:ref:`backends-tf`). Measure before you choose a precision for speed.

``half_precision=True``, an argument of the analysis methods, chooses no file: it casts
the scores or embeddings to ``float16`` after inference
(:ref:`Support matrix <support-matrix-precisions>`).

.. _choose-a-model-language:

Choose a language
-----------------

``lang``, a keyword argument of :func:`~birdnet.load`, chooses the language of the
common names in the labels, ``"en_us"`` by default. It changes no score and no class
position, but a species list or a per-species threshold must name each class as the
labels of that language do (:doc:`/guides/species-lists`).

The 3.0 models have 29 languages and the 2.4 models 27; some exist in one version only,
such as ``it`` (Italian) in 2.4 and ``pt_pt`` in 3.0
(:ref:`the list of codes <species-lists-languages>`). Where a language has no name for a
class, the label carries another, in several languages of the 2.4 models the English
one for most classes (:ref:`species-lists-fallbacks`). Perch v2 and custom models take
no ``lang``.

.. _choose-a-model-geo:

Choose a geo model
------------------

The geo model, which predicts the species expected at a location and week, has two
versions:

.. bn-model-facts::
   :models: GeoModelV3_0, GeoModelV2_4
   :rows: classes

Its main use is to restrict an acoustic analysis to the species of a place, so pair it
with the acoustic model of the same version:

* The geo 2.4 model has exactly the labels of BirdNET 2.4, in the same order. The
  species it keeps restrict a 2.4 analysis as they are, when both models use the same
  ``lang`` (:ref:`location-filter-2-4`).
* The geo 3.0 model has 10,750 of the 11,725 labels of BirdNET 3.0 in ``en_us``; the
  other classes are named differently or missing, so match the labels first
  (:ref:`location-filter-3-0`).

For the geo 3.0 model, prefer ``onnx``, which the base install runs; ``pb`` and ``pt``
run it as well. Its ``tf`` backend needs one of two TensorFlow releases, which
``birdnet[tf]`` does not install, and does not run on LiteRT
(:ref:`support-matrix-geo-3-0-tf`). :doc:`/guides/geo` explains the model.

.. _choose-a-model-check:

Check a choice in code
----------------------

The ``VALID_`` lists that fill the menus of an application (:ref:`typing-menus`) hold
the values of each argument, not the combinations (:ref:`constants-combinations`).
Leave the combination to :func:`~birdnet.load`:

.. code-block:: python

   import birdnet

   # Each value is valid on its own, but BirdNET 3.0 has no int8 file.
   try:
     birdnet.load("acoustic", "3.0", "onnx", precision="int8")
   except ValueError as error:
     print(error)

.. code-block:: text

   Unsupported model precision for acoustic onnx model: int8. Currently supported precisions are: fp32, fp16.

``load`` raises at the first check that fails, before it reads the network or the model
cache (:ref:`loading-check-order`). Every check raises :exc:`ValueError` but one: the
geo 3.0 model on ``tf`` raises :exc:`RuntimeError` for LiteRT or a TensorFlow release it
does not take (:ref:`support-matrix-geo-3-0-tf`). A runtime that is not installed is
one of the checks, and its message names what runs instead where it can: ``pb`` without
TensorFlow raises a message that contains :errmsg:`requires TensorFlow, which is not
installed.` :func:`~birdnet.load_perch_v2` has checks of its own.

A choice that passes every check downloads the missing files in the same call, and a
failed download can raise a subclass of :exc:`ValueError` too
(:ref:`loading-download-errors`).
