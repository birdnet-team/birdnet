Choose a model and backend
==========================

Choose the model before you write an analysis and keep it for the whole project:
scores, thresholds and species lists belong to one model. :func:`birdnet.load` refuses
a combination it does not support before it downloads anything, and
:doc:`/reference/support-matrix` lists them all.

.. _choose-a-model-acoustic:

Choose an acoustic model
------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 18 82

   * - Model
     - Choose it for
   * - BirdNET 3.0
     - New work. Its classes are animal species, among them birds, insects,
       amphibians, mammals, fish and reptiles, plus 16 sounds that are not animals
       (:ref:`models-classes`). It runs on every backend.
   * - BirdNET 2.4
     - Work that started with it: its scores and thresholds do not carry over to
       BirdNET 3.0 (:ref:`scores-transfer`), and a custom classifier trained on it
       runs as a BirdNET 2.4 model (:doc:`/guides/custom-classifiers`).
   * - Perch v2
     - Its species from iNaturalist 2024 and sound events from FSD50K, and its
       embeddings. It needs TensorFlow 2.20 or newer and returns logits by default
       (:doc:`/guides/perch`).

.. bn-model-facts::
   :models: AcousticModelV3_0, AcousticModelV2_4, AcousticModelPerchV2
   :rows: classes, sample-rate, segment, embeddings

The models have different licenses (:ref:`models-licenses`).

.. _choose-a-model-backend:

Choose a backend
----------------

The backend is the format of the model file and the runtime that runs it
(:ref:`backends-overview`):

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 66

   * - Situation
     - Backend
   * - The base install, on the CPU
     - ``onnx`` for BirdNET 3.0, ``tf`` with ``library="litert"`` for BirdNET 2.4
   * - Little memory, such as on a Raspberry Pi
     - ``tf`` with ``library="litert"`` (:doc:`/deployment/edge`)
   * - An NVIDIA GPU, BirdNET 3.0
     - ``onnx`` with ``onnxruntime-gpu``, or ``pt`` with a CUDA build of PyTorch
       (:ref:`gpus-install`)
   * - An NVIDIA GPU, BirdNET 2.4 or Perch v2
     - ``pb`` with ``birdnet[and-cuda]``, on Linux
   * - The GPU of a Mac with Apple silicon
     - ``onnx``, for the official BirdNET 3.0 model in ``fp32``,
       :bdg-warning:`experimental` (:doc:`/deployment/mac-gpu`)

.. versionadded:: 1.7.0
   The GPU of a Mac with Apple silicon.

The backends also differ in the batch sizes and segment lengths an analysis can ask for
(:ref:`support-matrix-official-limits`). Which one runs fastest depends on the machine:
measure it on yours (:doc:`/deployment/benchmarking`).

.. _choose-a-model-precision:

Choose a precision
------------------

``precision`` chooses among the files of one backend: ``"fp32"``, the default, or
``"fp16"`` or ``"int8"`` where the support matrix lists them. Each is a download of its
own:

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

Each file gives scores of its own (:ref:`faq-score-differences`), so choose
thresholds with the precision you run. ``half_precision=True`` chooses no file: it
stores the results as ``float16``.

.. _choose-a-model-language:

Choose a language
-----------------

``lang`` chooses the language of the common names in the labels, ``"en_us"`` by
default. It changes no score, but a species list has to name each class as the labels
of that language do (:ref:`species-lists-languages`). Perch v2 and custom models take
no ``lang``.

.. _choose-a-model-geo:

Choose a geo model
------------------

The geo model predicts the species expected at a location and week. Pair BirdNET 2.4
with the geo 2.4 model and BirdNET 3.0 with the geo 3.0 or 4.0 model, and prefer
``onnx`` for the geo 3.0 and 4.0 models:

* The geo 2.4 model has the labels of BirdNET 2.4, so its species restrict a 2.4
  analysis as they are (:ref:`location-filter-2-4`).
* The geo 4.0 model has the labels of BirdNET 3.0 for the species the two share, and
  its scores follow how often a species is reported;
  :meth:`~birdnet.AcousticModelV3_0.species_list_for` turns its prediction into
  BirdNET 3.0's labels (:ref:`location-filter-4-0`).
* The geo 3.0 model names some classes differently than BirdNET 3.0, so match the
  labels first (:ref:`location-filter-3-0`).
