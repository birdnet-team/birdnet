Custom classifiers
==================

:func:`birdnet.load_custom` loads a model from your own files: a classifier trained with
BirdNET-Analyzer, a PyTorch or ONNX model, a geo model, or a copy of an official model
file. It downloads nothing and returns the same class as :func:`~birdnet.load`.

.. _custom-classifiers-exports:

Pick the call for your export
-----------------------------

BirdNET-Analyzer trains a classifier on the embeddings of BirdNET 3.0 or BirdNET 2.4
and saves it in up to three formats:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Export
     - Call
   * - TFLite file and its ``_Labels.txt``
     - ``load_custom("acoustic", "auto", "tf", "CustomClassifier.tflite",
       "CustomClassifier_Labels.txt")``
   * - Raven folder, trained on BirdNET 3.0
     - ``load_custom("acoustic", "3.0", "pb", "CustomClassifier",
       "CustomClassifier/labels/label_names.csv", is_raven=True)``
   * - Raven folder, trained on BirdNET 2.4
     - ``load_custom("acoustic", "2.4", "pb", "CustomClassifier",
       "CustomClassifier/labels/label_names.csv")``
   * - Detached classifier
     - none: run it on embeddings (`Run a detached classifier`_)

A TFLite file runs on TensorFlow by default, or on LiteRT with ``library="litert"``
(:ref:`backends-tf`). A Raven folder needs TensorFlow. birdnet reads the base version
from a TFLite file, but not from a Raven folder: BirdNET-Analyzer records it in the
classifier's ``*.birdnet.train-params.csv``.

.. versionchanged:: 1.2.0
   TFLite exports of current BirdNET-Analyzer releases, made with Keras 3 (TensorFlow
   2.16 or newer), load.

A TFLite or Raven export contains the network of the model it was trained on, whose
license :ref:`the models reference <models-licenses>` gives.

.. _custom-classifiers-tflite:

Load a TFLite classifier
------------------------

The example loads a classifier on BirdNET 2.4 for two species,
`CustomClassifier.tflite <https://raw.githubusercontent.com/birdnet-team/birdnet-test-data/0545aad4395b6a4ddff49f7b52cd0e34feb94032/analyze/CustomClassifier.tflite>`_
and
`CustomClassifier_Labels.txt <https://raw.githubusercontent.com/birdnet-team/birdnet-test-data/0545aad4395b6a4ddff49f7b52cd0e34feb94032/analyze/CustomClassifier_Labels.txt>`_.

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_custom(
       "acoustic",
       "auto",
       "tf",
       "CustomClassifier.tflite",
       "CustomClassifier_Labels.txt",
     )
     print(type(model).__name__, model.n_species)
     # The default top_k=5 needs at least five classes.
     result = model.predict("soundscape.wav", top_k=None)
     print(result.to_dataframe()["species_name"].value_counts())

.. code-block:: text

   AcousticModelV2_4 2
   species_name
   Cyanocitta cristata_Blue Jay               34
   Cardinalis cardinalis_Northern Cardinal    25
   Name: count, dtype: int64

* ``"auto"``, for acoustic ``tf`` models only, loads the file on the version it was
  trained on. An explicit version must match the file.
* The first five arguments are positional-only.
* The checks of ``load_custom`` start a process of their own, so call it under the main
  guard (:ref:`processes-main-guard`).
* :func:`birdnet.inspect_custom_tflite` reads the version, the number of classes and
  whether the file can encode without loading it, for example for a GUI.

.. versionadded:: 1.2.0
   ``version="auto"``, :func:`~birdnet.inspect_custom_tflite`, and classifiers trained
   on BirdNET 3.0.

.. _custom-classifiers-raven:

Load a Raven export
-------------------

A Raven export is a SavedModel folder for the ``pb`` backend:

* ``is_raven`` defaults to :bn-const:`birdnet.globals.CUSTOM_PB_IS_RAVEN_DEFAULT | code`
  for version ``"2.4"`` and to
  :bn-const:`birdnet.globals.CUSTOM_PB_IS_RAVEN_DEFAULT_V3_0 | code` for ``"3.0"``, so
  pass ``is_raven=True`` for a Raven export on 3.0.
* Its ``labels/label_names.csv`` works as the labels file (:ref:`species-lists-raven`).
* A Raven export has no embeddings, so it cannot encode.
* An export built from a BirdNET 3.0 model before release 3.0.1 can return NaN scores
  for digital silence.

.. _custom-classifiers-detached:

Run a detached classifier
-------------------------

A detached classifier is the classification head alone, which takes embeddings
instead of audio; :func:`~birdnet.load_custom` refuses it. Load the full export, or run
the head on the embeddings of its base model, here BirdNET 2.4:

.. code-block:: python

   from ai_edge_litert.interpreter import Interpreter

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "2.4", "tf", library="litert")
     result = model.encode("soundscape.wav")
     embeddings = result.embeddings[~result.embeddings_masked[..., 0]]

     head = Interpreter(model_path="detached.tflite")
     input_index = head.get_input_details()[0]["index"]
     head.resize_tensor_input(input_index, embeddings.shape)
     head.allocate_tensors()
     head.set_tensor(input_index, embeddings)
     head.invoke()
     outputs = head.get_tensor(head.get_output_details()[0]["index"])

``outputs`` holds one row per segment, in the order of ``embeddings``
(:ref:`embeddings-matrix`), and one column per class of the head. A head trained on
BirdNET 2.4 outputs logits, one trained on BirdNET 3.0 scores.

.. _custom-classifiers-other-models:

Load PyTorch, ONNX and geo models
---------------------------------

``load_custom`` also takes acoustic 3.0 models on ``pt`` and ``onnx``, and geo models
(:ref:`support-matrix-custom-limits`), with the interface of the official export of the
same combination. An acoustic file takes a batch of float32 audio at 32 kHz and returns
scores, then embeddings, with the sigmoid in its graph (:ref:`scores-per-model`). A
geo 3.0 ``pt`` file returns logits.

.. _custom-classifiers-official-files:

Load a copy of an official model file
-------------------------------------

A model file copied from another machine or downloaded by hand loads with
``load_custom``. Unpack a zip download and pass the file or SavedModel folder inside,
with a labels file from the 2.4 zip's folder ``labels``, from a model cache
(:ref:`cache-layout`) or written from the model's ``species_list``.

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_custom(
       "acoustic", "3.0", "onnx", "model-fp32.onnx", "en_us.txt"
     )
     result = model.predict("soundscape.wav")

.. warning::

   A copy of the official 2.4 SavedModel needs ``is_raven=False``. With the default
   ``True`` it passes the validity check and is run as a Raven export: its results
   hold logits where scores belong, and it cannot encode.

.. _custom-classifiers-labels:

Write the labels file
---------------------

The labels file names the outputs of the model in their order, one label per line
(:ref:`species-lists-files`), and becomes the model's ``species_list``. For an append
classifier, which adds classes to the official ones, the official labels come first.
Keep every line unique: a repeated line counts once, so the labels no longer match the
outputs and ``load_custom`` raises :exc:`ValueError`.

.. _custom-classifiers-validity:

Check a model when it loads
---------------------------

With ``check_validity=True``, the default, :func:`~birdnet.load_custom` opens the model
before it returns and raises :exc:`ValueError` when its version is not the one passed
or its outputs do not match the labels. With ``check_validity=False`` only the labels
file is read, and a faulty model fails when an analysis runs (:ref:`errors-failed-run`).

.. _custom-classifiers-limits:

Know the limits of each export
------------------------------

Each export limits the analysis (:ref:`support-matrix-custom-limits`):

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :columns: version, backend, sigmoid, limits

``top_k`` can be at most the number of classes, so for a classifier with fewer than five
classes pass ``top_k=None`` or a smaller number (:ref:`scores-top-k`).
