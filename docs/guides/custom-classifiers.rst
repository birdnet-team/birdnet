Custom classifiers
==================

:func:`birdnet.load_custom` loads a model from your own files: a classifier trained with
BirdNET-Analyzer, a PyTorch or ONNX model, a geo model, or a copy of an official model
file. It takes the model and a labels file, downloads nothing, and returns the same
class as :func:`~birdnet.load` for that model type and version, so you analyze with it
as with an official model. This page shows which files to pass and what each kind of
export can do.

.. _custom-classifiers-exports:

Pick the call for your export
-----------------------------

BirdNET-Analyzer trains a classifier on the embeddings of BirdNET 3.0 or BirdNET 2.4
and saves it in up to three formats, each loaded differently:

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

A TFLite file runs on TensorFlow (``birdnet[tf]``) by default, or with
``library="litert"`` on LiteRT, which needs no TensorFlow. A Raven folder needs
TensorFlow (:ref:`installation-extras`). birdnet reads the base version from a TFLite
file, but not from a Raven folder: BirdNET-Analyzer records it in the classifier's
``*.birdnet.train-params.csv``.

TFLite exports of current and earlier BirdNET-Analyzer releases load: birdnet finds the
prediction output by the file's ``serving_default`` signature, and in older 2.4
exports by its tensor index.

.. versionchanged:: 1.2.0
   TFLite exports of current BirdNET-Analyzer releases, made with Keras 3 (TensorFlow
   2.16 or newer), load.

A TFLite or Raven export contains the network of the model it was trained on, whose
license :ref:`the models reference <models-licenses>` gives.

.. _custom-classifiers-tflite:

Load a TFLite classifier
------------------------

Pass the model type, the version, the backend, the model file and the labels file, in
this order. The example loads a classifier that BirdNET-Analyzer's tests use, built on
BirdNET 2.4 for two species. Download
`CustomClassifier.tflite <https://raw.githubusercontent.com/birdnet-team/birdnet-test-data/0545aad4395b6a4ddff49f7b52cd0e34feb94032/analyze/CustomClassifier.tflite>`_
and
`CustomClassifier_Labels.txt <https://raw.githubusercontent.com/birdnet-team/birdnet-test-data/0545aad4395b6a4ddff49f7b52cd0e34feb94032/analyze/CustomClassifier_Labels.txt>`_
into the folder you run it from. It needs TensorFlow; with ``library="litert"`` it runs
on LiteRT instead (:ref:`backends-tf`).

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

In this run it printed:

.. code-block:: text

   AcousticModelV2_4 2
   species_name
   Cyanocitta cristata_Blue Jay               34
   Cardinalis cardinalis_Northern Cardinal    25
   Name: count, dtype: int64

* ``"auto"`` inspects the file and loads it on the version it was trained on, here
  :class:`~birdnet.AcousticModelV2_4`. It works for acoustic ``tf`` models only; with
  another backend :func:`~birdnet.load_custom` raises :exc:`ValueError`
  (:errmsg:`version='…' is only supported for custom acoustic '…' (TFLite) models`).
* With the validity check, an explicit version must match the file, or the call raises
  :exc:`ValueError` (:errmsg:`Model '…' is a BirdNET … classifier, but version '…' was
  requested.`). Without it, the mismatch fails the analysis
  (`Check a model when it loads`_).
* The first five arguments are positional-only. Passing ``model`` and
  ``species_list`` by keyword raises Python's :exc:`TypeError`,
  :extmsg:`load_custom() missing 2 required positional arguments: 'model' and
  'species_list'` (:issue:`20`).
* The checks of ``load_custom`` start a process of their own, so the script calls it
  under the main guard (:ref:`processes-main-guard`).

.. versionadded:: 1.2.0
   ``version="auto"``, and classifiers trained on BirdNET 3.0.

.. _custom-classifiers-inspect:

Inspect a file before you load it
---------------------------------

:func:`birdnet.inspect_custom_tflite` describes a TFLite classifier without loading it,
for example to fill the settings of a GUI before the user commits to a file:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     info = birdnet.inspect_custom_tflite("CustomClassifier.tflite")
     print(info.version, info.mode, info.n_species, info.supports_encoding)
     print(info.applies_sigmoid, info.input_samples)

.. code-block:: text

   2.4 replace 2 True
   False 144000

The fields of :class:`~birdnet.CustomTFLiteInfo` answer what loading needs: the version
to pass, the number of lines the labels file must have, whether the model can encode,
and the input length the file fixes, which on BirdNET 3.0 allows 3 s segments only.
birdnet reads the version from the input length and the embeddings width, not from the
file name.

The file is opened in a process of its own, with ``library`` choosing the interpreter
as for ``load_custom``, so your process imports neither TensorFlow nor LiteRT. A file
that is not a classifier, or that the interpreter cannot open, raises
:exc:`ValueError`.

.. versionadded:: 1.2.0

.. versionchanged:: 1.4.0
   :attr:`~birdnet.CustomTFLiteInfo.input_samples`.

.. _custom-classifiers-raven:

Load a Raven export
-------------------

The ``pb`` backend takes a SavedModel folder. ``is_raven=True`` reads it as a Raven
export: a SavedModel with BirdNET-Analyzer's ``basic`` signature, which outputs scores
and no embeddings. ``is_raven=False`` reads the layout of the official SavedModel.

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_custom(
       "acoustic",
       "3.0",
       "pb",
       "CustomClassifier",
       "CustomClassifier/labels/label_names.csv",
       is_raven=True,
     )
     result = model.predict("soundscape.wav", top_k=None)

* ``is_raven`` defaults to :bn-const:`birdnet.globals.CUSTOM_PB_IS_RAVEN_DEFAULT | code`
  for version ``"2.4"`` and to
  :bn-const:`birdnet.globals.CUSTOM_PB_IS_RAVEN_DEFAULT_V3_0 | code` for ``"3.0"``, so
  pass ``is_raven=True`` for a Raven export on 3.0. Loaded with ``is_raven=False``, a
  Raven export fails the validity check with a :exc:`ValueError` that ends
  :errmsg:`A Raven export from BirdNET-Analyzer carries the 'basic' signature and needs
  is_raven=True; the official SavedModel layout needs is_raven=False.`
* The export's own ``labels/label_names.csv`` works as the labels file: birdnet reads
  it as rows of an id and a label (:ref:`species-lists-raven`).
* A Raven export cannot encode: ``encode``, ``encode_arrays`` and ``encode_session``
  raise :exc:`ValueError` (:errmsg:`loaded backend does not support embeddings`).

.. _custom-classifiers-detached:

Run a detached classifier
-------------------------

A detached classifier is the classification head alone: it takes embeddings instead of
audio, and birdnet does not run it. For its TFLite file,
:func:`~birdnet.inspect_custom_tflite` and the checks of :func:`~birdnet.load_custom`
raise :exc:`ValueError` with
:errmsg:`This looks like a detached classifier head, which takes embeddings instead of
audio; birdnet needs the full classifier export.` With ``check_validity=False`` and an
explicit version, ``load_custom`` returns a model whose analyses fail.

Load the full export instead, or compute the embeddings with the model the head was
trained on and run the head yourself. This script runs a head trained on BirdNET 2.4,
saved as ``detached.tflite``, on LiteRT (:ref:`backends-tf`):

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

``outputs`` holds one row per segment and one column per class of the head, in the
order of ``embeddings``: by input, then by segment (:ref:`embeddings-matrix`).
BirdNET-Analyzer documents that a head trained on BirdNET 2.4 outputs logits and one
trained on BirdNET 3.0 scores.

.. _custom-classifiers-other-models:

Load PyTorch, ONNX and geo models
---------------------------------

``load_custom`` also takes acoustic 3.0 models on the ``pt`` and ``onnx`` backends,
and geo models on the backends their version offers;
:ref:`the support matrix <support-matrix-custom-limits>` lists them. birdnet runs such a
file as it runs the official export of the same combination, so the file must have the
same interface:

* An acoustic ``pt`` or ``onnx`` file takes a batch of float32 audio at 32 kHz and
  returns the scores first and the embeddings second. birdnet assumes the sigmoid is in
  the graph of every 3.0 model, so a file that returns logits gives logits by default
  (:ref:`scores-per-model`).
* A custom geo 3.0 ``pt`` model must return logits: birdnet applies the sigmoid, as it
  does for the official TorchScript export, which ends without one.

.. _custom-classifiers-official-files:

Load a copy of an official model file
-------------------------------------

A model file without a model cache around it, such as one downloaded by hand or copied
from another machine, loads with ``load_custom`` and the labels of that model. The
download of a 2.4 model, and of a 3.0 model on ``pb``, is a zip: unpack it and pass the
model file or SavedModel folder inside.

A 2.4 zip also holds the labels files, one ``<lang>.txt`` per language in its folder
``labels``. Otherwise take the labels file from a model cache where birdnet has loaded
that model: it is ``labels/<lang>.txt`` beside the model file
(:ref:`cache layout <cache-layout>`). Or write it from the ``species_list`` of the
model that :func:`~birdnet.load` returns, one label per line. The file sets the
language of the labels, since ``load_custom`` takes no ``lang``. The 2.4 file
``pl.txt`` :ref:`repeats a line <species-lists-fallbacks>` and fails the validity
check: write the Polish labels from ``species_list``.

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_custom(
       "acoustic", "3.0", "onnx", "model-fp32.onnx", "en_us.txt"
     )
     result = model.predict("soundscape.wav")

In this run, a copy of the cache's ``fp32`` file ``model-fp32-<tag>.onnx``, saved as
``model-fp32.onnx``, gave the same detections and scores as :func:`~birdnet.load`.
Perch v2 cannot be loaded this way: its SavedModel fails the validity check.

.. warning::

   A copy of the official 2.4 SavedModel needs ``is_raven=False``. With the default
   ``True`` it passes the validity check and is run as a Raven export: its results
   hold logits where scores belong, and it cannot encode.

.. _custom-classifiers-labels:

Write the labels file
---------------------

The labels file names the outputs of the model in their order, one label per line, and
becomes the model's ``species_list``. For an append classifier, which adds classes to
the official ones, the official labels come first. birdnet reads the file as a
:ref:`species list file <species-lists-files>`, and a ``label_names.csv`` as a
:ref:`Raven label file <species-lists-raven>`. A file that is missing, cannot be read or
holds no label raises :exc:`ValueError`, also with ``check_validity=False``.

The validity check counts the labels against the model's outputs and raises
:exc:`ValueError` when they differ: :errmsg:`Model '…' has … outputs, but species list
'…' has … species!`

**Keep every line unique.** A line that repeats an earlier one counts once, so the
model has more outputs than labels, and the validity check raises the error above.
With ``check_validity=False`` the model loads, and the mismatch fails a later analysis
or export (:ref:`known limitation <known-limitations-repeated-label>`).

Species lists and per-class thresholds of an analysis match these labels exactly
(:ref:`species-lists-filter`).

.. _custom-classifiers-validity:

Check a model when it loads
---------------------------

With ``check_validity=True``, the default, :func:`~birdnet.load_custom` opens the model
before it returns:

* An acoustic TFLite file is inspected as by :func:`~birdnet.inspect_custom_tflite`.
  Its version must be the one passed, and what it holds decides how birdnet runs it:
  with or without embeddings, and on BirdNET 3.0 with a free or a fixed input length.
  A 2.4 file in ``"fp16"`` or ``"int8"`` is the exception: it is read in the layout of
  the official 2.4 files and checked as the next item says.
* Any other model is opened by its runtime on the CPU.

Then the outputs are counted against the labels. Each check runs in a process of its
own and waits at most :bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s;
past that, it raises :exc:`ValueError` (:errmsg:`Failed to load model due to
timeout.`, or :errmsg:`Failed to inspect model due to timeout.` for an inspection). An
error inside the check arrives as the cause of the :exc:`ValueError`
(:ref:`loading-check-order`).

With ``check_validity=False`` only the labels file is read: the model is not opened, and
a faulty model fails when an analysis runs, with the :exc:`RuntimeError` of a failed
run (:ref:`errors-failed-run`). The one exception is ``version="auto"``, which still
inspects the TFLite file but does not count its outputs. A TFLite file loaded with an
explicit version is taken to have embeddings and a free input length.

.. _custom-classifiers-limits:

Know the limits of each export
------------------------------

A 2.4 TFLite classifier outputs logits, which birdnet turns into scores; a 3.0 TFLite
classifier and every Raven export, on either base, apply the sigmoid in their graph
(:ref:`scores-per-model`). The exports also limit the analysis, and
:ref:`the support matrix <support-matrix-custom-limits>` adds their devices:

.. bn-support-matrix::
   :kind: custom
   :model-type: acoustic
   :columns: version, backend, sigmoid, limits

When a session is created, it refuses a ``batch_size`` above 1 or a ``segment_size_s``
other than 3 s where the Limits column rules them out, with a :exc:`ValueError`;
:ref:`the support matrix <support-matrix-checks>` quotes both messages.

``top_k`` can be at most the number of classes, so its default of 5 fails for a
classifier with fewer classes (:errmsg:`top k must be in the range [1, …]`): pass
``top_k=None`` or a smaller number (:ref:`scores-top-k`,
:ref:`known limitation <known-limitations-small-top-k>`).

For an acoustic model on the ``tf`` backend, ``classifier_type`` is accepted and checked
against :data:`~birdnet.VALID_CUSTOM_CLASSIFIER_TYPES`, but has no effect: birdnet reads
the layout from the file (`Pick the call for your export`_).

.. versionchanged:: 1.2.0
   ``classifier_type`` has no effect.
