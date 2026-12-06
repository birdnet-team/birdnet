Perch v2
========

Perch v2 is a bioacoustics model by Google that identifies species and other sounds.
birdnet loads it with :func:`~birdnet.load_perch_v2`, not with :func:`~birdnet.load`,
and its ``predict`` methods return logits by default, not scores between 0 and 1.

.. _perch-requirements:

Check the requirements
----------------------

Perch v2 runs on TensorFlow: install the ``birdnet[tf]`` extra, which adds it where
TensorFlow has wheels (:ref:`installation-runtimes`). The model has one backend and one
precision:

.. bn-support-matrix::
   :kind: perch
   :columns: backend, precisions, runtime, devices

Before it downloads anything, :func:`~birdnet.load_perch_v2` checks the machine and
TensorFlow, which it imports into your process to read its version
(:ref:`processes-your-process`). It raises at the first check that fails
(:ref:`loading-check-order`):

* on an Intel Mac, :exc:`OSError` with
  :errmsg:`The Perch v2 model is not supported on Intel macOS systems`;
* without TensorFlow, :exc:`ValueError` with
  :errmsg:`… requires TensorFlow, which is not installed`;
* with a TensorFlow older than 2.20, :exc:`RuntimeError` with
  :errmsg:`The Perch v2 model requires TensorFlow >= 2.20, but … is installed`.

The geo model, which predicts the species expected at a location and week, needs
TensorFlow 2.18 or 2.19 in version 3.0 on the ``tf`` backend. In an environment with
Perch v2, run the geo 3.0 model on another backend (:ref:`installation-tensorflow`).

.. _perch-load:

Load and run the model
----------------------

Load the model with ``load_perch_v2`` and pass the same ``device`` to the analysis.
Create a folder ``results`` before you run the script:

.. code-block:: python

   import birdnet

   DEVICE = "CPU"  # or "GPU", for the build and the analysis alike

   if __name__ == "__main__":
     model = birdnet.load_perch_v2(DEVICE)
     result = model.predict("soundscape.wav", device=DEVICE, apply_sigmoid=True)
     result.to_csv("results/perch.csv")

* **Two builds.** The ``device`` of ``load_perch_v2``, ``"CPU"`` (the default) or
  ``"GPU"``, chooses one of two builds of the model, and the first call for a build
  downloads it into the model cache (:ref:`sizes <cache-inventory-perch-v2>`,
  :ref:`downloading ahead of time <model-cache-fill>`).
  :attr:`~birdnet.AcousticModelPerchV2.model_path` names the build that was loaded: a
  folder ``perch-v2-cpu`` or ``perch-v2-gpu``.
* **A device per analysis.** The model does not keep the choice: an analysis runs on
  the ``device`` of its own call, ``"CPU"`` by default. Nothing compares the two, and
  birdnet's tests pair each build with its own device only.
* **Accepted values.** ``load_perch_v2`` takes ``"CPU"`` or ``"GPU"`` exactly. Anything
  else, ``"GPU:0"`` and ``"cpu"`` included, raises :exc:`ValueError` with
  :errmsg:`Unknown device: …. Supported devices are: CPU, GPU.` The analysis methods
  take the devices of the ``pb`` backend: ``"CPU"``, ``"GPU"``, ``"GPU:N"`` or a list
  of them (:ref:`backends-device`).
* **GPUs.** The GPU guide shows a run on a GPU (:ref:`gpus-geo-perch`) and the
  TensorFlow build it needs (:ref:`gpus-install-pb`).

.. versionchanged:: 1.1.0
   ``device`` of ``load_perch_v2`` defaults to ``"CPU"``.

The model analyzes segments of 5 s: its methods take no ``segment_size_s``, and
``overlap_duration_s`` must be below 5 s (:ref:`segments-overlap`). The class states
its facts without a download:

.. bn-model-facts::
   :models: AcousticModelPerchV2
   :rows: version, classes, sample-rate, segment, embeddings

:ref:`The API reference <acoustic-model-perch-v2-differences>` lists how its methods
differ from those of the BirdNET models, and
:ref:`the models reference <models-perch-v2>` gives its paper, its sources and where
its license is stated (:ref:`models-licenses`).

.. _perch-scores:

Choose logits, scores or softmax values
---------------------------------------

Perch v2 outputs logits, values of either sign before a sigmoid, and the ``predict``
methods pass them on unchanged by default:

.. bn-parameter-defaults::
   :methods: predict
   :classes: AcousticModelPerchV2
   :parameters: apply_sigmoid, sigmoid_sensitivity, apply_softmax,
      default_confidence_threshold

With these defaults, :attr:`~birdnet.AcousticPredictionResultBase.species_probs` and
the ``confidence`` column of every export hold logits, and the default threshold of 0.1
is a logit too: a sigmoid turns it into a score of about 0.525.

The example analyzes the recording three ways and prints the segment from 60 to 65 s:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_perch_v2()
     options = {
       "logits": {},
       "sigmoid": {"apply_sigmoid": True},
       "softmax": {"apply_softmax": True},
     }
     for name, kwargs in options.items():
       result = model.predict("soundscape.wav", top_k=3, **kwargs)
       rows = result.to_structured_array()
       print(name, len(rows))
       for row in rows[rows["start_time"] == 60]:
         print(" ", row["species_name"], round(float(row["confidence"]), 6))

.. code-block:: text

   logits 72
     Cyanocitta cristata 12.344622
     Junco hyemalis 12.204552
     Haemorhous mexicanus 9.263124
   sigmoid 72
     Cyanocitta cristata 0.999996
     Junco hyemalis 0.999995
     Haemorhous mexicanus 0.999905
   softmax 34
     Cyanocitta cristata 0.445763
     Junco hyemalis 0.387501

* **Logits**, the default. The threshold 0.1 kept all 72 slots in this run, three in
  each of the 24 segments. To keep logits but think in scores, give the threshold for a
  score ``p`` as the logit ``log(p / (1 - p))``: 0 for 0.5, about 2.2 for 0.9.
* **Scores**, with ``apply_sigmoid=True``. Strong logits give scores close to 1: in
  this run all three classes of the segment score above 0.9999.
  ``sigmoid_sensitivity`` shifts the logits before this sigmoid and has no effect
  without it.
* **Softmax values**, with ``apply_softmax=True``. The values of each segment sum to 1
  over all classes of the model, and the threshold 0.1 kept 34 slots in this run.
  Together with ``apply_sigmoid=True`` it raises :exc:`ValueError` with
  :errmsg:`apply_sigmoid and apply_softmax cannot both be True`.

The scores guide compares these options across the models (:ref:`scores-per-model`)
and explains how the thresholds apply (:ref:`scores-thresholds`).

.. versionchanged:: 1.4.0
   ``apply_sigmoid=True`` needs no ``sigmoid_sensitivity``: its default ``None`` means
   1.0.

.. _perch-labels:

Read the labels
---------------

Perch v2 has one set of labels and no ``lang``. A species is named by its scientific
name alone, such as ``Cyanocitta cristata``. A sound class from FSD50K is named by its
FSD50K name, with ``_`` between the words, such as ``Acoustic_guitar``:

.. code-block:: python

   import birdnet

   model = birdnet.load_perch_v2()
   labels = model.species_list
   print(model.n_species, labels[0], labels.index("Cyanocitta cristata"))

   sounds = [label for label in labels if " " not in label]
   print(len(sounds), sounds[:3])

   birdnet_24 = ["Cyanocitta cristata_Blue Jay", "Accipiter cooperii_Cooper's Hawk"]
   names = [label.split("_", 1)[0] for label in birdnet_24]
   print([name for name in names if name not in labels])

.. code-block:: text

   14795 Abavorana luctuosa 3799
   198 ['Accelerating_and_revving_and_vroom', 'Accordion', 'Acoustic_guitar']
   ['Accipiter cooperii']

* **Two kinds.** In the label file of the CPU build, every species label is two words
  and no sound class label contains a space, so ``" " in label`` tells the two kinds
  apart. Splitting a label at ``_``, as for a BirdNET label, breaks a sound class name
  apart. Some sound classes name animals, such as ``Dog``, ``Crow`` and ``Frog``.
* **Lists and thresholds.** A species list or a per-class threshold names these labels
  exactly: a BirdNET label such as ``Cyanocitta cristata_Blue Jay`` raises
  :exc:`ValueError` with :errmsg:`species '…' is not available in the model`. The part
  of a BirdNET label before its first ``_`` is its scientific name, which Perch v2 may
  spell differently: it has ``Astur cooperii`` where BirdNET 2.4 has
  ``Accipiter cooperii``. The species lists guide matches a list by name
  (:ref:`species-lists-match`).
* **The file.** The labels come from ``assets/labels.csv`` in the folder of the build.
  Its first line, ``inat2024_fsd50k``, is a header, not a label, and every load checks
  it and the number of labels (:ref:`cache-label-check`).

.. _perch-embeddings:

Compute embeddings
------------------

``encode``, ``encode_arrays`` and ``encode_session`` work as for the BirdNET models,
with one embedding per 5 s segment:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load_perch_v2()
     result = model.encode("soundscape.wav")
     print(result.embeddings.shape, result.embeddings.dtype)

.. code-block:: text

   (1, 24, 1536) float32

The array holds one embedding per input and segment: here one input and 24 segments of
5 s for the 120 s recording. The embeddings guide shows how to
:ref:`drop padded segments <embeddings-matrix>` and
:ref:`store large runs <embeddings-store>`.
