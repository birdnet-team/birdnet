.. _upgrading-find:

Upgrading
=========

The changes that can break code written for an earlier release, or change its results,
newest first. Every other change is in the :doc:`changelog </reference/changelog>`.

.. _upgrading-1-8-0:

birdnet 1.8.0
-------------

* **A large batch starts one** ``onnx`` **worker on a CPU.** With ``n_workers=None``
  and a ``batch_size`` of eight segments per physical core or more, a session on up to
  12 cores starts one worker that runs a segment on each core, where it started the
  count that the memory held, up to one per core. It holds one copy of the model and
  ran from 3 % slower (4 cores) to 6 % faster (12 cores) than a worker per core.
  Pass ``n_workers`` to choose the count yourself
  (:ref:`performance-default-workers`).
* **The default worker count of** ``onnx`` **on a CPU can be lower.** Where the memory
  holds more workers than half the number of cores but fewer than four fifths of it,
  a session with ``n_workers=None`` starts half the number of cores, with two threads
  per worker: on 12 cores 6 workers where 7, 8 or 9 fit. Pass ``n_workers`` to choose
  the count yourself (:ref:`performance-default-workers`).
* **The** ``repro`` **extra is removed.** ``pip install "birdnet[repro]"`` prints a
  warning and installs birdnet without pinned dependencies. To install the same
  versions again later, record them yourself, for example with ``pip freeze``;
  birdnet 1.7.0 and older keep the extra (:ref:`installation-extras`).
* ``birdnet[pt]`` **installs PyTorch older than 2.16**: PyTorch 2.16 has no
  ``torch.jit.load``, which the ``pt`` backend loads its models with. pip replaces a
  newer PyTorch with a build from PyPI, which has no CUDA support on Windows; to
  keep a GPU build, install ``"torch<2.16"`` from PyTorch's index first
  (:ref:`gpus-install-pt`).
* **An MP3 with less audio than its length says** is analyzed up to where its audio
  ends. Runs that stopped with an error finish; the segments across the end of such
  a file get other scores than in 1.7.0, and their end time and
  ``input_durations`` give the length that was decoded
  (:ref:`analyze-recordings-unreadable`).
* **MP3 recordings with a low bitrate**, such as 32 kbit/s at 44.1 kHz or
  16 kbit/s at 16 kHz, score differently than with 1.7.0: the audio after the
  start of every segment was decoded wrong, and no longer is
  (:ref:`analyze-recordings-long`).

.. _upgrading-1-7-0:
.. _upgrading-1-7-0-speed:

birdnet 1.7.0
-------------

* **The 3.0 methods default to** ``batch_size=None``, which means 1, or 8 on a Mac's
  GPU. Code that reads the default from the signature gets ``None``.
* :bdg-warning:`experimental` ``device="GPU"`` **on a Mac with Apple silicon** runs the
  official acoustic 3.0 ``onnx`` model through CoreML, where it raised before
  (:doc:`/deployment/mac-gpu`).
* ``top_k=None`` **returns arrays as wide as the segment with the most detections
  needs**, where they were as wide as the class list. Read their width from
  :attr:`~birdnet.AcousticPredictionResultBase.top_k`; it differs from run to run
  (:ref:`scores-top-k`).
* **Folders include** ``.aif`` **files**, so a folder can give more inputs. Match
  results to recordings by path, not by position.
* **TensorFlow installs on Python 3.14** with ``birdnet[tf]``
  (:ref:`installation-runtimes`).
* **Three mistakes no longer raise a bare** :exc:`AssertionError`. A session used
  outside its ``with`` block raises :exc:`RuntimeError`; a geo ``tf`` model with a
  device other than ``"CPU"``, and a ``segment_size_s`` of 0 or less, raise
  :exc:`ValueError`.
* **Geo CSV exports quote a label that contains a comma.** Read the file with a CSV
  parser (:ref:`result-formats-geo`).
* ``birdnet-benchmark --show-stats`` **takes** ``progress`` **or** ``benchmark`` only,
  and its statistics files hold the highest memory sample of the run
  (:ref:`cli-benchmark-stats-json`).
* **File lengths are stored as float32**, so the last segment of an input ends at the
  length of the recording. A result saved by 1.6.0 or older keeps its rounded lengths.
* **A** ``speed`` **other than 1** cuts each segment at its own start time. Runs that
  stopped with an error finish, and values such as ``1/7`` give other scores than
  1.6.0 (:ref:`segments-speed`).
* **An overlap that is no whole number of samples of a file**, such as 1.5 s at
  11,025 Hz, cuts each segment at its time in the result. Late segments of a long file
  hold other audio than in 1.6.0, and the file can have a segment more or fewer
  (:ref:`segments-overlap`).
* **The** ``pt`` **backend freezes acoustic 3.0 models on the CPU**, custom ones too.
  Scores and embeddings move by float noise (:ref:`backends-pt`).

.. _upgrading-1-6-0:

birdnet 1.6.0
-------------

* **ONNX Runtime 1.18 or newer is required.** Lift an older pin.
* ``device`` **is checked when the session is created.** A name without ``CPU`` or
  ``GPU`` in capitals, a device list of another length than ``n_workers``, and a GPU
  for the ``tf`` backend raise :exc:`ValueError` (:ref:`backends-device`).
* **A GPU that cannot be used raises**, where the ``onnx`` backend ran on the CPU
  without an error (:ref:`gpus-errors`).
* **The** ``tf`` **backend runs on XNNPACK.** Scores move by float noise, and each
  worker holds about 60 MiB more for 2.4 and 300 MiB more for 3.0
  (:ref:`performance-n-workers`).

.. _upgrading-1-5-1:

birdnet 1.5.1
-------------

* **The acoustic 3.0 files are those of release 3.0.1.** The first load downloads them
  again, and scores shift by about 0.0001 at most, up to 0.02 for the ``fp16`` ``onnx``
  file. Fill the cache again on machines without internet access
  (:ref:`model-cache-fill`).
* **The regional 3.0 labels** (``pt_pt``, ``es_ec``, ``es_es``, ``es_mx``, ``zh``) name
  more species in their language. Build species lists in these languages again from
  :attr:`~birdnet.AcousticModelV3_0.species_list`.

.. _upgrading-1-5-0:

birdnet 1.5.0
-------------

* **Acoustic 3.0 is the final release**, with 11,725 classes where the preview had
  11,560, in another order. Results, species lists, thresholds and embeddings of the
  preview do not carry over (:ref:`species-lists-match`, :ref:`scores-transfer`).
* **The acoustic and the geo 3.0 model name some species differently.** Match their
  labels by scientific name first (:ref:`location-filter-3-0`).

.. _upgrading-1-4-0:
.. _upgrading-public-names:

birdnet 1.4.0
-------------

* ``n_workers=None`` **fits the memory**: the default is the largest count that fits
  the memory available, at most one per physical core
  (:ref:`performance-default-workers`).
* **Public names come from** ``birdnet``. Import :class:`~birdnet.AcousticModelV3_0`,
  the ``VALID_`` lists and the other public names from the package; the module paths
  are internal, and ``birdnet.utils.helper`` was split
  (:ref:`api-public-and-internal`).
* **Errors come earlier and carry their cause.** Several invalid arguments raise
  :exc:`TypeError` or :exc:`ValueError` when the session is created, and the error of
  a failed run names the exception behind it (:ref:`errors-failed-run`).
* **CSV times carry into the next minute**: ``00:01:00.00`` where an export wrote
  ``00:00:60.00``.
* ``BIRDNET_APP_DATA`` **takes effect after the import**, where a value set after
  ``import birdnet`` was ignored.

.. _upgrading-1-3:

birdnet 1.3.0 and 1.3.1
-----------------------

* **Ogg Vorbis and Opus recordings** can score differently than with 1.3.0: since
  1.3.1 a file is decoded once, front to back.
* **Geo results hold float coordinates**, and ``half_precision=True`` returns float16
  scores.

.. _upgrading-1-2-0:

birdnet 1.2.0
-------------

* **2.4 Raven classifiers return the export's scores.** Earlier releases squashed them
  into the range from 0.5 to 0.73, so choose thresholds again.
* **The 3.0** ``tf`` **and** ``pb`` **backends take** ``batch_size=1`` only. Use
  ``onnx`` or ``pt`` for larger batches.
* **A Raven export's labels no longer carry the id column**
  (:ref:`species-lists-raven`), and ``classifier_type`` has no effect.
* ``load_custom`` **and** ``inspect_custom_tflite`` **start a process**, so a script
  that calls them needs the main guard (:ref:`processes-main-guard`).

.. _upgrading-1-1-0:

birdnet 1.1.0
-------------

* **TensorFlow is an optional extra.** Install ``birdnet[tf]``, or run without
  TensorFlow on ``onnx``, ``pt`` or ``tf`` with ``library="litert"``
  (:ref:`installation-extras`).
* **The 3.0 scores of 1.0.0 were squashed** into the range from 0.5 to 0.73 and cannot
  be compared with any later release.
* **Cached SavedModels download once more** at their first load after the upgrade.

.. _upgrading-1-0-0:

birdnet 1.0.0
-------------

* **Processes start with** ``spawn`` **on every platform**, so a script needs the main
  guard (:ref:`processes-main-guard`). ``BIRDNET_START_METHOD=fork`` keeps ``fork``
  (:ref:`processes-start-method`).
* **The progress callback runs on a background thread** (:ref:`progress-threads`).
* **Results of the 0.2 releases can hold corrupt rows** (:pr:`50`). Analyze again
  before you compare them with new results.

.. _upgrading-0-2:

Within the 0.2 releases
-----------------------

* 0.2.5 and 0.2.6 renamed ``library="tf"`` to ``"tflite"``.
* 0.2.11 renamed many classes and functions. Import the public names from ``birdnet``
  (:ref:`api-public-and-internal`).
* The column that names the input of a row is called ``input``; earlier exports can
  call it ``file_path``.
* 0.2.12 and 0.2.13 changed the sigmoid function, so scores of earlier releases can
  differ.

.. _upgrading-0-1:

Coming from 0.1
---------------

0.2.0 replaced the API of the 0.1 releases: classes such as ``ModelV2M4TFLite`` and
functions such as ``predict_species_within_audio_file`` are gone. Start with
:doc:`/get-started/quickstart`. On Python 3.10 and older, pip installs such an old
release.

.. _upgrading-carries-over:

What carries over
-----------------

* No release since 1.0.0 has removed a name from ``birdnet.__all__``.
* The official BirdNET 2.4 model and the geo models have had no new files since 1.0.0,
  so thresholds and species lists chosen for them carry over.
