Questions and answers
=====================

Error messages are on :doc:`/help/troubleshooting`.

About birdnet
-------------

.. _faq-related-projects:

How does birdnet relate to BirdNET-Analyzer and birdnetR?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

They are separate projects. birdnet is the BirdNET team's Python library that runs the
BirdNET models and Perch v2 from your code; it trains no classifiers.
`BirdNET-Analyzer <https://birdnet-team.github.io/BirdNET-Analyzer/>`__ is the team's
program for end users, which runs its analyses with birdnet and exports the custom
classifiers birdnet loads (:doc:`/guides/custom-classifiers`).
`birdnetR <https://birdnet-team.github.io/birdnetR/>`__ is the team's package for R.

.. _faq-without-tensorflow:

Can I use birdnet without TensorFlow?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, for every official model except Perch v2, where ONNX Runtime, LiteRT or PyTorch has
wheels (:ref:`installation-runtimes`). TensorFlow is needed for the ``pb`` backend, the
``tf`` backend with its default library, Perch v2 and the 3.0 geo model on ``tf``
(:ref:`installation-extras`).

.. versionchanged:: 1.1.0
   TensorFlow is an optional extra, ``birdnet[tf]``.

.. _faq-gpu:

Can I use a GPU on Windows or on a Mac?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On Windows, ``onnx`` runs on an NVIDIA GPU with ``onnxruntime-gpu`` or through DirectML
with ``onnxruntime-directml``, ``pt`` with a CUDA build of PyTorch, and ``pb`` only in
WSL2 (:ref:`gpus-install`). :bdg-warning:`experimental` On a Mac with Apple silicon,
``device="GPU"`` runs the official acoustic 3.0 model on ``onnx`` in ``fp32`` through
CoreML (:doc:`/deployment/mac-gpu`). The ``tf`` backend runs on the CPU only.

.. versionadded:: 1.7.0
   ``device="GPU"`` on a Mac with Apple silicon.

Running an analysis
-------------------

.. _faq-main-guard:

Why does ``predict`` fail with exit code 1, or run my script again?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the script calls birdnet without ``if __name__ == "__main__":``. Every process
birdnet starts imports your main script again: ``predict`` raises a
:exc:`RuntimeError`, or, on Linux with Python 3.11 and 3.12, each process runs the
analysis once more. Put the calls under the guard (:ref:`processes-main-guard`).

.. _faq-notebooks:

Can I use birdnet in a Jupyter notebook?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, without the main guard, and a function defined in a cell works as
``progress_callback`` or ``on_file_complete`` (:ref:`processes-notebooks`).

.. _faq-processes:

Why does birdnet start so many processes?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An acoustic analysis runs its model in worker processes, on the CPU by default one per
physical core or fewer where memory would not hold them, and reads the audio in a
producer process. On a node a scheduler shares, pass ``n_workers``: the default counts
every core of the machine (:ref:`performance-default-workers`).

.. _faq-ctrl-c:

What happens when I press Ctrl+C?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a terminal on macOS, the analysis stops within a second: ``predict`` or ``run``
raises :exc:`KeyboardInterrupt`, and each process prints a traceback and exits.
``SIGINT`` to your process alone and ``SIGTERM`` act differently
(:ref:`processes-interrupt`).

Audio and results
-----------------

.. _faq-channels:

Can I analyze each channel of a recording?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes: birdnet mixes a file to mono, so read it with ``soundfile`` and pass
``predict_arrays`` one ``(samples, sample_rate)`` tuple per channel. The first axis of
an array is time (:ref:`audio-arrays-layout`). :ref:`Audio in memory
<audio-arrays-channels>` shows the script.

.. _faq-formats:

Which audio formats does birdnet read?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Files with these suffixes, in upper or lower case:

.. bn-audio-formats::

Convert other files, such as ``.m4a``, ``.aac`` or ``.wma``, for example to FLAC. A
``.raw`` file is skipped: raw audio has no header that gives its sample rate
(:ref:`analyze-recordings-unreadable`).

.. _faq-order:

Why do results come back in another order than my files?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``predict`` makes each path absolute, drops repeated paths and sorts them; ``inputs``
holds that order, and every array and export follows it. Match results to your list by
path (:ref:`analyze-recordings-order`). Arrays passed to ``predict_arrays`` keep your
order.

.. _faq-csv-times:

Why are the times in a CSV file text?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The CSV export writes them as quoted ``HH:MM:SS.ss``, rounded to hundredths of a second
(:ref:`result-formats-csv`). Convert them with :func:`pandas.to_timedelta`, or export
with ``to_dataframe``, ``to_structured_array`` or ``to_parquet``, which keep the times
as floats.

Scores and filtering
--------------------

.. _faq-scores:

Is a score a probability?
^^^^^^^^^^^^^^^^^^^^^^^^^

No. A score ranks how strongly a segment matches a class; ``species_probs`` and the
``confidence`` column hold scores despite their names. Another model, release or score
option gives the same sound other scores, so choose thresholds for each
(:ref:`scores-transfer`).

.. _faq-score-differences:

Are the scores identical on every backend and precision?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

No. Each file of a model computes slightly different scores, and so does a GPU
(:ref:`gpus-scores`), so choose thresholds with the backend and precision you run.
Largest differences on the CPU, for the example recording and ten geo predictions:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Compared
     - Largest difference
   * - ``fp32`` on two backends
     - 0.00008
   * - ``fp16`` against ``fp32``
     - 0.017, geo 3.0: 0.039
   * - ``int8`` against ``fp32`` (BirdNET 2.4)
     - 0.24
   * - ``half_precision=True`` against the default
     - 0.00024

Embeddings differ likewise: those of the BirdNET 3.0 ``onnx`` ``fp16`` file by up to
0.018 from ``fp32``, with a cosine similarity of at least 0.999.

.. _faq-perch-threshold:

Why does my threshold not filter Perch v2 output?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Perch v2 returns logits by default (``apply_sigmoid=False``), so the default threshold
of 0.1 is a logit, a score of about 0.525. Pass ``apply_sigmoid=True``, or give the
thresholds as logits (:ref:`scores-thresholds`).

.. _faq-top-k-threshold:

Why do ``top_k`` and the threshold both apply?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In each segment birdnet masks every class below its threshold or outside
``custom_species_list``, then keeps the ``top_k`` best of the rest. For the ``top_k``
best classes whatever their scores, pass ``default_confidence_threshold=None`` and no
``custom_confidence_thresholds`` (:ref:`scores-combine`).

.. _faq-human-voices:

Does birdnet remove human voices?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

No, speech is scored like any other sound. To find it, pass the classes for people as
``custom_species_list`` and test the threshold on your own recordings. In ``en_us``:
``Homo sapiens_Human`` in BirdNET 3.0; ``Human vocal_Human vocal``,
``Human non-vocal_Human non-vocal`` and ``Human whistle_Human whistle`` in BirdNET 2.4;
``Homo sapiens`` and sound classes such as ``Speech`` in Perch v2
(:ref:`models-classes`).

Locations and the geo model
---------------------------

.. _faq-local-species:

Why does birdnet report species that do not occur where I recorded?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An acoustic model knows nothing about the place and scores every class. Restrict an
analysis with ``custom_species_list``, from your own list or from the geo model, which
predicts the species expected at a location and week (:doc:`/guides/location-filter`).

.. _faq-weeks:

Why are there only 48 weeks?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geo model counts four weeks to a month: ``week`` takes 1 to 48, or ``None`` for the
whole year, and the third week of May is week 19. For a date, the week is
``(month - 1) * 4`` plus its week within the month, from 1 to 4 (:ref:`geo-weeks`).

.. _faq-location-filter-classes:

Why are non-species classes missing after a location filter?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The 3.0 and 4.0 geo models have none of the 16 sound classes of BirdNET 3.0, such as
``Engine_Engine``, and the 2.4 geo model scores its 11 far below the default
``min_confidence``. Add the labels you want to keep to the list
(:ref:`location-filter-sound-classes`).

Models and releases
-------------------

.. _faq-model-folder:

Where does birdnet keep the models?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a folder named ``birdnet`` in the platform's folder for application data, such as
``~/.local/share/birdnet`` on Linux. ``BIRDNET_APP_DATA`` names another, also when set
in :data:`os.environ` before the first load (:ref:`cache-location`).

.. _faq-disk:

How much disk space do the models need?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each model, backend and precision is a download of its own. BirdNET 3.0 on ``onnx`` in
``fp32`` takes
:bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].file_size | MB`, plus a
label file of :bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | MB`
(:ref:`cache-inventory`). Files of an earlier release stay until you delete them
(:ref:`model-cache-clean-up`).

.. _faq-offline:

Can birdnet run without internet access?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, once the model cache holds the files: load each model once with the same birdnet
release on a machine with access, or copy such a cache, and set ``BIRDNET_OFFLINE=1``
so that a missing file raises instead of downloading (:ref:`model-cache-offline`).

.. _faq-releases:

Do results change between birdnet releases?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

They can, under the same model version too: a release can bring new model files, as
:ref:`1.5.0 <changelog-v1-5-0>` and :ref:`1.5.1 <changelog-v1-5-1>` did for BirdNET 3.0,
or change how results are computed (:doc:`/get-started/upgrading`). A result does not
record the birdnet release, so keep ``importlib.metadata.version("birdnet")`` with it
(:ref:`result-formats-not-recorded`).
