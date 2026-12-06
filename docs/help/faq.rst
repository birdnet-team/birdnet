Questions and answers
=====================

Short answers to the questions that recur in birdnet's issue tracker. Each answer opens
with the verdict and links the page that states the rule. To look up the text of an
error message, search :doc:`/help/troubleshooting` instead;
:doc:`/help/known-limitations` lists the open problems of this version.

.. contents:: On this page
   :local:
   :depth: 2

About birdnet
-------------

.. _faq-related-projects:

How does birdnet relate to BirdNET-Analyzer, birdnetR and birdnetlib?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

They are separate projects. birdnet is the BirdNET team's Python library: it runs the
BirdNET models and Perch v2 from your own code and returns the results as arrays and
tables. It has no graphical interface and trains no classifiers.

* `BirdNET-Analyzer <https://birdnet-team.github.io/BirdNET-Analyzer/>`__ is the team's
  program for end users, with a graphical interface and command-line tools that analyze
  recordings, train custom classifiers, extract segments and evaluate detections. It
  runs its analyses with birdnet, and birdnet loads the custom classifiers it exports
  (:doc:`/guides/custom-classifiers`).
* `birdnetR <https://birdnet-team.github.io/birdnetR/>`__ is the team's package for R.
* `birdnetlib <https://github.com/joeweiss/birdnetlib>`__ is a Python library by another
  author, not by the BirdNET team (:issue:`1`).

.. _faq-which-model:

Which model should I use?
^^^^^^^^^^^^^^^^^^^^^^^^^

BirdNET 3.0, for new work. It has the most classes of the BirdNET models and runs on
every backend, among them ``onnx``, whose runtime comes with the base install wherever
it has wheels. The other models have their own uses:

* **BirdNET 2.4**, for work that started with it: its scores and thresholds do not carry
  over to BirdNET 3.0, and its labels differ.
* **Perch v2**, for its other classes and its own embeddings. It needs TensorFlow.
* **The geo model**, which predicts the species expected at a location and week, takes
  no audio. Use it on its own, or to restrict an acoustic analysis to the species of a
  place.

:doc:`/get-started/choose-a-model` compares them. BirdNET models older than 2.4 are not
among them: :func:`~birdnet.load` takes the versions ``"2.4"`` and ``"3.0"`` only
(:ref:`models-birdnet-2-4`).

Installation
------------

.. _faq-no-load:

Why does birdnet have no attribute ``load``?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Most likely because the installed birdnet is an old release, whose API had no ``load``.
On Python 3.10 and older, pip skips the current releases, which need Python 3.11 or
newer, and can install such an old one instead. Print the installed release with
``importlib.metadata.version("birdnet")``, and install birdnet into an environment with
a newer Python (:ref:`installation-python`, :issue:`14`).

.. _faq-zsh:

Why does ``pip install birdnet[tf]`` fail in zsh?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because zsh, the default shell of macOS, reads the brackets as a file pattern and stops
with :extmsg:`no matches found: birdnet[tf]`. Put the name in quotes:
``pip install "birdnet[tf]"`` (:ref:`installation-extras`).

.. _faq-without-tensorflow:

Can I use birdnet without TensorFlow?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, for every official model except Perch v2, as long as a runtime other than
TensorFlow has wheels for your platform and Python version:

* ONNX Runtime, from the base install, runs BirdNET 3.0 and the 3.0 geo model on the
  ``onnx`` backend;
* LiteRT, from the base install, runs BirdNET 2.4, BirdNET 3.0 and the 2.4 geo model
  on the ``tf`` backend with ``library="litert"``;
* PyTorch, from ``birdnet[pt]``, runs the two 3.0 models on the ``pt`` backend.

TensorFlow is needed for the ``pb`` backend, for the ``tf`` backend with its default
library ``"tflite"``, for Perch v2 and for the 3.0 geo model on ``tf``. The base install
brings LiteRT up to Python 3.13 on Linux, on Windows on x64 and on a Mac with Apple
silicon; on Python 3.14 there, add it with ``pip install ai-edge-litert``
(:ref:`installation-runtimes`).

.. versionchanged:: 1.1.0
   TensorFlow is an optional extra, ``birdnet[tf]``.

.. _faq-gpu:

Can I use a GPU on Windows or on a Mac?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, with some backends:

* **Windows.** The ``onnx`` backend runs on an NVIDIA GPU with ``onnxruntime-gpu``, and
  through DirectML with ``onnxruntime-directml``, a path birdnet's tests do not run on a
  GPU. The ``pt`` backend runs with a CUDA build of PyTorch. The ``pb`` backend needs
  ``birdnet[and-cuda]``, which installs TensorFlow with CUDA on Linux only, so on
  Windows it reaches a GPU in WSL2.
* **Mac.** :bdg-warning:`experimental` On Apple silicon, ``device="GPU"`` runs the
  official acoustic 3.0 model on the ``onnx`` backend in ``fp32`` through CoreML, with
  3 s segments only and under birdnet's default start method, ``spawn``. CoreML takes
  no other model and no custom model, and the ``pt`` backend never runs on a Mac's GPU
  (:doc:`/deployment/mac-gpu`).

The ``tf`` backend runs on the CPU only, on every system. :ref:`GPUs <gpus-install>`
gives the install commands.

.. versionadded:: next
   ``device="GPU"`` on a Mac with Apple silicon.

Running an analysis
-------------------

.. _faq-main-guard:

Why does ``predict`` fail with exit code 1, or run my script again?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Usually because the script calls birdnet without the main guard; a script piped into
Python on standard input fails the same way (:ref:`processes-notebooks`). birdnet
starts its processes with ``spawn`` by default, and each of them imports your main
script again:

* On macOS and Windows, and on Linux with Python 3.13 or newer, birdnet stops the
  repeated call, and ``predict`` raises a :exc:`RuntimeError` that begins with
  :errmsg:`Pipeline process '…' exited unexpectedly with exit code 1 before it
  finished its work.` and names the guard.
* On Linux with Python 3.11 or 3.12, each new process runs your analysis once more
  (:ref:`known-limitations-linux-fork`).

Put the calls under ``if __name__ == "__main__":`` (:ref:`processes-main-guard`,
:issue:`109`).

.. _faq-notebooks:

Can I use birdnet in a Jupyter notebook?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, and without the main guard, which only a script file needs: the processes birdnet
starts import nothing of a notebook's code. A function defined in a cell works as
``progress_callback`` or ``on_file_complete`` (:ref:`processes-notebooks`).

.. _faq-processes:

Why does birdnet start so many processes?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because an acoustic analysis runs its model in worker processes, each with its own copy
of the model, and one producer process reads the audio for them. On the CPU, the
default is one worker per physical core, or fewer where by birdnet's estimate the
available memory would not hold them. Pass ``n_workers`` to choose the count yourself,
above all on a node that a scheduler shares: the default counts every core of the
machine, not the cores your job was given (:ref:`performance-default-workers`,
:ref:`performance-n-workers`, :ref:`known-limitations-default-workers`, :issue:`56`).

.. _faq-ctrl-c:

What happens when I press Ctrl+C?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a terminal on macOS, where it was measured, the analysis stops within a second:
``predict`` or ``run`` raises :exc:`KeyboardInterrupt`, each process of the session
prints its own traceback and exits, and nothing is left behind. ``SIGINT`` sent to
your process alone and ``SIGTERM`` act differently, and a signal handler that calls
``cancel()`` stops a run without the tracebacks (:ref:`processes-interrupt`).

Audio and results
-----------------

.. _faq-channels:

Can I analyze each channel of a recording?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, by passing each channel as an array of its own: birdnet mixes a file with several
channels to mono, the mean of its channels, and has no option that picks one. Read the
file with ``soundfile`` and pass ``predict_arrays`` a list with one
``(samples, sample_rate)`` tuple per channel; input ``i`` of the result is the ``i``-th
tuple.

The first axis of an array is always time. An array with the channels first,
``(n_channels, n_samples)``, passes every check and is analyzed as an input only
``n_channels`` samples long (:ref:`known-limitations-channels-first`).
:ref:`Audio in memory <audio-arrays-channels>` shows the script (:issue:`9`,
:issue:`13`).

.. _faq-formats:

Which audio formats does birdnet read?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

birdnet reads files with these suffixes, in upper or lower case, through ``soundfile``:

.. bn-audio-formats::

A file with another suffix, such as ``.m4a``, ``.aac`` or ``.wma``, raises
:exc:`ValueError` when you name it and is skipped in a folder: convert it first, for
example to FLAC. A ``.raw`` file passes the suffix check but is never read, since raw
audio has no header that gives its sample rate (:ref:`known-limitations-raw-suffix`).
:ref:`Analyze recordings <analyze-recordings-formats>` says which files of a folder
birdnet reads.

.. _faq-order:

Why do results come back in another order than my files?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because ``predict`` sorts them. Before a run it makes each path absolute, drops repeated
paths and sorts them as :class:`pathlib.Path` objects. ``inputs`` holds that order, and
every array and export of the result follows it (:ref:`result-formats-rows`), so match
a result to your own list by absolute path, not by position
(:ref:`analyze-recordings-order`). Arrays passed to ``predict_arrays`` keep the order
you gave.

.. _faq-csv-times:

Why are the times in a CSV file text?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the CSV export writes them as text: ``HH:MM:SS.ss``, rounded to hundredths of a
second and quoted, such as ``"00:01:03.00"`` (:ref:`result-formats-csv`). For numbers of
seconds, convert the text with :func:`pandas.to_timedelta` when you read the file, or
export with ``to_dataframe``, ``to_structured_array`` or ``to_parquet``, which keep the
times as floats without that rounding. With ``half_precision=True`` the scores in a
Parquet file are ``halffloat``, which not every Arrow reader supports (:issue:`42`).

Scores and filtering
--------------------

.. _faq-scores:

Is a score a probability?
^^^^^^^^^^^^^^^^^^^^^^^^^

No. A score ranks how strongly a segment matches a class; it is not the probability
that the detection is correct. ``species_probs`` and the ``confidence`` column hold
scores despite their names, and Perch v2 returns logits by default. Another model,
another release of a model or other score options give the same sound other scores, so
choose thresholds for each (:ref:`scores-transfer`). :doc:`/guides/scores` explains the
values of each model and option.

.. _faq-perch-threshold:

Why does my threshold not filter Perch v2 output?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because Perch v2 returns logits by default (``apply_sigmoid=False``), and a threshold is
compared with whatever the result holds. The default threshold of 0.1 is therefore a
logit, which equals a score of about 0.525. Pass ``apply_sigmoid=True`` to compare
scores, or give the thresholds as logits (:ref:`scores-thresholds`).

.. _faq-top-k-threshold:

Why do ``top_k`` and the threshold both apply?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because they are two filters of one detection. In each segment birdnet masks every
class below its threshold or outside ``custom_species_list``, then fills the ``top_k``
slots with the best of the rest, so a segment yields from 0 to ``top_k`` detections. For
the ``top_k`` best classes whatever their scores, pass
``default_confidence_threshold=None`` and no ``custom_confidence_thresholds``
(:ref:`scores-combine`, :issue:`27`).

.. _faq-human-voices:

Does birdnet remove human voices?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

No. birdnet writes no audio and has no filter for speech: a segment with speech is
scored like any other. To find such segments, for example to keep them out of a
published dataset, use the classes for people. Their labels in the default language,
``en_us``:

* BirdNET 3.0: the species class ``Homo sapiens_Human``;
* BirdNET 2.4: ``Human vocal_Human vocal``, ``Human non-vocal_Human non-vocal`` and
  ``Human whistle_Human whistle``;
* Perch v2: ``Homo sapiens`` and sound classes such as ``Speech``.

Pass these labels as ``custom_species_list``, so that ``top_k`` and the other classes of
a segment cannot hide them, and check on recordings of your own how well they find
speech before you choose the threshold. :ref:`Models <models-classes>` describes the
classes of each model.

Locations and the geo model
---------------------------

.. _faq-local-species:

Why does birdnet report species that do not occur where I recorded?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because an acoustic model knows nothing about the place of a recording: it scores every
one of its classes in every segment. Restrict an analysis to the species you expect with
``custom_species_list``, from a list of your own or from the species the geo model
expects at the location and week. A list masks the other classes; it does not change
the scores of those it keeps (:doc:`/guides/location-filter`).

.. _faq-weeks:

Why are there only 48 weeks?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the geo model counts its weeks four to a month, as the BirdNET-Analyzer
documentation states: ``week`` takes an integer from 1 to 48, or ``None`` for the whole
year, and the third week of May is week 19. A calendar week, of which a year has 52 or
53, is therefore not a value to pass as it is. For a date, the week is
``(month - 1) * 4`` plus its week within the month, from 1 to 4. Which days fall into
which of the four that documentation does not say, and birdnet has no function for it;
:ref:`Species by location <geo-weeks>` shows one reasonable choice.

An integer outside 1 to 48 raises :exc:`ValueError` with :errmsg:`Value for 'week' is
invalid! It needs to be either None or in interval [1, 48].` A value that is not an
integer, such as ``20.0``, raises :exc:`TypeError` (:issue:`7`).

.. _faq-location-filter-classes:

Why are the classes that are not species missing after a location filter?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the geo model does not keep them:

* The 3.0 geo model has no such classes, so its species never include the 16 sound
  classes of BirdNET 3.0, such as ``Engine_Engine``. People and dogs are species in both
  3.0 models (``Homo sapiens_Human``, ``Canis familiaris_Domestic Dog``) and stay where
  the geo model keeps them.
* The 2.4 geo model has the 11 such classes of BirdNET 2.4 but scores them far below its
  default ``min_confidence`` of 0.03. In one run on the ``pb`` backend, at latitude 42.5
  and longitude -76.45, each of them scored below 0.0001 for week 20 and below 0.001 for
  the whole year.

Add the labels you want to keep, such as ``Engine_Engine``, to the list before you pass
it. With the 2.4 geo model, ``min_confidence=0.0`` keeps them as well, but it keeps
every other class too, so the list no longer restricts anything
(:ref:`location-filter-sound-classes`, :issue:`6`).

Models and releases
-------------------

.. _faq-model-folder:

Where does birdnet keep the models?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In its app data folder: a folder named ``birdnet`` in the platform's folder for
application data, such as ``~/.local/share/birdnet`` on Linux. ``BIRDNET_APP_DATA``
names another folder, and birdnet reads it whenever it needs a path, so setting it in
:data:`os.environ` before the first load works too (:ref:`cache-location`,
:issue:`11`).

.. _faq-disk:

How much disk space do the models need?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As much as the models you load: each model, backend and precision is a download of its
own. BirdNET 3.0 on ``onnx`` in ``fp32``, the model of this documentation's examples, is
a file of :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].file_size | MB`,
plus a label file of :bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | MB`
that all its backends share. :ref:`Model cache <cache-inventory>` lists every download
with its size in bytes.

When a birdnet release changes the files of BirdNET 3.0, as 1.5.0 and 1.5.1 did, the
old files stay in the cache until you delete them (:ref:`model-cache-clean-up`).

.. _faq-offline:

Can birdnet run without internet access?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, once its model cache holds the files. Load each model once with the same birdnet
release on a machine with access, or copy such a cache, and set ``BIRDNET_OFFLINE=1``:
a load that misses a file then raises a subclass of :exc:`ValueError` instead of
downloading it, or an :exc:`OSError` such as :exc:`PermissionError` in a cache it
cannot write to. Only :func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download;
:func:`~birdnet.load_custom` and the analyses never do (:ref:`model-cache-offline`).

.. _faq-releases:

Do results change between birdnet releases?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yes, they can, under the same model version too:

* A release can bring new files of a model, as
  :ref:`birdnet 1.5.0 <changelog-v1-5-0>` and :ref:`1.5.1 <changelog-v1-5-1>` did for
  BirdNET 3.0 (:ref:`models-releases`).
* A release can fix how results are computed or exported;
  :doc:`/get-started/upgrading` lists the changes that change results.
* The backend and the runtime that computes a score can change its last digits
  (:ref:`known-limitations-numeric`).

A result records the model version, such as ``"3.0"``, but not the birdnet release, so
keep ``importlib.metadata.version("birdnet")`` with your results
(:ref:`result-formats-not-recorded`).
