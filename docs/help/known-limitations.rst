Known limitations
=================

This page lists the open problems of this version of birdnet, such as runs that fail or
hang and results that are wrong without an error. Each entry gives the condition, the
effect and a way around it, and leaves the page in the release that fixes it; the
:doc:`changelog </reference/changelog>` records the fix. Limits by design, such as which
backend runs where, are on :doc:`/reference/support-matrix`, and the text of each error
on :doc:`/help/troubleshooting`.

.. contents:: On this page
   :local:
   :depth: 2

.. _known-limitations-runs:

Runs that fail
--------------

.. _known-limitations-undecodable:

A file that cannot be decoded fails the whole run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A file whose header reads but whose audio cannot be decoded, such as a FLAC file with
damaged frames, fails the run: the :exc:`RuntimeError` names the producer and the
decoder's error, not the file, and the run returns no result. Only a file whose header
cannot be read is skipped and listed as unprocessable (:ref:`errors-unreadable-files`).

**Workaround.** Decode every file once before a long run. This script prints each file
in ``recordings/`` that libsndfile cannot read to its end:

.. code-block:: python

   from pathlib import Path

   import soundfile

   # Decodes each file once, block by block, as an analysis reads it.
   for path in sorted(Path("recordings").rglob("*")):
     if not path.is_file():
       continue
     try:
       for _ in soundfile.blocks(path, blocksize=65_536):
         pass
     except (soundfile.SoundFileError, TypeError) as error:
       print(f"{path}: {error}")

For a FLAC file with the second half of its bytes overwritten with zeros, it printed
:extmsg:`Error : flac decoder lost sync.`, the error that had failed the analysis of the
same folder (soundfile 0.14.0, libsndfile 1.2.2, macOS). It also lists files that an
analysis skips, such as empty ones. :ref:`Analyze a large dataset
<large-datasets-unreadable>` sets such files aside and resumes a run.

.. _known-limitations-short-segments:

Short segments fail BirdNET 3.0 runs or crash a worker
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the official ``tf``, ``pt`` and ``onnx`` files of BirdNET 3.0, creating a session
checks only that ``segment_size_s`` is positive and finite, so a length the model cannot
process fails the run instead. On an Apple M1:

* 0.01 s failed on all three backends with :errmsg:`Pipeline process '…' failed: …` and
  the runtime's own error;
* on ``tf``, 0.1 s and 0.2 s crashed the worker with both values of ``library``,
  ``"tflite"`` and ``"litert"``. The error reports
  exit code -11 and says that this usually means a kill from outside, such as by the
  out-of-memory killer, or a crash in native code; its advice to lower ``n_workers`` or
  ``batch_size`` does not help.

**Workaround.** Use the ``onnx`` or ``pt`` backend, which analyzed 0.1 s segments in
the same test, or a longer segment: on ``tf``, 0.3 s ran with both libraries. Try a new
length on a short recording before a long run.
:ref:`AcousticModelV3_0 <acoustic-model-v3-0-differences>` describes
``segment_size_s``.

.. _known-limitations-small-top-k:

The default ``top_k`` fails for small classifiers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``top_k`` defaults to 5 and must be at most the number of classes, so ``predict``,
``predict_arrays`` and ``predict_session`` of a custom classifier with one to four
classes raise :exc:`ValueError` before anything runs: :errmsg:`top k must be in the
range [1, …]`.

**Workaround.** Pass ``top_k=None``, which sets no limit, or a value no larger than the
number of classes.

.. _known-limitations-repeated-label:

A repeated label breaks a custom classifier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A line that repeats in the label file of a custom classifier counts once, so the file
yields fewer labels than the model has outputs. With ``check_validity=True``,
:func:`~birdnet.load_custom` raises :exc:`ValueError` with :errmsg:`outputs, but
species list '…' has … species!`. With ``check_validity=False`` the model loads, and no
label is shifted silently: with a TFLite classifier, and with the official 3.0 ``onnx``
file loaded through ``load_custom``, the first run failed in a worker. For the 3.0 file
the worker's :exc:`ValueError` was NumPy's :extmsg:`operands could not be broadcast
together with shapes (1,11725) (1,11724)`, the outputs against the labels.

A file in which every line is the same leaves one label. Then the default ``top_k``
raises :exc:`ValueError` before the run (:ref:`known-limitations-small-top-k`). With
``top_k=None``, the run of the 3.0 ``onnx`` file failed with a :exc:`RuntimeError`
that carries an :exc:`AssertionError` without a message, while a TFLite classifier with
four outputs ran, and ``to_csv`` of its result raised :exc:`IndexError`.

**Workaround.** Give every class a label of its own.

.. _known-limitations-max-n-files:

``run_arrays`` does not check ``max_n_files``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``run_arrays`` takes any number of arrays, but sizes the index of its inputs from
``max_n_files``, so with NumPy 2 more arrays than that index holds fail the run: with
``max_n_files=1`` and NumPy 2.5.1, 256 arrays ran and 257 failed with
:extmsg:`OverflowError: Python integer 256 out of bounds for uint8`. ``run`` refuses
more files than ``max_n_files`` before it starts.

**Workaround.** Pass at most ``max_n_files`` arrays to each ``run_arrays`` call.

.. _known-limitations-assertion-errors:

Some errors are an ``AssertionError`` without a message
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unless Python runs with ``-O``, these raise an :exc:`AssertionError` without a
message:

* A model whose file or folder was deleted or moved after it was loaded fails when a
  session is created, also from ``predict``. Load the model again
  (:ref:`errors-phases`).
* On Windows, ``import birdnet`` fails when neither ``BIRDNET_APP_DATA`` nor ``APPDATA``
  is set. Set ``BIRDNET_APP_DATA`` (:ref:`cache-location`).

.. _known-limitations-sessions:

Sessions and processes
----------------------

.. _known-limitations-session-reuse:

A session reused in the same block can wait forever
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After a run that failed or was cancelled, and after
:meth:`~birdnet.AcousticSessionBase.cancel` or :meth:`~birdnet.AcousticSessionBase.end`,
another run inside the same ``with`` block can raise, return a result or wait forever,
depending on timing.

**Workaround.** Leave the block and enter the session again before the next run
(:ref:`errors-session-state`).

.. _known-limitations-callback-exit:

A run hangs when ``on_file_complete`` raises ``SystemExit``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An exception from ``on_file_complete`` that is not an :exc:`Exception`, such as
:exc:`SystemExit` from :func:`sys.exit`, is not caught: the callback's thread ends, and
the run waits until another thread cancels its session. ``predict`` and ``encode``,
which give you no session to cancel, wait forever. An :exc:`Exception` fails the run
(:ref:`per-file-results-errors`).

**Workaround.** Catch :exc:`BaseException` inside the callback and raise a
:exc:`RuntimeError` from it, which fails the run.

.. _known-limitations-pyarrow-callback:

An Arrow or Parquet export in ``on_file_complete`` can crash the process
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A session calls ``on_file_complete`` on a new thread each time it is entered, and
``predict`` on a new one at every call. When your process imports pyarrow first on such
a thread, as ``to_arrow_table()`` and ``to_parquet()`` do when they run there, a
callback of a later session that exports to Arrow or Parquet can end the process with
a segmentation fault, and every result not yet saved is lost. In a test with pyarrow
25.0.0 and Python 3.13 on macOS, the first session completed and the second crashed.
The cause is in pyarrow: the crash also occurred without birdnet, with pyarrow imported
on a thread that had ended and used on another one. Other versions and Linux were not
tried.

**Workaround.** Import pyarrow on the main thread before the first session, as the
script of :ref:`Analyze a large dataset <large-datasets-script>` does
(:doc:`/apps/per-file-results`).

.. _known-limitations-sigint-alone:

``SIGINT`` to your process alone does not cancel the run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A :exc:`KeyboardInterrupt` in your process does not cancel the run. When ``SIGINT``
reaches your process but not the processes of the session, as from ``kill -INT`` with
the ID of your process, ``run`` raises at once, but the producer and a worker that has
begun the run go on with it, and leaving the ``with`` block, or ``predict``, waits for
them. After about 25 s the teardown budget terminates what is left, and the session
log holds :errmsg:`Process '…' did not exit within the teardown budget; terminating.`
for each. In a test on macOS with one worker, leaving took 25.1 to 25.2 s in 64 runs
on 40 min of audio. On 6 min of audio, whose run ended a few seconds after the signal,
it took until that end, 6.6 to 10.6 s in 16 runs, but 25.2 s in each of 6 runs with
``show_stats="progress"``, whose performance tracker waits for your process to report
the end of the run, and of 6 runs with ``top_k=None``, whose worker finished the run
but could not send its output. In a terminal on macOS, :kbd:`Ctrl+C` reaches every
process and stops a run within a second (:ref:`processes-interrupt`).

**Workaround.** Send ``SIGINT`` to the whole process group, as :kbd:`Ctrl+C` does, or
let a signal handler call :meth:`~birdnet.AcousticSessionBase.cancel`
(:ref:`processes-interrupt-handler`). With a session, you can also catch the
:exc:`KeyboardInterrupt` of ``run`` inside the ``with`` block and call ``cancel()``
before you leave it.

.. _known-limitations-default-workers:

The default worker count can overload a shared machine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``n_workers=None`` and a single device, the worker count takes every physical core
of the machine, whatever CPU affinity or CPU quota the process has, and fits only the
available memory or a cgroup memory limit: not other memory limits, not GPU memory and
not the result in your process beyond a fixed reserve
(:ref:`performance-default-workers`). On a shared node or in a container, a session can
start more workers than the job may use, and a worker killed for memory fails the run.
The threads of a CPU worker on ``onnx``, ``pt`` and ``pb`` are counted from the
physical cores of the machine too, also when ``n_workers`` is set.

**Workaround.** Set ``n_workers`` yourself (:ref:`performance-n-workers`). For the
threads, request whole nodes or use the ``tf`` backend (:ref:`clusters-size`).

.. _known-limitations-linux-fork:

On Linux with Python 3.11 and 3.12, later sessions use ``fork``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With these Python versions on Linux, the first process that birdnet starts with
``spawn`` fixes the global start method to ``fork``. Every later session in the same
process then starts its processes with ``fork``, and a script without the main guard
goes undetected.

**Workaround.** Set ``BIRDNET_START_METHOD=spawn``, or call
``multiprocessing.set_start_method("spawn")`` once at the start of your program
(:ref:`processes-start-method`).

.. _known-limitations-fork-entry:

A session that fails to open under ``fork`` leaves processes behind
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Under the ``fork`` start method, a session on the ``tf`` backend with one device for all
workers loads the model in your process when it is entered, after its producers have
started. When that load fails, with a :exc:`RuntimeError` that says
:errmsg:`Error during backend initialization: …`, the producers, two threads and the
shared memory of the session remain until your process ends. In a test on macOS with
Python 3.13, each further attempt started one more producer and printed an
:exc:`AssertionError` traceback from a thread to standard error.

**Workaround.** Keep birdnet's default start method, ``spawn``, or end the process after
this error (:ref:`processes-start-method`).

.. _known-limitations-results:

Results that are wrong without an error
---------------------------------------

.. _known-limitations-hop-float16:

Start times computed from ``hop_duration_s`` can be rounded or infinite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:attr:`~birdnet.AcousticPredictionResultBase.hop_duration_s` is a NumPy ``float16``
scalar when the segment length, the overlap and ``speed`` are each exact in
``float16``, as the defaults are (:ref:`result-formats-times`). With NumPy 2, a Python
``int`` times that scalar stays ``float16``, so ``j * result.hop_duration_s``, with
``j`` from ``range`` or ``enumerate``, loses precision without an error. With the
defaults and NumPy 2.5.1, it was rounded above 2,048 s, so that segment 701 started at
2,104 s instead of 2,103 s, and it was ``inf`` from 65,499 s on;
``j * result.hop_duration_s * 1000``, a time in milliseconds, was ``inf`` from 66 s on.

**Workaround.** Convert the hop first: ``j * float(result.hop_duration_s)``. A ``j``
from :func:`numpy.arange`, a NumPy ``int64``, gives a ``float64`` too.

.. _known-limitations-channels-first:

A channels-first array is read as a few samples
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An array of shape ``(channels, samples)``, with one row per channel, is read as a
recording of ``channels`` samples, without an error, because the first axis of an audio
array is always time. A ``(2, 432000)`` array at 48 kHz was analyzed as 0.00004 s of
audio: one segment, padded with silence, which still gave one detection in this run.

**Workaround.** Pass the transposed array, ``audio.T`` (:ref:`audio-arrays-layout`).

.. _known-limitations-raw-suffix:

Files with the suffix ``.raw`` are never analyzed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``.raw`` is on the list of suffixes birdnet accepts, so a folder's ``.raw`` files are
inputs of the run. Raw audio has no header that gives its sample rate, so each one is
skipped and listed as unprocessable.

**Workaround.** Read the file with ``soundfile.read``, giving ``samplerate``,
``channels`` and ``subtype``, and pass the samples to ``predict_arrays``, or convert the
file to WAV.

.. _known-limitations-nan-silence:

Older BirdNET 3.0 exports can return NaN for silence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Raven export of a custom classifier built from a BirdNET 3.0 release before 3.0.1 can
return NaN scores and embeddings for a segment of digital silence. It inherits this from
the SavedModel it was built from (changelog of
:ref:`1.2.0 <changelog-v1-2-0-known-limitations>`): the official ``pb`` and ``onnx``
files returned NaN until release 3.0.1 of the files, which birdnet uses from
:ref:`1.5.1 <changelog-v1-5-1>` on. A Raven export that birdnet's tests build from
release 3.0.1 returned finite scores for 6 s of zeros on an Apple M1.

**Workaround.** Analyze an array of zeros with the export, with
``default_confidence_threshold=None``, and look for NaN in ``species_probs``, which
holds the scores, with ``numpy.isnan``.

.. _known-limitations-geo:

Geo model
---------

.. _known-limitations-geo-species:

The geo 3.0 species stop an acoustic 3.0 analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geo model, which predicts the species expected at a location and week, has classes
that the acoustic 3.0 model does not, such as moths, beetles and salamanders, and names
some species differently. Its :meth:`~birdnet.GeoPredictionResult.to_set` passed to an
acoustic 3.0 model as ``custom_species_list`` therefore raises :exc:`ValueError` with
:errmsg:`species '…' is not available in the model`: at 42.5, -76.45 in week 20, on the
``onnx`` backend with the default ``min_confidence``, 105 of the 467 species it returned
were not labels of the acoustic model.

**Workaround.** Keep the labels the acoustic model has, matched by scientific name
(:ref:`species-lists-match`, :ref:`location-filter-3-0`).

.. _known-limitations-geo-regional-languages:

Regional languages of the geo 3.0 model carry many English names
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``lang`` set to ``pt_pt``, ``es_ec``, ``es_es`` or ``es_mx``, 1,118 to 1,852 of the
14,082 labels of the 3.0 geo model carry the English name of a class that ``pt`` or
``es`` names (:ref:`species-lists-fallbacks`). The model's taxonomy holds the English
name in these languages' columns for those classes, so birdnet finds a name there and
reads no other column. BirdNET 3.0 builds its labels from another file, so for a class
that both models have, the geo and the acoustic label can differ in the common name.

**Workaround.** Load the geo model with ``lang="pt"`` or ``lang="es"`` for the names of
the base language in place of the regional ones, or match geo and acoustic labels by
scientific name (:ref:`species-lists-match`).

.. _known-limitations-empty-species-set:

An empty species set lifts the filter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``to_set()`` returns an empty set when no class reaches ``min_confidence``, and an empty
``custom_species_list`` keeps every class, as ``None`` does. The analysis then runs
without a filter and without an error.

**Workaround.** Check the set before you pass it (:ref:`species-lists-filter`).

.. _known-limitations-geo-pb-cuda:

A geo model on ``pb`` hides CUDA GPUs from later analyses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A geo model runs in your process, and on the ``pb`` backend it sets
``CUDA_VISIBLE_DEVICES`` there and leaves it set: empty on the CPU, the index of the GPU
on a GPU. Every process started later with ``spawn`` or ``fork`` inherits it
(:ref:`environment-set`), so after a geo prediction on ``pb`` on the CPU, the workers
of an acoustic analysis on the ``onnx`` or ``pt`` backend see no CUDA GPU.

Your process keeps the GPUs that TensorFlow listed at its first use, so a later geo
model on ``pb`` in the same process cannot change them. After a prediction on the CPU,
one with ``device="GPU"`` raises :exc:`ValueError` with
:errmsg:`No GPU found! Please check your TensorFlow installation`, and after one on
``"GPU:0"``, one on ``"GPU:1"`` runs on the first GPU again. This is read from the code
of birdnet and TensorFlow, not run.

**Workaround.** Run the geo model on ``onnx`` or ``pt``, or set ``CUDA_VISIBLE_DEVICES``
in :data:`os.environ` back to what it was before the geo model ran, removing it if it
was not set, before you create the acoustic session. Run a geo model on ``pb`` on
another GPU, or on a GPU after the CPU, in a new process.

.. _known-limitations-install:

Files, cache and installation
-----------------------------

.. _known-limitations-pickle:

Loading a result file can run code
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:meth:`~birdnet.AcousticPredictionResultBase.load`,
:meth:`~birdnet.AcousticEncodingResultBase.load` and
:meth:`~birdnet.GeoPredictionResult.load` read the ``.npz`` file with pickling allowed,
so a crafted file can run code while it loads. ``save()`` writes no pickled objects.

**Workaround.** Load only files you trust. Open any other with :func:`numpy.load`,
whose default ``allow_pickle=False`` refuses pickled data.

.. _known-limitations-shared-cache:

A cache shared between machines or accounts needs to be filled first
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Processes that start together on an empty shared cache download some files more than
once: the 3.0 model files of ``tf``, ``onnx`` and ``pt`` take no lock, and the other
locks compare process IDs on the local machine only (:ref:`cache-locks`). On Linux and
macOS, those model files and the 3.0 label files are readable by their owner only, so
the load of another account fails with :exc:`PermissionError` (:ref:`cache-file-modes`).

**Workaround.** Fill the cache from one machine and one account, then give the others
read access (:ref:`model-cache-share`).

.. _known-limitations-session-logs:

Session logs collect in the temporary folder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each acoustic session writes two log files and deletes neither
(:ref:`pipeline-session-logs`). A session has no property with the path of its log; the
message of a failed or cancelled run names it, and with ``show_stats="benchmark"`` so
does the line the session prints when it is entered. Without ``show_stats="benchmark"``,
entering the same session object again overwrites both files, so the log of a failed
run is gone once you enter its session again. On Linux and macOS, leaving a session
whose log file was removed while it was open raises :exc:`FileNotFoundError`, and the
session object cannot be entered again.

**Workaround.** Delete old ``birdnet_session_*.log`` files from time to time, while
none of your programs has a session open (:ref:`logging-clean-up`), and copy the log of
a failed run before you enter its session again. Python takes the temporary folder from
the first usable one of ``TMPDIR``, ``TEMP`` and ``TMP``, so setting ``TMPDIR`` before
the program starts moves the logs. :ref:`Logging <logging-open-log>` reads the path from
an error.

.. _known-limitations-repro-extra:

The ``repro`` extra is out of date
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``birdnet[repro]`` pins exact versions of most dependencies for Python 3.12 on the CPU,
but nothing enforces these conditions, and the geo 3.0 ``tf`` backend refuses the
TensorFlow version it pins (:ref:`installation-extras`).

**Workaround.** Record the versions of your own environment, for example with
``pip freeze``. Issue: :issue:`88`.

.. _known-limitations-numeric:

Numeric differences
-------------------

The backends and precisions of one model give different scores for the same input, so
choose thresholds with the backend and precision you run. Over all classes of the 40
segments of the example recording, in one run each with one worker on the CPU of an
Apple M1, the scores differed by at most:

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Compared
     - Largest difference
   * - BirdNET 3.0, ``fp32``: ``pt``, ``pb`` and ``tf`` (``tflite`` and ``litert``)
       against ``onnx``
     - 0.00004
   * - BirdNET 3.0, ``onnx``: ``fp16`` against ``fp32``
     - 0.0073
   * - BirdNET 3.0, ``tf`` ``fp16`` with LiteRT against ``onnx`` ``fp32``
     - 0.013
   * - BirdNET 3.0, ``onnx``: ``half_precision=True`` against the default
     - 0.00024
   * - BirdNET 2.4, ``fp32``: ``pb`` against ``tf``
     - 0.00008
   * - BirdNET 2.4, ``tf`` with LiteRT: ``fp16`` against ``fp32``
     - 0.017
   * - BirdNET 2.4, ``tf`` with LiteRT: ``int8`` against ``fp32``
     - 0.24

The runtimes were ONNX Runtime 1.27.0, PyTorch 2.13.0, TensorFlow 2.21.0 and LiteRT
(ai-edge-litert) 2.1.6, with Python 3.13. The embeddings of the BirdNET 3.0 ``onnx``
``fp16`` file differed from those of the ``fp32`` file by up to 0.018, with a cosine
similarity of at least 0.999 in every segment. On BirdNET 2.4, the two libraries of the
``tf`` backend gave identical scores. On a GPU, scores differ from the CPU's too
(:ref:`gpus-scores`).

On the same machine and runtimes, the scores of the geo models differed by at most
these values, over all classes of ten predictions at eight places, nine for one week
and one for the whole year:

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Compared
     - Largest difference
   * - Geo 3.0, ``fp32``: ``pt`` and ``pb`` against ``onnx``
     - 0.0000013
   * - Geo 3.0, ``onnx``: ``fp16`` against ``fp32``
     - 0.039
   * - Geo 2.4: ``pb`` against ``tf``
     - 0.0000005

With the default ``min_confidence`` of 0.03, the ``fp16`` and the ``fp32`` file
disagreed 7 times on whether to keep a class, in ten predictions in which the ``fp32``
file kept 4,428 classes; the other pairs kept the same classes. On geo 2.4, the two
libraries of ``tf`` gave identical scores. The geo 3.0 model on ``tf`` was not
compared: it needs TensorFlow 2.18 or 2.19 (:ref:`support-matrix-geo-3-0-tf`).
