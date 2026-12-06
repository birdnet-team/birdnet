Known limitations
=================

Open problems of this version and platform limits, each with a way around it. Limits by
design are on :doc:`/reference/support-matrix`.

.. _known-limitations-platforms:

Platforms and versions
----------------------

:ref:`support-matrix-platforms` says what runs on Python 3.15, on an Intel Mac and
with which TensorFlow. Two kinds of systems are not tested:

* **Windows on ARM64.**
* **Other Linux systems**, such as musl-based ones or other architectures. ONNX Runtime
  and LiteRT publish no source distribution: where they have no wheel, pip stops with
  an error or installs an older birdnet. libsndfile has to come from the system
  (:ref:`installation-libsndfile`).

.. _known-limitations-repro-extra:

The ``repro`` extra is out of date
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``birdnet[repro]`` pins most dependencies for Python 3.12 on the CPU, but nothing
enforces these conditions, and the geo 3.0 ``tf`` backend refuses the TensorFlow it
pins. Record your own versions, for example with ``pip freeze``
(:issue:`88`).

.. _known-limitations-runs:

Runs that fail
--------------

.. _known-limitations-undecodable:

A file that cannot be decoded fails the whole run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A file whose audio cannot be decoded, such as a FLAC file with damaged frames, fails
the run with an error that does not name the file; only a file whose header cannot be
read is skipped (:ref:`errors-unreadable-files`). Find such files before a long run and
set them aside (:ref:`large-datasets-unreadable`):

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

.. _known-limitations-short-segments:

Short segments fail BirdNET 3.0 runs or crash a worker
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``segment_size_s`` of the official BirdNET 3.0 files has no lower limit, so a length the
model cannot process fails the run: 0.01 s on ``tf``, ``pt`` and ``onnx``, and on ``tf``
0.1 s and 0.2 s crash the worker with exit code -11. Use ``onnx`` or ``pt``, which
analyze 0.1 s segments, or 0.3 s or longer on ``tf``.

.. _known-limitations-small-top-k:

The default ``top_k`` fails for small classifiers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``top_k`` defaults to 5 and must be at most the number of classes, so the analysis
methods of a custom classifier with one to four classes raise :exc:`ValueError`. Pass
``top_k=None`` or a smaller value.

.. _known-limitations-repeated-label:

A repeated label breaks a custom classifier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A repeated line in a label file counts once, so :func:`~birdnet.load_custom` raises
:exc:`ValueError`. With ``check_validity=False`` the model loads, but no label is
shifted silently: the first run fails, or ``to_csv`` raises :exc:`IndexError`. Give
every class a label of its own.

.. _known-limitations-max-n-files:

``run_arrays`` does not check ``max_n_files``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``run_arrays`` sizes the index of its inputs from ``max_n_files`` without checking the
count, so with NumPy 2 more arrays than that index holds fail the run with an
:exc:`OverflowError`. Pass at most ``max_n_files`` arrays to each call.

.. _known-limitations-sessions:

Sessions and processes
----------------------

.. _known-limitations-session-reuse:

A session reused in the same block can wait forever
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After a failed or cancelled run, or
:meth:`~birdnet.AcousticSessionBase.cancel` or :meth:`~birdnet.AcousticSessionBase.end`,
another run in the same ``with`` block can raise, return a result or wait forever.
Leave the block and enter the session again (:ref:`errors-session-state`).

.. _known-limitations-callback-exit:

A run hangs when ``on_file_complete`` raises ``SystemExit``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An exception from ``on_file_complete`` that is not an :exc:`Exception`, such as
:exc:`SystemExit`, makes the run wait until another thread cancels its session;
``predict`` and ``encode`` wait forever (:ref:`per-file-results-errors`). Catch
:exc:`BaseException` in the callback and raise a :exc:`RuntimeError` from it.

.. _known-limitations-pyarrow-callback:

Arrow or Parquet exports in ``on_file_complete`` can crash the process
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When pyarrow is first imported on the callback's thread, a later session's callback
that exports to Arrow or Parquet can end your process with a segmentation fault,
losing every unsaved result. Import pyarrow on the main thread first, as
:ref:`the large-dataset script <large-datasets-script>` does.

.. _known-limitations-sigint-alone:

``SIGINT`` to your process alone does not cancel the run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``SIGINT`` to your process alone, as from ``kill -INT``, makes ``run`` raise
:exc:`KeyboardInterrupt` while the producer and the workers go on, and leaving the
session waits for them up to about 25 s. Send ``SIGINT`` to the whole process group, as
:kbd:`Ctrl+C` does, or call :meth:`~birdnet.AcousticSessionBase.cancel` from a signal
handler (:ref:`processes-interrupt-handler`).

.. _known-limitations-default-workers:

The default worker count can overload a shared machine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``n_workers=None``, the worker count takes every physical core of the machine,
whatever CPU affinity or quota the process has, and fits only the available memory or a
cgroup memory limit. The threads of a CPU worker on ``onnx``, ``pt`` and ``pb`` are
counted from the physical cores too. Set ``n_workers`` (:ref:`performance-n-workers`);
for the threads, request whole nodes or use the ``tf`` backend (:ref:`clusters-size`).

.. _known-limitations-linux-fork:

On Linux with Python 3.11 and 3.12, later sessions use ``fork``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first process birdnet starts with ``spawn`` fixes the global start method to
``fork``, so every later session in the same process uses ``fork``, and a script
without the main guard goes undetected. Set ``BIRDNET_START_METHOD=spawn``, or call
``multiprocessing.set_start_method("spawn")`` at the start of your program
(:ref:`processes-start-method`).

.. _known-limitations-fork-entry:

A session that fails to open under ``fork`` leaves processes behind
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Under ``fork``, a session on the ``tf`` backend with one device for all workers loads
the model in your process. When that fails, its producers, threads and shared memory
remain until your process ends. Keep the default, ``spawn``, or end the process.

.. _known-limitations-results:

Results that are wrong without an error
---------------------------------------

.. _known-limitations-hop-float16:

Start times computed from ``hop_duration_s`` can be rounded or infinite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With the default segment settings,
:attr:`~birdnet.AcousticPredictionResultBase.hop_duration_s` is a NumPy ``float16``
(:ref:`result-formats-times`), and with NumPy 2 so is ``j * hop_duration_s`` for a
Python ``int`` ``j``: it is rounded above 2,048 s and ``inf`` from 65,499 s on, or from
66 s on in milliseconds. Write ``j * float(result.hop_duration_s)``.

.. _known-limitations-channels-first:

A channels-first array is read as a few samples
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first axis of an audio array is always time, so a ``(channels, samples)`` array is
analyzed as ``channels`` samples. Pass ``audio.T`` (:ref:`audio-arrays-layout`).

.. _known-limitations-raw-suffix:

Files with the suffix ``.raw`` are never analyzed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

birdnet accepts ``.raw`` files, but raw audio has no header with its sample rate, so
each one is skipped as unprocessable. Convert it to WAV, or read it with
``soundfile.read`` and pass the samples to ``predict_arrays``.

.. _known-limitations-nan-silence:

Older BirdNET 3.0 exports can return NaN for silence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Raven export built from a BirdNET 3.0 release before 3.0.1 can return NaN scores for
digital silence. Analyze an array of zeros with ``default_confidence_threshold=None``
and test ``species_probs`` with ``numpy.isnan``.

.. _known-limitations-geo:

Geo model
---------

.. _known-limitations-geo-species:

The geo 3.0 species stop an acoustic 3.0 analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geo model, which predicts the species expected at a location and week, has classes
that BirdNET 3.0 lacks and names some species differently, so its
:meth:`~birdnet.GeoPredictionResult.to_set` as ``custom_species_list`` of BirdNET 3.0
raises :exc:`ValueError`. Keep the labels the acoustic model has, matched by scientific
name (:ref:`location-filter-3-0`).

.. _known-limitations-geo-regional-languages:

Regional languages of the geo 3.0 model carry many English names
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``lang`` set to ``pt_pt``, ``es_ec``, ``es_es`` or ``es_mx``, 1,118 to 1,852 of the
14,082 geo 3.0 labels carry the English name of a class that ``pt`` or ``es`` names
(:ref:`species-lists-fallbacks`). Load the geo model with ``lang="pt"`` or
``lang="es"``, or match labels by scientific name (:ref:`species-lists-match`).

.. _known-limitations-empty-species-set:

An empty species set lifts the filter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``to_set()`` returns an empty set when no class reaches ``min_confidence``, and an empty
``custom_species_list`` keeps every class, as ``None`` does. Check the set first
(:ref:`species-lists-filter`).

.. _known-limitations-geo-pb-cuda:

A geo model on ``pb`` hides CUDA GPUs from later analyses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On ``pb`` a geo model sets ``CUDA_VISIBLE_DEVICES`` in your process and leaves it set
(:ref:`environment-set`). After a geo prediction on the CPU, acoustic workers on
``onnx`` or ``pt`` see no CUDA GPU, and a geo prediction on a GPU in the same process
finds none. Run the geo model on ``onnx`` or ``pt``, restore ``CUDA_VISIBLE_DEVICES``
in :data:`os.environ` before the acoustic session, or use a new process.

.. _known-limitations-install:

Cache and logs
--------------

.. _known-limitations-shared-cache:

A shared cache needs to be filled first
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Processes that start together on an empty shared cache can download a file twice
(:ref:`cache-locks`), and on Linux and macOS the 3.0 model and label files are readable
by their owner only. Fill the cache from one account, then give the others read access
(:ref:`model-cache-share`).

.. _known-limitations-session-logs:

Session logs collect in the temporary folder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each acoustic session writes two log files and deletes neither
(:ref:`pipeline-session-logs`). Delete old ``birdnet_session_*.log`` files while no
session is open (:ref:`logging-clean-up`), and copy the log of a failed run before you
enter its session again, which overwrites it.

.. _known-limitations-numeric:

Numeric differences
-------------------

The backends and precisions of one model give different scores, so choose thresholds
with the ones you run; a GPU differs too (:ref:`gpus-scores`). Largest differences on
the CPU, over the example recording and, for the geo models, ten predictions:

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
   * - Geo 3.0, ``fp32``: ``pt`` and ``pb`` against ``onnx``
     - 0.0000013
   * - Geo 3.0, ``onnx``: ``fp16`` against ``fp32``
     - 0.039
   * - Geo 2.4: ``pb`` against ``tf``
     - 0.0000005

The embeddings of the BirdNET 3.0 ``onnx`` ``fp16`` file differed from ``fp32`` by up
to 0.018, with a cosine similarity of at least 0.999.
