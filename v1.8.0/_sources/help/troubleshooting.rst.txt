Troubleshooting
===============

Search this page for a distinctive part of your message; … stands for a part that
differs from case to case. Questions without an error are on :doc:`/help/faq`.

.. _troubleshooting-read:

How errors look
---------------

A failed acoustic analysis raises :exc:`RuntimeError` whose message has two parts: what
failed, then :errmsg:`Analysis was cancelled. Please check the logs: …` and the path of
the session log. Look up the first part. After :errmsg:`Pipeline process '…' failed: …`
comes the exception of the process that raised; look that up too
(:ref:`errors-failed-run`).

.. _troubleshooting-install:
.. _troubleshooting-older-code:

Installing and upgrading
------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`OSError`
     - soundfile's message at ``import birdnet``, on Linux
       :extmsg:`cannot load library 'libsndfile.so'`
     - soundfile finds no libsndfile.
     - Install it (:ref:`installation-libsndfile`).
   * - :exc:`AssertionError`
     - no message, at ``import birdnet``
     - On Windows, neither ``BIRDNET_APP_DATA`` nor ``APPDATA`` is set.
     - Set ``BIRDNET_APP_DATA`` (:ref:`cache-location`).
   * - :exc:`AttributeError`
     - :extmsg:`module 'birdnet' has no attribute 'load'`
     - An old release, which pip installs on a Python older than 3.11.
     - Use Python 3.11 or newer (:ref:`installation-check`).
   * - :exc:`ImportError`, :exc:`AttributeError`
     - :extmsg:`cannot import name '…' from 'birdnet.…'`,
       :extmsg:`No module named 'birdnet.…'`
     - A name outside ``birdnet.__all__``, which a release can move.
     - Import public names from ``birdnet`` (:ref:`upgrading-public-names`).
   * - :exc:`ValueError`
     - :errmsg:`requires TensorFlow, which is not installed.`
     - The ``pb`` backend, Perch v2, or the ``tf`` backend or
       :func:`~birdnet.inspect_custom_tflite` with the default library.
     - Install ``birdnet[tf]``, or pass ``library="litert"`` or use what the message
       names (:ref:`installation-extras`).
   * - :exc:`ValueError`
     - :errmsg:`Parameter 'backend': Backend '…' is not available.`,
       :errmsg:`onnxruntime is not installed`,
       :errmsg:`requires ai-edge-litert, which is not installed`,
       :errmsg:`had no wheels for … when this birdnet version was released`
     - The runtime of the backend is missing, or has no wheels for your Python or
       platform.
     - Install it, or use what the message names (:ref:`support-matrix-platforms`).
   * - :exc:`ValueError`
     - :errmsg:`holds only part of ONNX Runtime`,
       :errmsg:`recorded as installed, but the folder 'onnxruntime' is missing`
     - Uninstalling one of two ONNX Runtime builds deleted files of both.
     - Run the command the message ends with (:ref:`gpus-install-onnx`).

.. _troubleshooting-loading:

Loading models
--------------

Arguments are compared as written: ``"cpu"`` is not ``"CPU"``, ``3.0`` not ``"3.0"``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`Unknown model type: …`, :errmsg:`Unknown model backend: …`,
       :errmsg:`Unsupported backend '…' for … model v…`,
       :errmsg:`Unsupported model precision`,
       :errmsg:`Language '…' is not supported by model v…`,
       :errmsg:`Unsupported TensorFlow library: …`, :errmsg:`Unknown device: …`
     - A value the model does not offer, such as ``onnx`` for 2.4 or a language code
       of the other version.
     - Pass one the message lists (:ref:`support-matrix-official-limits`).
   * - :exc:`ValueError`
     - :errmsg:`Unsupported model version: …. Available versions are: …`
     - A version the model lacks, or a number instead of a string.
     - Pass a string, such as ``"3.0"``.
   * - :exc:`ValueError`
     - :errmsg:`Unexpected keyword arguments: ….`
     - An argument this combination does not take, such as ``device`` for
       :func:`~birdnet.load`.
     - Remove it (:ref:`support-matrix-official-limits`).
   * - :exc:`TypeError`
     - :extmsg:`load() missing 3 required positional arguments`,
       :extmsg:`load() takes 3 positional arguments but 4 were given`
     - The first arguments of ``load`` and ``load_custom`` are positional-only, the
       others keyword-only.
     - Call ``load("acoustic", "3.0", "onnx", precision="fp16")``
       (:doc:`/reference/api/loading`).
   * - :exc:`RuntimeError`
     - :errmsg:`The geo model v3.0 TF backend requires TensorFlow`,
       :errmsg:`The geo model v3.0 TF backend is not supported with ai_edge_litert.`
     - The geo 3.0 model on ``tf`` runs on TensorFlow 2.18 and 2.19 only, not on
       LiteRT.
     - Use ``pb``, ``onnx`` or ``pt`` (:ref:`support-matrix-geo-3-0-tf`).
   * - :exc:`OSError`, :exc:`RuntimeError`
     - :errmsg:`The Perch v2 model is not supported on Intel macOS systems.`,
       :errmsg:`The Perch v2 model requires TensorFlow >= 2.20`
     - Perch v2 on an Intel Mac, or with an older TensorFlow.
     - Use another machine, or TensorFlow 2.20 or newer (:ref:`perch-requirements`).

.. _troubleshooting-custom:

Custom models
^^^^^^^^^^^^^

:func:`~birdnet.load_custom` and :func:`~birdnet.inspect_custom_tflite` raise
:exc:`ValueError`; the error of the process that opens the model follows the colon.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`Path '…' does not exist!`,
       :errmsg:`Species list file '…' does not exist!`,
       :errmsg:`is not a valid … model file!`,
       :errmsg:`does not contain valid protobuf model files!`
     - Nothing at the path, shown made absolute, or a path that does not fit the
       backend: ``pb`` takes the folder of ``saved_model.pb``.
     - Fix the path or the backend.
   * - :exc:`ValueError`
     - :errmsg:`is not a Raven label file: expected rows of an id and a label.`
     - A row of a ``label_names.csv`` is not an id and a label.
     - Fix the row (:ref:`species-lists-raven`).
   * - :exc:`ValueError`
     - :errmsg:`outputs, but species list '…' has … species!`
     - The labels file has another number of distinct lines than the model outputs.
     - Use the export's labels file (:ref:`custom-classifiers-labels`).
   * - :exc:`ValueError`
     - :errmsg:`classifier, but version '…' was requested.`
     - A TFLite classifier of the other base version.
     - Pass the version it names, or ``version="auto"``.
   * - :exc:`ValueError`
     - :errmsg:`Failed to inspect custom TFLite model '…': …`
     - Not a BirdNET classifier, such as a detached classifier head.
     - Pass the classifier that takes audio (:doc:`/guides/custom-classifiers`).
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model: …`, such as
       :errmsg:`has no '…' signature (available: …).`
     - The runtime cannot open the model; ``is_raven`` defaults to ``True`` for 2.4
       and ``False`` for 3.0.
     - Pass ``is_raven`` as the message says.
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model due to timeout.`,
       :errmsg:`Failed to inspect model due to timeout.`
     - Opening the model took longer than
       :bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s.
     - Check the file, or pass ``check_validity=False``.
   * - :exc:`ValueError`
     - :errmsg:`The subprocess exited with code … before reporting.` with
       :errmsg:`If this is a script: …`
     - The main guard is missing.
     - Put the call under ``if __name__ == "__main__":``
       (:ref:`processes-main-guard`).

.. _troubleshooting-downloads:

Downloads and the cache
-----------------------

``DownloadError`` subclasses :exc:`ValueError` and is not public
(:ref:`loading-download-errors`).

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - ``DownloadError``
     - :errmsg:`Not downloading … to …: …=… disables all downloads.`
     - ``BIRDNET_OFFLINE`` is set, and a file is missing.
     - Download while online, or copy a cache (:ref:`model-cache-offline`).
   * - ``DownloadError``, :exc:`OSError`
     - :errmsg:`Failed to download the file. Status code: …`, or an exception of
       ``requests`` after :errmsg:`Download of … failed (attempt …/…)`
     - The server or the network failed on every attempt.
     - Try again later, or check the proxy and firewall (:ref:`model-cache-firewall`).
   * - :exc:`TimeoutError`
     - :errmsg:`Timed out while waiting for …. Another process is holding …`
     - Another process holds the lock (:ref:`cache-locks`).
     - Wait, or remove the folder it names if no process runs.
   * - :exc:`RuntimeError`
     - :errmsg:`does not match its expected checksum`
     - The download differs from the pinned file and was deleted.
     - Try again; if it persists, the published file has changed.
   * - :exc:`RuntimeError`
     - :errmsg:`lines, but the model outputs … classes.`,
       :errmsg:`does not start with the header`,
       :errmsg:`label files could not be generated from verified inputs.`
     - A label file in the cache is damaged.
     - Delete the folder the message names (:ref:`cache-label-check`).
   * - :exc:`RuntimeError`
     - :errmsg:`and so names … of the model's … classes.`
     - A label file repeats a line that cannot be repaired.
     - Report it (:doc:`/help/report-a-problem`).
   * - warning
     - :errmsg:`the English label '…' is used there.`
     - A label file names one species twice.
     - Nothing (:ref:`species-lists-fallbacks`).

.. _troubleshooting-session:

Creating a session
------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`species '…' is not available in the model`
     - A label not in the model's ``species_list`` character for character, such as
       another language, a scientific name alone, a trailing space or a label of the
       geo 3.0 model.
     - Take labels from ``species_list`` (:ref:`species-lists-filter`).
   * - :exc:`ValueError`
     - :errmsg:`Failed to read species list from '…'.`,
       :errmsg:`Species list '…' is empty!`
     - A labels file that is missing, not UTF-8 or empty; a string as
       ``custom_species_list`` is always read as a path.
     - Pass labels in a list, or a UTF-8 file (:ref:`species-lists-files`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`top k must be an integer`, :errmsg:`top k must be in the range [1, …]`
     - ``top_k`` above the number of classes, as the default 5 is for small custom
       classifiers.
     - Pass a smaller ``int``, or ``None`` (:ref:`custom-classifiers-limits`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`n_workers must be`, :errmsg:`n_producers must be`,
       :errmsg:`batch size must be`, :errmsg:`segment_size_s must be`,
       :errmsg:`overlap duration must be`, :errmsg:`speed must be`,
       :errmsg:`sigmoid sensitivity must be`, :errmsg:`bandpass frequencies must be`,
       :errmsg:`max_audio_duration_min must be`, :errmsg:`max_n_files must be`,
       :errmsg:`confidence threshold must be`, :errmsg:`custom species list must`,
       :errmsg:`half_precision must be`, :errmsg:`on_file_complete must be callable`,
       :errmsg:`keep_result must be a bool`
     - An argument of the wrong type, or outside the range the message names.
     - Pass a value of that type in that range (:ref:`acoustic-models-parameters`).
   * - :exc:`ValueError`
     - :errmsg:`keep_result=False needs on_file_complete`
     - ``keep_result=False`` without a callback that receives the results.
     - Pass ``on_file_complete``, or keep the result
       (:ref:`per-file-results-only`).
   * - :exc:`ValueError`
     - :errmsg:`is not supported by the '…' backend of this model`
     - ``segment_size_s`` other than 3 s on BirdNET 3.0 ``pb`` or a fixed-input TFLite
       classifier, or ``batch_size`` above 1 on 3.0 ``tf`` or ``pb``.
     - Use 3 s and ``batch_size=1``, or ``onnx`` or ``pt``
       (:ref:`support-matrix-official-limits`).
   * - :exc:`TypeError`
     - :extmsg:`got an unexpected keyword argument 'segment_size_s'`
     - BirdNET 2.4 and Perch v2 have a fixed segment length.
     - Leave it out.
   * - :exc:`ValueError`
     - :errmsg:`apply_sigmoid and apply_softmax cannot both be True`,
       :errmsg:`apply_softmax is not supported for …`
     - ``apply_softmax=True`` with ``apply_sigmoid=True``, the default of BirdNET 2.4,
       or with a model that applies the sigmoid itself, such as BirdNET 3.0.
     - Pass ``apply_sigmoid=False``, or no softmax (:ref:`scores-per-model`).
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`device must contain 'CPU' or 'GPU'`,
       :errmsg:`length of device list (…) must match number of workers (…)`
     - A name such as ``"cuda:0"``, or a list with another length than ``n_workers``.
     - Pass ``"CPU"``, ``"GPU"``, ``"GPU:1"`` or one per worker
       (:ref:`backends-device`).
   * - :exc:`ValueError`
     - :errmsg:`its TFLite interpreter runs on the CPU only`
     - A device other than ``"CPU"`` on the ``tf`` backend, also of a geo model.
     - Use another backend on a GPU (:doc:`/deployment/gpus`).
   * - :exc:`ValueError`
     - :errmsg:`is not supported on this platform. Available methods: …`
     - ``BIRDNET_START_METHOD`` names a method the platform lacks.
     - Set one it lists (:ref:`environment-start-method`).
   * - :exc:`ValueError`
     - :errmsg:`show stats must be one of 'minimal', 'progress' or 'benchmark'`,
       :errmsg:`Progress callback can only be used when 'show_stats' is set to`
     - Another ``show_stats``, or ``progress_callback`` without ``"progress"`` or
       ``"benchmark"``.
     - Set ``show_stats`` (:ref:`progress-turn-on`).
   * - :exc:`ValueError`
     - :errmsg:`loaded backend does not support embeddings`
     - ``encode`` with a model without embeddings.
     - See :doc:`/reference/support-matrix`.
   * - :exc:`AssertionError`
     - no message
     - The model file was moved or deleted after loading.
     - Load the model again.

.. versionchanged:: 1.7.0
   A ``segment_size_s`` of 0 or less raised an :exc:`AssertionError` without a message
   before.

.. _troubleshooting-run:
.. _troubleshooting-session-state:

Running an analysis
-------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`Input path '…' was not found.`
     - Nothing at the path, relative to the working directory.
     - Fix the path.
   * - :exc:`ValueError`
     - :errmsg:`is not a supported audio format!`,
       :errmsg:`No valid audio files were found in the provided input paths.`
     - A suffix such as ``.m4a``, or a folder without supported files.
     - Convert the files (:ref:`analyze-recordings-formats`).
   * - :exc:`ValueError`
     - :errmsg:`Unsupported input type: …`,
       :errmsg:`Input audio tuple must have exactly two elements`,
       :errmsg:`must be an integer sample rate, got ….`
     - Not a path, an array without its sample rate, a tuple of tuples, or a
       ``numpy.int64`` sample rate.
     - Pass a list of ``(array, int(sample_rate))`` (:ref:`audio-arrays-pass`).
   * - :exc:`RuntimeError`
     - :errmsg:`Number of input files (…) exceeds the maximum allowed (…).`
     - More files than ``max_n_files``, 65,536 by default.
     - Raise ``max_n_files``, or run per batch.
   * - :exc:`RuntimeError`
     - :errmsg:`This session is not open`, :errmsg:`This session is already open`,
       :errmsg:`Pipeline is not initialized.`
     - ``run``, ``cancel`` or ``end`` outside the ``with`` block, or a nested ``with``.
     - Use the session inside one ``with`` block (:ref:`errors-session-state`).
   * - :exc:`RuntimeError`
     - :errmsg:`has already shut down, so this session can no longer run.`
     - A run after a cancel, an end or a failed run in the same block; on a first
       run, a process failed as it started.
     - Enter the session again (:ref:`sessions-recover`).
   * - :exc:`FileNotFoundError`
     - :extmsg:`No such file or directory: '…/birdnet_session_….log'`
     - On Linux and macOS, the session log was removed while the session was open.
     - Create a new session (:ref:`logging-clean-up`).

.. versionchanged:: 1.7.0
   Running outside the ``with`` block or nesting it, also on a geo session, and a geo
   model on ``tf`` with a device other than ``"CPU"``, raised an :exc:`AssertionError`
   without a message before.

.. _troubleshooting-failed-run:

Failed runs
^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`RuntimeError`
     - :errmsg:`Analysis was cancelled. Please check the logs: …` alone
     - Your code cancelled, or a failure left no cause.
     - Read the session log.
   * - :exc:`RuntimeError`
     - :errmsg:`exited unexpectedly with exit code 1` with
       :errmsg:`If this is a script: …`
     - A script without the main guard, or read from standard input.
     - Put the calls under ``if __name__ == "__main__":`` in a script file
       (:ref:`processes-main-guard`).
   * - :exc:`RuntimeError`
     - the same with another code, such as -9
     - A process was killed, such as for memory, or crashed.
     - Lower ``n_workers`` or ``batch_size`` (:ref:`errors-process-died`,
       :ref:`clusters-stopped-job`, :ref:`segments-length`).
   * - :exc:`RuntimeError`
     - :errmsg:`WinError 1455 means the page file is too small for this run`
     - Windows reached its commit limit.
     - Enlarge the page file, or lower ``n_workers``.
   * - :exc:`RuntimeError`
     - :errmsg:`end-of-work sentinels never arrived within`,
       :errmsg:`with its last progress update unsent`,
       :errmsg:`The run was cancelled while collecting …`,
       :errmsg:`Only … of … … arrived within …`
     - A process died on its way out, or a failed run left the session broken.
     - Read the session log, and act as for a killed process.
   * - :exc:`RuntimeError`
     - :errmsg:`Results are missing: … segments went to the workers, but results for
       only … came back.`
     - A bug in birdnet: the run got fewer results than it sent segments.
     - Report it with the session log (:doc:`/help/report-a-problem`).
   * - :exc:`RuntimeError`
     - :errmsg:`2-D audio data must have more than one channel`,
       :errmsg:`Audio data must be 1-D or 2-D`
     - An array of shape ``(n, 1)``, or with three dimensions or more.
     - Pass ``(samples,)`` or ``(samples, channels)`` (:ref:`audio-arrays-layout`).
   * - :exc:`RuntimeError`
     - :extmsg:`soundfile.LibsndfileError`, such as
       :extmsg:`Error : flac decoder lost sync.`
     - A file that cannot be decoded; the message does not name it.
     - Find it before the run (:ref:`errors-unreadable-files`).
   * - :exc:`RuntimeError`
     - :errmsg:`which exceeds the maximum supported amount of segments`,
       :extmsg:`OverflowError: Python integer … out of bounds for …`,
       :errmsg:`parameter speed must be <= …`
     - An input longer than ``max_audio_duration_min`` allows, more arrays than
       ``max_n_files`` allows, or a ``speed`` above the length of a very short input.
     - Raise the limit or lower ``speed`` (:ref:`sessions-max-n-files`).
   * - :exc:`RuntimeError`
     - :errmsg:`Error during backend initialization: …`
     - Under ``fork``, on ``tf``, the model failed to load in your process.
     - Read the reason (:ref:`errors-first-run`).
   * - :exc:`RuntimeError`
     - the class name and message of an exception
     - ``progress_callback`` or ``on_file_complete`` raised it.
     - Fix the callback (:ref:`errors-failed-run`).

.. versionchanged:: 1.7.0
   A run whose results come back incomplete fails. Before, it could return a result
   with segments missing.

After a process was killed, a log handler of your own can show
:errmsg:`A queue reader is still blocked` or :errmsg:`The log writer is still blocked`
when the session is left (:ref:`pipeline-limits`).

.. _troubleshooting-gpus:

GPUs
----

An acoustic worker's error reaches you at the first run, after
:errmsg:`Pipeline process '…' failed: …` (:ref:`gpus-errors`).

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`No GPU found! Please check your TensorFlow installation`
     - ``pb``: TensorFlow lists no GPU or none with that index, also after a geo model
       on ``pb`` on the CPU.
     - Install the CUDA build (:ref:`gpus-install-pb`), fix the index, or use a new
       process (:ref:`geo-backends`).
   * - :exc:`ValueError`
     - :errmsg:`No GPU found! Please check your PyTorch installation`,
       :errmsg:`is out of range for … available CUDA device(s).`
     - ``pt``: no CUDA build, or no GPU with that index.
     - Install a CUDA build (:ref:`gpus-install-pt`), or fix the index.
   * - :exc:`ValueError`
     - :errmsg:`No ONNX Runtime GPU execution provider found`
     - ``onnx``: a build without a GPU provider.
     - Install a GPU build (:ref:`gpus-install-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`but could not create it`,
       :errmsg:`Failed to load model '…' using 'onnxruntime'.`
     - ``onnx``: CUDA or cuDNN libraries are missing, or no GPU has that index.
     - Install the libraries, or fix the index (:ref:`backends-onnx`).
   * - :exc:`RuntimeError`
     - :errmsg:`while TensorFlow's oneDNN optimizations are on`
     - ``pb``: an operation without a GPU kernel.
     - Set ``TF_ENABLE_ONEDNN_OPTS=0`` before TensorFlow is imported, or use the CPU
       (:ref:`gpus-onednn`).
   * - the runtime's own
     - an out-of-memory error
     - The workers need more memory than the GPU has.
     - Lower ``batch_size``, or run fewer workers on it (:ref:`gpus-workers`).

.. _troubleshooting-mac-gpu:

A Mac's GPU
^^^^^^^^^^^

.. versionadded:: 1.7.0
   ``device="GPU"`` on a Mac with Apple silicon runs the official acoustic 3.0 model
   through CoreML.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`through CoreML, on Apple silicon only.`,
       :errmsg:`a Mac has one GPU`, :errmsg:`in 'fp32' only.`,
       :errmsg:`with segments of … s only.`, :errmsg:`needs the 'spawn' start method`,
       :errmsg:`the installed ONNX Runtime … has no`,
       :errmsg:`does not run on a Mac's GPU.`,
       :errmsg:`No GPU found! TensorFlow lists none on this Mac.`,
       :errmsg:`No ONNX Runtime GPU execution provider for this model.`
     - A setup CoreML does not run (:ref:`mac-gpu-requirements`).
     - Change what the message names, or use ``device="CPU"``.
   * - :exc:`RuntimeError`
     - :errmsg:`for CoreML failed: …`, :errmsg:`MiB of free disk space`,
       :errmsg:`does not start with CoreML`, :errmsg:`with CoreML took more than … s.`,
       :errmsg:`CoreML runs no step of ….`, :errmsg:`is tried again after …`
     - The model could not be prepared or started for CoreML.
     - Read the reason, or use ``device="CPU"`` (:ref:`mac-gpu-failures`).

.. _troubleshooting-geo:

Geo model
---------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`Value for 'latitude' is invalid!`,
       :errmsg:`Value for 'longitude' is invalid!`,
       :errmsg:`Value for 'week' is invalid!`,
       :errmsg:`Value for 'min_confidence' is invalid!`,
       :errmsg:`Value for 'year_round_aggregation' is invalid!`,
       :errmsg:`latitude must be a float`, or Python's
       :extmsg:`'<=' not supported between instances of 'int' and 'str'`
     - Not a number, or outside the range the message names, such as a week of a
       52-week calendar.
     - Pass a value in that range (:ref:`faq-weeks`, :ref:`api-geo-check-order`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`device must be a string`,
       :errmsg:`device name must contain 'CPU' or 'GPU'`
     - A device list, or a name such as ``"cuda"``.
     - Pass one name (:ref:`backends-device-geo-perch`).

.. _troubleshooting-results:
.. _troubleshooting-cli:

Results and exports
-------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`Output path must have a .csv suffix`, also ``.parquet``, ``.npz`` and
       ``.txt``
     - The file name lacks the format's suffix in lowercase.
     - Use that suffix (:ref:`result-formats-exports`).
   * - :exc:`FileNotFoundError`
     - :extmsg:`[Errno 2] No such file or directory: '…'`
     - The output folder does not exist.
     - Create it first.
   * - :exc:`ValueError`
     - :errmsg:`sort_by must be either None, 'species' or 'confidences'`
     - Another ``sort_by`` for a geo export.
     - Pass one of the three (:ref:`result-formats-geo`).
   * - :exc:`ValueError` (pyarrow's ``ArrowInvalid``)
     - :extmsg:`doesn't support setting a compression level.`
     - ``compression_level`` with ``compression="none"`` or ``"snappy"``.
     - Leave it out (:ref:`result-formats-parquet`).
   * - :exc:`ValueError`
     - :extmsg:`The truth value of an array with more than one element is ambiguous`
     - ``unprocessable_inputs`` used as a condition.
     - Test its ``len`` (:ref:`api-results-kinds`).

The messages of ``birdnet-benchmark`` are on :ref:`cli-option-errors` and
:ref:`cli-run-errors`.

.. _troubleshooting-wrong-results:

Results that look wrong
-----------------------

These raise no error. ``species_probs`` and ``confidence`` hold scores, not
probabilities (:doc:`/guides/scores`).

* **The first slot of** ``species_ids`` **is not the best class.** The slots come in no
  order; sort by score (:ref:`result-formats-rows`).
* **Perch v2 returns values below 0 or above 1.** They are logits by default
  (:ref:`faq-perch-threshold`).
* **A copy of the official 2.4 SavedModel returns values below 0 or above 1.**
  :func:`~birdnet.load_custom` reads it as a Raven export unless ``is_raven=False``
  (:ref:`custom-classifiers-official-files`).
* **An array gives almost no detections.** It is channels-first
  (:ref:`audio-arrays-layout`).
* **A file has no detections, and nothing failed.** Its header could not be read: the
  session log holds :errmsg:`Could not read audio file #… '…': …. Skipped file.` and
  :errmsg:`Skipping file.`, and the
  result lists it in :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`
  (:ref:`errors-unreadable-files`).
* **A species filter keeps every class.** The list is empty
  (:ref:`species-lists-filter`).
* **No birdnet messages below WARNING appear.** Add a handler to
  :func:`~birdnet.get_package_logger` (:doc:`/apps/logging`).
