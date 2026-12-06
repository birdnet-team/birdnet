Troubleshooting
===============

This page lists the error messages you can meet with birdnet, grouped by when they
occur, each with its exception class, its cause and what to do. Search it for a
distinctive part of your message; a part shown as … differs from case to case. Errors of
Python, pip and the libraries birdnet uses are listed under the phase in which they
occur, and the last section covers results that look wrong without any error. Questions
that come without an error message are answered on :doc:`/help/faq`.

.. contents:: On this page
   :local:
   :depth: 1

.. _troubleshooting-read:

How errors look
---------------

A failed acoustic analysis raises :exc:`RuntimeError` whose message usually has two
parts, separated by a blank line: what failed, then
:errmsg:`Analysis was cancelled. Please check the logs: …` and the path of the session
log (:ref:`pipeline-session-logs`). Look up the first part on this page. Where it reads
:errmsg:`Pipeline process '…' failed: …`, a process of the analysis raised, and the type
and message of its exception follow; look those up too. The process name, such as
``2b541-Producer-0``, says which process failed (:ref:`pipeline-names`).

:ref:`Error handling <errors-failed-run>` explains the shapes of a failed run and
:ref:`the exception types of each phase <errors-phases>`, and
:ref:`Logging <logging-session-logs>` how to read the session log.

.. _troubleshooting-install:

Installing and importing
------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - zsh error
     - :extmsg:`no matches found: birdnet[tf]`
     - zsh, the default shell of macOS, reads the brackets of an extra as a file
       pattern.
     - Quote the requirement: ``pip install "birdnet[tf]"``
       (:ref:`installation-extras`).
   * - pip error
     - :extmsg:`Can not perform a '--user' install. User site-packages are not visible
       in this virtualenv.`
     - ``pip install --user`` inside a virtual environment.
     - Leave out ``--user`` (:ref:`installation-install`).
   * - :exc:`OSError`
     - soundfile's message at ``import birdnet``; on Linux it begins with
       :extmsg:`cannot load library 'libsndfile.so'`
     - soundfile finds no libsndfile.
     - Install libsndfile (:ref:`installation-libsndfile`).
   * - :exc:`AssertionError`
     - no message, at ``import birdnet``
     - On Windows, neither ``BIRDNET_APP_DATA`` nor ``APPDATA`` is set; under
       ``python -O`` a :exc:`TypeError` takes its place.
     - Set ``BIRDNET_APP_DATA``
       (:ref:`location of the model cache <cache-location>`).
   * - :exc:`AttributeError`
     - :extmsg:`module 'birdnet' has no attribute 'load'`
     - An old release of birdnet is installed. On Python 3.9 and 3.10 pip installs
       such a release, because this one needs Python 3.11 or newer.
     - Print the installed version (:ref:`installation-check`) and use a Python that
       this release supports (:ref:`installation-python`).
   * - :exc:`ValueError`
     - :errmsg:`requires TensorFlow, which is not installed.`
     - The ``pb`` backend, the ``tf`` backend with the default ``library="tflite"``,
       or Perch v2, without TensorFlow, which the base install does not bring.
       :func:`~birdnet.inspect_custom_tflite` with its default ``library`` raises the
       same message, about a ``backend`` parameter the function does not have.
     - Install ``birdnet[tf]``, or use what the message names instead, such as
       ``library="litert"`` or the ``onnx`` backend (:ref:`installation-tensorflow`).
       For ``inspect_custom_tflite``, pass ``library="litert"``.
   * - :exc:`ValueError`
     - :errmsg:`Parameter 'backend': Backend '…' is not available.`
     - The ``pt`` backend without PyTorch.
     - Install ``birdnet[pt]``, or follow the message where PyTorch has no wheels for
       your Python.
   * - :exc:`ValueError`
     - :errmsg:`Backend '…' is not available: onnxruntime is not installed`
     - The ``onnx`` backend without ONNX Runtime, which the base install brings only
       where :ref:`the table of runtimes <installation-runtimes>` lists it.
     - Install ``onnxruntime``, or a GPU build (:ref:`gpus-install-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`holds only part of ONNX Runtime`, or :errmsg:`recorded as installed,
       but the folder 'onnxruntime' is missing`
     - Two ONNX Runtime builds, such as ``onnxruntime`` and ``onnxruntime-gpu``,
       share one folder, and uninstalling one of them deleted files of both.
     - Run the command at the end of the message (:ref:`gpus-install-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`requires ai-edge-litert, which is not installed`
     - ``library="litert"`` without the ``ai-edge-litert`` package, which the base
       install brings only where :ref:`the table of runtimes <installation-runtimes>`
       lists LiteRT.
     - Install ``ai-edge-litert`` where it has wheels, or use the default
       ``library="tflite"`` with TensorFlow.
   * - :exc:`ValueError`
     - :errmsg:`had no wheels for … when this birdnet version was released`
     - The runtime of the backend has no wheels for your Python version or platform
       in the record of this release.
     - Use a backend or a Python version that the message names.

.. _troubleshooting-older-code:

Code written for an older release
---------------------------------

Code written against an earlier release can fail with errors of Python or pandas.
:ref:`Upgrading <upgrading-find>` lists what changed, by symptom and by release;
arguments passed by name that must be passed by position are under `Loading models`_.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ImportError`, :exc:`ModuleNotFoundError`, :exc:`AttributeError`
     - :extmsg:`cannot import name '…' from 'birdnet.…'`,
       :extmsg:`No module named 'birdnet.…'`,
       :extmsg:`module 'birdnet' has no attribute '…'`
     - The code imports a name from a module of the package, or a name that
       ``birdnet.__all__`` does not list. Such names are internal, and a release can
       move or remove them.
     - Import the public names from ``birdnet``
       (:ref:`api-public-and-internal`, :ref:`upgrading-public-names`).
   * - :exc:`KeyError`
     - :extmsg:`'file_path'`, from pandas
     - The column that names the input of a row is called ``input``.
     - Read the column ``input`` (:ref:`result-formats-structured-array`,
       :ref:`upgrading-0-2`).

.. _troubleshooting-loading:

Loading models
--------------

:func:`~birdnet.load`, :func:`~birdnet.load_custom` and :func:`~birdnet.load_perch_v2`
check their arguments in a fixed order and raise at the first one that fails
(:ref:`loading-check-order`). Arguments are compared as written, so ``"cpu"`` is not
``"CPU"`` and ``3.0`` is not ``"3.0"``.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`Unknown model type: …. Supported types are: …`
     - ``model_type`` is neither ``"acoustic"`` nor ``"geo"``.
     - Pass one of the types the message lists.
   * - :exc:`ValueError`
     - :errmsg:`Unsupported model version: …. Available versions are: …`
     - A version the model type does not have, or ``"auto"``, which only an acoustic
       custom model takes. A message that names 3.0 and lists 3.0 among the available
       versions means the version was a number, not a string.
     - Pass the version as a string, such as ``"3.0"``.
   * - :exc:`ValueError`
     - :errmsg:`Unknown model backend: …. Available backends are: …`,
       :errmsg:`Unsupported backend '…' for … model v…. Supported backends are: …`
     - A backend name that does not exist, or one the model version does not offer:
       the 2.4 models have ``tf`` and ``pb`` only.
     - Pick a backend from the support matrix (:ref:`support-matrix-official-limits`).
   * - :exc:`ValueError`
     - :errmsg:`Unsupported model precision: …`, :errmsg:`Unsupported model precision
       for … model: ….`
     - A precision that does not exist, or one the model and backend do not offer.
     - Pick a precision the message lists.
   * - :exc:`ValueError`
     - :errmsg:`Language '…' is not supported by model v…. Available languages are: …`
     - A ``lang`` code that the version does not have; the codes of 2.4 and 3.0
       differ.
     - Pick a code of that version (:ref:`species-lists-languages`).
   * - :exc:`ValueError`
     - :errmsg:`Unexpected keyword arguments: ….`
     - A keyword argument the loader does not take for this combination, such as
       ``library`` with a backend other than ``tf``, or ``device`` passed to
       :func:`~birdnet.load`.
     - Remove it. :ref:`The support matrix <support-matrix-official-limits>` lists the
       extra arguments of each combination.
   * - :exc:`ValueError`
     - :errmsg:`Unsupported TensorFlow library: …. Supported libraries are: …`
     - ``library`` is neither ``"tflite"`` nor ``"litert"``.
     - Pass one of the two (:ref:`backends-tf`).
   * - :exc:`TypeError`
     - :extmsg:`load() missing 3 required positional arguments`,
       :extmsg:`load() takes 3 positional arguments but 4 were given`
     - The first three arguments of :func:`~birdnet.load` are positional-only, and
       ``precision`` and ``lang`` keyword-only.
     - Call it as ``load("acoustic", "3.0", "onnx", precision="fp16")``
       (:doc:`/reference/api/loading`).
   * - :exc:`RuntimeError`
     - :errmsg:`The geo model v3.0 TF backend requires TensorFlow …, but … is
       installed.`
     - The geo 3.0 model on the ``tf`` backend runs on TensorFlow 2.18 and 2.19 only,
       which have no wheels for Python 3.13 and newer or for Intel Macs.
     - Use the ``pb``, ``onnx`` or ``pt`` backend
       (:ref:`support-matrix-geo-3-0-tf`).
   * - :exc:`RuntimeError`
     - :errmsg:`The geo model v3.0 TF backend is not supported with ai_edge_litert.`
     - ``library="litert"`` with the geo 3.0 model.
     - Use ``library="tflite"`` or another backend.
   * - :exc:`ValueError`
     - :errmsg:`Unknown device: …. Supported devices are: CPU, GPU.`
     - :func:`~birdnet.load_perch_v2` takes ``"CPU"`` or ``"GPU"`` exactly, without an
       index.
     - Pass ``"CPU"`` or ``"GPU"`` (:ref:`perch-load`).
   * - :exc:`OSError`
     - :errmsg:`The Perch v2 model is not supported on Intel macOS systems.`
     - Perch v2 on a Mac with an Intel processor.
     - Run Perch v2 on another machine (:ref:`perch-requirements`).
   * - :exc:`RuntimeError`
     - :errmsg:`The Perch v2 model requires TensorFlow >= 2.20, but … is installed.`
     - An older TensorFlow.
     - Install TensorFlow 2.20 or newer (:ref:`perch-requirements`).

.. _troubleshooting-custom:

Custom models
^^^^^^^^^^^^^

:func:`~birdnet.load_custom` and :func:`~birdnet.inspect_custom_tflite` raise these.
Both open the model in a process of their own to check it:
``inspect_custom_tflite`` always, ``load_custom`` with ``check_validity=True`` (the
default) or ``version="auto"``. An error in that process becomes the ``__cause__`` of
the :exc:`ValueError`, and its message follows the colon.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`TypeError`
     - :extmsg:`load_custom() missing 2 required positional arguments: 'model' and
       'species_list'`
     - ``model`` and ``species_list`` passed by name; the first five arguments are
       positional-only.
     - Pass them by position.
   * - :exc:`ValueError`
     - :errmsg:`Path '…' does not exist!`, :errmsg:`Species list file '…' does not
       exist!`
     - The model, or the labels file, is not at the path given. The path in the
       message is absolute, so a relative path shows where it was looked for.
     - Fix the path.
   * - :exc:`ValueError`
     - :errmsg:`Model file '…' is not a valid … model file!`, :errmsg:`Model file '…'
       does not exist!`, :errmsg:`Model folder '…' does not exist!`
     - The path does not fit the backend: ``tf``, ``pt`` and ``onnx`` take a file with
       the suffix ``.tflite``, ``.pt`` or ``.onnx`` in lowercase, ``pb`` a folder.
     - Pass the backend that matches the file.
   * - :exc:`ValueError`
     - :errmsg:`Model folder '…' does not contain valid protobuf model files!`
     - The SavedModel folder lacks ``saved_model.pb`` or the two files in
       ``variables/``.
     - Pass the folder that holds ``saved_model.pb``.
   * - :exc:`ValueError`
     - :errmsg:`version='…' is only supported for custom acoustic '…' (TFLite) models`
     - ``version="auto"`` with a backend other than ``tf``.
     - Pass the version.
   * - :exc:`ValueError`
     - :errmsg:`Parameter '…' must be of type bool, got ….`,
       :errmsg:`Unknown classifier type: '…'.`
     - ``is_raven`` is not a :class:`bool`, or ``classifier_type`` is not one of the
       types the message lists.
     - Pass ``True`` or ``False``; leave out ``classifier_type``, which has no
       effect.
   * - :exc:`ValueError`
     - :errmsg:`Failed to read species list from '…'.`, :errmsg:`Species list '…' is
       empty!`
     - The labels file cannot be read as UTF-8 text, or holds no label.
     - See the same messages under `Creating a session`_.
   * - :exc:`ValueError`
     - :errmsg:`Failed to read species list from '…'.` with the cause
       :errmsg:`'…' is not a Raven label file: expected rows of an id and a label.`
     - A file named ``label_names.csv`` is read as a Raven label file, and one of its
       rows is not an id and a label.
     - Write each row as an id and a label (:ref:`species-lists-raven`).
   * - :exc:`ValueError`
     - :errmsg:`Model '…' has … outputs, but species list '…' has … species!`
     - The labels file has another number of distinct lines than the model has
       outputs. A repeated line counts once.
     - Use the labels file of the export, with one unique line per output.
   * - :exc:`ValueError`
     - :errmsg:`Model '…' is a BirdNET … classifier, but version '…' was requested.`
     - The TFLite classifier was trained on the other base version.
     - Pass the version the message names, or ``version="auto"``.
   * - :exc:`ValueError`
     - :errmsg:`Failed to inspect custom TFLite model '…': …`, followed by the reason,
       such as :errmsg:`The input takes … samples, but a BirdNET classifier takes …`
     - The file is not a BirdNET classifier, such as a detached classifier head that
       takes embeddings, or the interpreter cannot open it.
     - Pass the classifier that takes audio (:doc:`/guides/custom-classifiers`).
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model: …`, such as with :errmsg:`SavedModel '…' has no
       '…' signature (available: …).` or :errmsg:`Failed to load model '…' using '…'.
       Ensure it is a valid … model.`
     - The runtime cannot open the model. For a SavedModel the signature tells the
       layout: a Raven export carries ``basic``, and ``is_raven`` defaults to ``True``
       for 2.4 and to ``False`` for 3.0.
     - Pass ``is_raven`` as the message says, or check the file with its runtime.
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model due to timeout.`,
       :errmsg:`Failed to inspect model due to timeout.`
     - Opening the model took longer than
       :bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s.
     - Check the file, or pass ``check_validity=False`` and let the first run open it.
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model: …`, or for a TFLite classifier
       :errmsg:`Failed to inspect custom TFLite model '…': …`, followed by
       :errmsg:`The subprocess exited with code … before reporting.`
     - The process that opens the model ended before it reported. With exit code 1,
       and a start method other than ``fork``, the message adds :errmsg:`If this is a
       script: …`: the script calls ``load_custom`` or ``inspect_custom_tflite``
       without the main guard.
     - Put the call under ``if __name__ == "__main__":``
       (:ref:`processes-main-guard`).
   * - :exc:`RuntimeError` from the run
     - :errmsg:`Pipeline process '…' failed: …` with :errmsg:`exposes no embeddings
       tensor, so it supports predict(..) but not encode(..).` or :errmsg:`but it was
       loaded as version '…'.`
     - A TFLite classifier loaded with ``check_validity=False`` and an explicit
       version is not inspected, so the run finds out.
     - Load it with the checks, or with ``version="auto"``.

.. _troubleshooting-downloads:

Downloads and the cache
-----------------------

:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download what is missing from
the model cache. ``DownloadError`` is a subclass of :exc:`ValueError` in
``birdnet.utils.downloads`` and not part of the public API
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
     - ``BIRDNET_OFFLINE`` is set to a value other than ``0`` or the empty string, and
       a file is missing from the cache. The message names the URL and a temporary
       file in the cache folder, not the name the file gets there.
     - Download the models while online, or copy a filled cache
       (:ref:`model-cache-offline`).
   * - ``DownloadError``
     - :errmsg:`Failed to download the file. Status code: … Expected size: … bytes,
       downloaded size: … bytes.`
     - The server answered with a status other than 200, or sent another number of
       bytes than the release declares, on the last attempt. A status from 400 to 499
       is not retried.
     - Try again later; let the host through a firewall
       (:ref:`model-cache-firewall`).
   * - :exc:`OSError`
     - an exception of ``requests``, such as ``requests.exceptions.ConnectionError``
       or ``requests.exceptions.ReadTimeout``
     - The network failed on every attempt, and each retry logged a warning first:
       :errmsg:`Download of … failed (attempt …/…): …. Retrying in … s`. A cache folder
       that cannot be written raises an :exc:`OSError` of the file system instead.
     - Check the connection and the proxy (:ref:`model-cache-firewall`).
   * - :exc:`TimeoutError`
     - :errmsg:`Timed out while waiting for …. Another process is holding …; if none
       is running, remove that directory.`
     - Another process holds the lock of the same files; with label and taxonomy
       locks also a holder that is still downloading (:ref:`cache-locks`).
     - Wait for the other process, or remove the folder the message names if no
       process is running.
   * - :exc:`RuntimeError`
     - :errmsg:`The file downloaded from … does not match its expected checksum (…
       instead of …).`
     - The downloaded file differs from the one this release pins. It is deleted.
     - Try again; if it persists, the published file has changed.
   * - :exc:`RuntimeError`
     - :errmsg:`The label file '…' of the … has … lines, but the model outputs …
       classes.`, :errmsg:`does not start with the header`
     - A label file in the cache is damaged (:ref:`cache-label-check`).
     - Delete the folder the message names and load the model again.
   * - :exc:`RuntimeError`
     - :errmsg:`The label file '…' of the … repeats … and so names … of the model's …
       classes.`
     - A label file repeats a line that cannot be repaired from the English file.
     - Report it (:ref:`report-a-problem-include`); deleting the cache does not help.
   * - :exc:`RuntimeError`
     - :errmsg:`The … label files could not be generated from verified inputs.`
     - The 3.0 label files built from the downloaded inputs failed their check
       (:ref:`cache-labels`).
     - Delete the folder the message names and load the model again.
   * - warning
     - :errmsg:`Label file '…' of the … repeats '…' at line …; the English label '…'
       is used there.`
     - A label file names one species twice. birdnet uses the English label at that
       line, and the load goes on.
     - Nothing (:ref:`species-lists-fallbacks`).
   * - none
     - A first load that takes long and shows a progress bar on standard error.
     - The model is being downloaded (:ref:`cache-downloads`).
     - Download the models ahead of time (:ref:`model-cache-fill`).

.. _troubleshooting-session:

Creating a session
------------------

``predict``, ``predict_arrays``, ``encode``, ``encode_arrays``, ``predict_session`` and
``encode_session`` of the acoustic models check their parameters in your process before
any other process starts, so nothing has run when they raise.

Scores and filters
^^^^^^^^^^^^^^^^^^

The ``confidence`` column and ``species_probs`` hold scores, not probabilities;
:doc:`/guides/scores` explains what each model returns.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`top k must be an integer`, :errmsg:`top k must be in the range [1, …]`
     - ``top_k`` is not a Python ``int``, or lies outside 1 to the model's number of
       classes. The default 5 fails for a custom classifier with fewer classes.
     - Pass a smaller ``int``, or ``None`` for every class
       (:ref:`scores-combine`).
   * - :exc:`TypeError`
     - :errmsg:`default confidence threshold must be a number`
     - A threshold given as a string or another non-number.
     - Pass a number, or ``None`` (:ref:`scores-thresholds`).
   * - :exc:`TypeError`
     - :errmsg:`custom confidence thresholds must be a dictionary`,
       :errmsg:`custom confidence threshold keys must be strings`,
       :errmsg:`custom confidence threshold values must be numbers`
     - ``custom_confidence_thresholds`` is not a :class:`dict` from label to number.
     - Pass a :class:`dict` from labels of the model's ``species_list`` to numbers
       (:ref:`scores-thresholds`).
   * - :exc:`ValueError`
     - :errmsg:`species '…' is not available in the model`
     - A label in ``custom_species_list`` or ``custom_confidence_thresholds`` that the
       model's ``species_list`` does not hold character for character: another
       language or version, a scientific name alone, a space at the end of a line, a
       byte order mark or an empty line between labels in a file.
     - Take the labels from the model's ``species_list``
       (:ref:`species-lists-filter`, :ref:`species-lists-files`).
   * - :exc:`TypeError`
     - :errmsg:`custom species list must be a str, path or collection`,
       :errmsg:`custom species list must contain strings`
     - ``custom_species_list`` is a generator or another non-collection, or holds
       something other than strings.
     - Pass a list or set of labels, or the path of a file.
   * - :exc:`ValueError`
     - :errmsg:`Failed to read species list from '…'. Ensure it is a valid text
       file.`, :errmsg:`Species list '…' is empty!`
     - A ``str`` or path in ``custom_species_list`` is always the path of a file:
       here one that is missing, a folder, not UTF-8 or without a label. A single
       label passed as a string gives the first message.
     - Pass labels in a list, or a UTF-8 file with one label per line
       (:ref:`species-lists-files`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`sigmoid sensitivity must be a number`, :errmsg:`sigmoid sensitivity
       must be in the range [0.5, 1.5]`
     - ``sigmoid_sensitivity`` outside 0.5 to 1.5.
     - Pass a number in that range, or ``None`` for 1.0.
   * - :exc:`ValueError`
     - :errmsg:`apply_sigmoid and apply_softmax cannot both be True`
     - ``apply_softmax=True`` with ``apply_sigmoid=True``, the default of BirdNET 2.4.
     - Pass ``apply_sigmoid=False`` with it.
   * - :exc:`ValueError`
     - :errmsg:`apply_softmax is not supported for …: the export applies a sigmoid
       inside the model graph`
     - BirdNET 3.0, custom classifiers on 3.0 and Raven exports compute scores in the
       model, so a softmax cannot be taken.
     - Leave ``apply_softmax`` off (:ref:`scores-per-model`).

Segments and audio processing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`segment_size_s must be a number`, :errmsg:`segment_size_s must be a
       positive, finite number`
     - ``segment_size_s`` of BirdNET 3.0 is not a number, or is 0 or less, NaN or
       infinite.
     - Pass a positive number of seconds.
   * - :exc:`ValueError`
     - :errmsg:`segment_size_s=… is not supported by the '…' backend of this model: its
       export takes a fixed input of … samples (… s).`
     - The ``pb`` exports of BirdNET 3.0, official and custom, and the 3.0 TFLite
       classifiers that fix their input take 3 s segments only.
     - Use 3.0 s, or the ``onnx``, ``pt`` or ``tf`` backend of the official model
       (:ref:`support-matrix-official-limits`).
   * - :exc:`TypeError`
     - :extmsg:`got an unexpected keyword argument 'segment_size_s'`
     - ``segment_size_s`` passed to BirdNET 2.4 or Perch v2, whose segment length is
       fixed.
     - Leave it out (:ref:`acoustic-models-parameters`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`overlap duration must be a number`, :errmsg:`overlap duration must be
       in [0, …)`
     - ``overlap_duration_s`` is not a number, or not smaller than the segment
       length.
     - Pass a value from 0 up to, but not including, the segment length.
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`speed must be a number`,
       :errmsg:`speed must be in the range [0.01, 100.0]`
     - ``speed`` outside 0.01 to 100.
     - Pass a number in that range (:ref:`segments-speed`).
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`bandpass minimum frequency must be specified`, :errmsg:`bandpass
       maximum frequency must be specified`, :errmsg:`bandpass frequencies must be
       integers`, :errmsg:`bandpass frequencies must be in the range […, …] and fmin <
       fmax`
     - ``bandpass_fmin`` or ``bandpass_fmax`` is ``None`` or not an ``int``, lies
       outside the range the message names, or ``fmin`` is not below ``fmax``.
     - Pass two integers in hertz inside that range (:ref:`segments-bandpass`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`max_audio_duration_min must be a number`,
       :errmsg:`max_audio_duration_min must be > 0`
     - ``max_audio_duration_min`` is not a positive number.
     - Pass the length of your longest input in minutes, or ``None``.

.. versionchanged:: next
   A ``segment_size_s`` of 0 or less raised an :exc:`AssertionError` without a message
   before.

Workers, devices and batches
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`n_workers must be an integer`, :errmsg:`n_workers must be >= 1`,
       :errmsg:`n_workers must be <= …`
     - ``n_workers`` is not an ``int``, or lies outside 1 to the number of logical
       CPU cores.
     - Pass an ``int`` in that range, or ``None`` (:ref:`performance-n-workers`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`n_producers must be an integer`, :errmsg:`n_producers must be >= 1`,
       :errmsg:`n_producers must be <= …`
     - ``n_producers`` is not an ``int``, or lies outside 1 to the number of logical
       CPU cores.
     - Pass an ``int`` in that range (:ref:`performance-producers`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`batch size must be an integer`, :errmsg:`batch size must be >= 1`,
       :errmsg:`prefetch_ratio must be an integer`, :errmsg:`prefetch_ratio must be
       >= 0`
     - ``batch_size`` below 1, ``prefetch_ratio`` below 0, or either not an ``int``.
     - Pass an ``int`` (:ref:`performance-batch-size`).
   * - :exc:`ValueError`
     - :errmsg:`batch_size=… is not supported by the '…' backend of this model: its
       export has a static batch dimension of ….`
     - The ``tf`` and ``pb`` exports of BirdNET 3.0, official and custom, take one
       segment per batch.
     - Use ``batch_size=1``, or the ``onnx`` or ``pt`` backend.
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`device must contain 'CPU' or 'GPU'`, :errmsg:`device must be a string
       or a list of strings`
     - A device name without ``CPU`` or ``GPU`` in capitals, such as ``"cpu"`` or
       ``"cuda:0"``, or a tuple.
     - Pass ``"CPU"``, ``"GPU"``, ``"GPU:1"`` or a list of them
       (:ref:`backends-device`).
   * - :exc:`ValueError`
     - :errmsg:`length of device list (…) must match number of workers (…)`
     - A ``device`` list with another number of entries than ``n_workers``.
     - Give one entry per worker, or ``n_workers=None`` (:ref:`backends-device-list`).
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available for the '…' backend: its TFLite
       interpreter runs on the CPU only, so device must be 'CPU'`
     - A device other than ``"CPU"`` with the ``tf`` backend.
     - Use ``device="CPU"``, or a backend that runs on a GPU (:doc:`/deployment/gpus`).
   * - :exc:`ValueError`
     - :errmsg:`… is not supported on this platform. Available methods: …`
     - ``BIRDNET_START_METHOD`` names a start method the platform does not offer; the
       value is case-sensitive. :func:`~birdnet.load_custom` and
       :func:`~birdnet.inspect_custom_tflite` give it after their own message.
     - Set a method the message lists, or unset
       :ref:`the variable <environment-start-method>`.
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`half_precision must be a boolean`, :errmsg:`max_n_files must be an
       integer`, :errmsg:`max_n_files must be >= 1`, :errmsg:`max_n_files must be <=
       2^64`
     - ``half_precision`` is not a :class:`bool`, or ``max_n_files`` is not an ``int``
       from 1 to 2\ :sup:`64`.
     - Pass a value of that type and range.
   * - :exc:`AssertionError`
     - no message
     - The model file or folder was deleted or moved after the model was loaded.
       Under ``python -O`` this check is skipped.
     - Load the model again.

Outputs and callbacks
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`show stats must be one of 'minimal', 'progress' or 'benchmark'`
     - Another ``show_stats`` value.
     - Pass one of them, or ``None``.
   * - :exc:`ValueError`
     - :errmsg:`Progress callback can only be used when 'show_stats' is set to
       'progress' or 'benchmark'.`
     - ``progress_callback`` without ``show_stats="progress"`` or ``"benchmark"``.
     - Set ``show_stats`` too (:ref:`progress-turn-on`).
   * - :exc:`TypeError`
     - :errmsg:`on_file_complete must be callable`
     - ``on_file_complete`` is not a function or another callable.
     - Pass a function (:doc:`/apps/per-file-results`).
   * - :exc:`ValueError`
     - :errmsg:`loaded backend does not support embeddings`
     - ``encode``, ``encode_arrays`` or ``encode_session`` with a model that has no
       embeddings, such as a Raven export.
     - Encode with a model whose Embeddings column says yes
       (:doc:`/reference/support-matrix`).

.. _troubleshooting-run:

Running an analysis
-------------------

Inputs
^^^^^^

``run``, ``run_arrays`` and the analysis methods check the inputs before any work
starts. After these errors the session can run again.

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
     - A file or folder that does not exist. A relative path is relative to the
       current working directory.
     - Fix the path.
   * - :exc:`ValueError`
     - :errmsg:`Input file '…' is not a supported audio format! Supported formats: ….`
     - A file whose suffix birdnet does not read, such as ``.m4a``.
     - Convert it, or pass a folder, which is searched for supported files
       (:doc:`/guides/analyze-recordings`).
   * - :exc:`ValueError`
     - :errmsg:`No valid audio files were found in the provided input paths.`
     - The folders hold no file with a supported suffix, also in their subfolders.
     - Check the folder.
   * - :exc:`ValueError`
     - :errmsg:`Unsupported input type: …`
     - ``run`` got something other than a path or a list of paths, or ``run_arrays``
       an array alone, without its sample rate.
     - Pass paths to ``run`` and ``(array, sample_rate)`` tuples to ``run_arrays``.
   * - :exc:`ValueError`
     - :errmsg:`Input audio tuple must have exactly two elements: (audio_array,
       sample_rate).`, :errmsg:`First element of input audio tuple must be a numpy
       ndarray, got ….`
     - A tuple of another length, or a tuple of tuples: a tuple is always one input.
     - Pass several inputs in a list (:ref:`audio-arrays-pass`).
   * - :exc:`ValueError`
     - :errmsg:`Second element of input audio tuple must be an integer sample rate,
       got ….`, :errmsg:`Sample rate must be a positive integer, got ….`
     - The sample rate is not a Python ``int``, such as ``numpy.int64`` or a float,
       or is 0 or less.
     - Pass ``int(sample_rate)`` (:ref:`audio-arrays-pass`).
   * - :exc:`ValueError`
     - :errmsg:`Audio array must have an integer or floating-point dtype, got ….`,
       :errmsg:`No audio arrays were found in the provided input data.`
     - An array of another dtype, such as ``bool``, or an empty list.
     - Pass float or integer audio.
   * - :exc:`RuntimeError`
     - :errmsg:`Number of input files (…) exceeds the maximum allowed (…).`
     - A session's ``run`` got more files than its ``max_n_files``, 65,536 by default.
     - Create the session with a larger ``max_n_files``, or call ``run`` per batch of
       files.
   * - :exc:`RuntimeError`
     - :errmsg:`on_file_complete is only supported for file inputs (run), not
       run_arrays.`
     - ``run_arrays`` of a session created with ``on_file_complete``.
     - Use a session without the callback for arrays.

.. _troubleshooting-session-state:

Session state
^^^^^^^^^^^^^

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`RuntimeError`
     - :errmsg:`This session is not open: call run() and run_arrays() inside a 'with
       session:' block.`
     - ``run`` or ``run_arrays`` outside the ``with`` block.
     - Run inside the block (:ref:`errors-session-state`).
   * - :exc:`RuntimeError`
     - :errmsg:`This session is already open: 'with session:' cannot be nested.`
     - ``with session:`` on a session that is open.
     - Use the open session, or create another one.
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline is not initialized.`
     - :meth:`~birdnet.AcousticSessionBase.cancel` or
       :meth:`~birdnet.AcousticSessionBase.end` outside the ``with`` block.
     - Call them inside the block (:ref:`progress-cancel`).
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' has already shut down, so this session can no
       longer run.`
     - The session ran again in the same block after a cancel, an end or a failed
       run. On a first run: a process failed as it started, which the session log
       explains.
     - Leave the block and enter the session again (:ref:`sessions-recover`,
       :ref:`known-limitations-session-reuse`).
   * - :exc:`FileNotFoundError`
     - :extmsg:`[Errno 2] No such file or directory: '…/birdnet_session_….log'`, as
       the session is left
     - On Linux and macOS, the session's log file was removed while the session was
       open. A ``predict`` call loses its result, and a session object cannot be
       entered again.
     - Create a new session, and remove session logs only while no session is open
       (:ref:`logging-clean-up`).

.. versionchanged:: next
   ``run`` or ``run_arrays`` outside the ``with`` block and a nested ``with`` raised an
   :exc:`AssertionError` without a message before.

.. _troubleshooting-failed-run:

Failed runs
^^^^^^^^^^^

These end the run with a :exc:`RuntimeError`, and most of their messages end with the
path of the session log. :ref:`Error handling <errors-failed-run>` explains the three
shapes and their ``__cause__``.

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
     - Your code called :meth:`~birdnet.AcousticSessionBase.cancel`, or a failure left
       no cause.
     - If your code did not cancel, read the session log.
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' exited unexpectedly with exit code 1 before it
       finished its work.` with :errmsg:`If this is a script: …`
     - A script without the main guard, or run from standard input, as in
       ``python - < script.py``. Each new process prints a traceback, with
       :errmsg:`birdnet was called while a process it started was importing the main
       script` or a :exc:`FileNotFoundError` for ``<stdin>``. A process ended from the
       outside can leave exit code 1 too.
     - Put the calls under ``if __name__ == "__main__":`` and run the script from its
       file (:ref:`processes-main-guard`, :ref:`processes-notebooks`).
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' exited unexpectedly with exit code … before it
       finished its work.` with another code, such as -9
     - The process was killed from outside, such as by the out-of-memory killer, or
       crashed in native code (:ref:`errors-process-died`), as a ``tf`` worker of
       BirdNET 3.0 does with very short segments
       (:ref:`known-limitations-short-segments`).
     - Lower ``n_workers`` or ``batch_size`` (:ref:`performance-n-workers`); in a
       batch job, give the job the memory its workers need
       (:ref:`clusters-stopped-job`). For very short segments on ``tf``, use the
       ``onnx`` or ``pt`` backend or a longer segment.
   * - :exc:`RuntimeError`
     - :errmsg:`WinError 1455 means the page file is too small for this run`
     - On Windows, a process reached the commit limit, the memory plus the page file.
     - Enlarge the page file, let Windows manage it, or lower ``n_workers``.
   * - :exc:`RuntimeError`
     - :errmsg:`Only … of … … arrived within …`, :errmsg:`end-of-work sentinels never
       arrived within`, :errmsg:`after it finished its work, with its last progress
       update unsent`, :errmsg:`The run was cancelled while collecting …`
     - A process died on its way out with its last message unsent, a cancel came
       while the run collected those messages, or an earlier failed run of the same
       session left a queue that cannot be read.
     - As for a killed process; read the session log.
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' failed: …` with ``ValueError:`` and
       :errmsg:`2-D audio data must have more than one channel, got ….` or
       :errmsg:`Audio data must be 1-D or 2-D, got … dimensions.`
     - An array of shape ``(n, 1)`` or with three or more dimensions.
     - Pass ``(samples,)`` or ``(samples, channels)`` with two channels or more
       (:ref:`audio-arrays-layout`).
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' failed: …` with :extmsg:`soundfile.LibsndfileError`
       and libsndfile's text, such as :extmsg:`Error : flac decoder lost sync.`
     - A file whose header can be read but whose audio cannot be decoded. The message
       does not name the file.
     - Find the file with ``on_file_complete``, or decode every file before the run
       (:ref:`known-limitations-undecodable`).
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' failed: …` with :errmsg:`for audio with … samples
       parameter speed must be <= …`
     - A ``speed`` larger than the number of samples of a very short input.
     - Lower ``speed`` or leave out that input.
   * - :exc:`RuntimeError`
     - ``ValueError:`` and :errmsg:`which exceeds the maximum supported amount of
       segments …`
     - An input with more segments than the integer type of the segment indices
       holds. ``max_audio_duration_min`` sizes that type, so an input a little longer
       than the limit can still pass.
     - Raise the limit to your longest input, or leave it at ``None``.
   * - :exc:`RuntimeError`
     - :errmsg:`Pipeline process '…' failed: …` with :extmsg:`OverflowError: Python
       integer … out of bounds for …`
     - ``run_arrays`` got more arrays than the integer type of the input indices
       holds, which ``max_n_files`` sizes; unlike ``run``, it does not check the count.
     - Pass at most ``max_n_files`` arrays to each call
       (:ref:`known-limitations-max-n-files`).
   * - :exc:`RuntimeError`
     - :errmsg:`Error during backend initialization: …`
     - Under the ``fork`` start method, with the ``tf`` backend and one device for
       every worker, your process loads the model when the session is entered, and
       that failed (:ref:`processes-start-method`).
     - Read the reason after the colon. Processes of the session remain until your
       process ends (:ref:`known-limitations-fork-entry`).
   * - :exc:`RuntimeError`
     - the class name and message of an exception
     - ``progress_callback`` or ``on_file_complete`` raised it; it is the
       ``__cause__``. A :exc:`SystemExit` from ``on_file_complete`` makes the run wait
       until another thread cancels the session instead, and ``predict`` and
       ``encode`` wait forever (:ref:`known-limitations-callback-exit`).
     - Fix the callback (:ref:`errors-failed-run`).

A worker that cannot open the model on its device fails the first run with
:errmsg:`Pipeline process '…' failed: …` and the worker's message; `GPUs`_ lists the
messages of GPUs, `Custom models`_ those of custom models.

After a process was killed, leaving the session can log
:errmsg:`A queue reader is still blocked on a message a killed child never finished
writing; leaving that queue open.` or :errmsg:`The log writer is still blocked reading
the logging queue; the session log may be missing its last lines.` Only a handler of
your own shows them, and they come after the run has ended (:ref:`pipeline-limits`).
On Linux and macOS, after your own process was killed, Python's resource tracker can
report :extmsg:`UserWarning: resource_tracker: There appear to be … leaked
shared_memory objects to clean up at shutdown` on standard error as it removes the
session's shared memory (:ref:`pipeline-shared-memory-cleanup`).

A batch job can also end without any error from birdnet, with only what the scheduler
reports, such as the SLURM job states :extmsg:`OUT_OF_MEMORY` and :extmsg:`TIMEOUT`:
:ref:`Clusters and containers <clusters-stopped-job>` matches what a scheduler shows to
its cause. When your process crashes with a segmentation fault while
``on_file_complete`` uses pyarrow, the cause can be pyarrow's first import on a thread
of the session, as observed on macOS (:ref:`known-limitations-pyarrow-callback`).

.. _troubleshooting-gpus:

GPUs
----

An acoustic worker opens the model when the session is entered, and its error reaches
you at the first run, after :errmsg:`Pipeline process '…' failed: …` and the type of the
exception. A geo model raises the :exc:`ValueError` directly when its session is
entered. The deployment page :ref:`GPUs <gpus-errors>` explains each case.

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
     - ``pb``: TensorFlow lists no GPU, also when it cannot load its CUDA libraries
       (:ref:`backends-pb`), or the ``N`` of ``"GPU:N"`` is not the index of a GPU.
       After a geo prediction on ``pb`` on the CPU, one on a GPU in the same process
       finds none (:ref:`known-limitations-geo-pb-cuda`).
     - Install the CUDA build (:ref:`gpus-install-pb`), use an index that exists
       (:ref:`backends-device-index`), or run the geo model on a GPU in a new process.
   * - :exc:`ValueError`
     - :errmsg:`No GPU found! Please check your PyTorch installation`
     - ``pt``: PyTorch reports no CUDA, as a build without CUDA does.
     - Install a CUDA build of PyTorch (:ref:`gpus-install-pt`).
   * - :exc:`ValueError`
     - :errmsg:`Requested GPU index … is out of range for … available CUDA device(s).`
     - ``pt``: the index of ``"GPU:N"`` is not below the number of CUDA devices.
     - Use an index that exists (:ref:`backends-pt`).
   * - :exc:`ValueError`
     - :errmsg:`No ONNX Runtime GPU execution provider found. Install an ONNX Runtime
       build with GPU support.`
     - ``onnx``: the installed build has neither the CUDA nor the DirectML provider.
     - Install a GPU build (:ref:`gpus-install-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`No ONNX Runtime GPU execution provider found: … are … installed and
       share the folder 'onnxruntime'`
     - ``onnx``: two builds are installed, and the one installed last has no GPU
       provider.
     - Run the command at the end of the message (:ref:`gpus-install-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`ONNX Runtime … was asked for '…' (device '…') but could not create it`
     - ``onnx``: the provider is listed but cannot start, because the CUDA or cuDNN
       libraries of its build are missing, or the device index does not exist.
     - Install the libraries its build needs, or fix the index
       (:ref:`backends-onnx`).
   * - :exc:`ValueError`
     - :errmsg:`Failed to load model '…' using 'onnxruntime'. Ensure it is a valid ONNX
       model.`
     - ``onnx``: ONNX Runtime could not open the model on the device, as some of its
       releases do for a device index that does not exist. The message names the
       file, not the device.
     - Use an index that exists (:ref:`backends-device-index`).
   * - :exc:`RuntimeError`
     - :errmsg:`cannot run on a GPU while TensorFlow's oneDNN optimizations are on`
     - ``pb``: oneDNN rewrote part of the model, for the geo 3.0 model
       ``_MklLayerNorm``, into an operation without a GPU kernel.
     - Use ``device="CPU"``, or set ``TF_ENABLE_ONEDNN_OPTS=0`` before TensorFlow is
       imported (:ref:`gpus-onednn`).
   * - The runtime's own
     - The runtime's out-of-memory error, whose text depends on the runtime; it was not
       captured for these pages.
     - ``pb``, ``pt`` and ``onnx``: the workers on one GPU need more memory for their
       copies of the model and their batches than the GPU has.
     - Lower ``batch_size``, or run fewer workers on that GPU (:ref:`gpus-workers`).

.. _troubleshooting-mac-gpu:

A Mac's GPU
^^^^^^^^^^^

On a Mac only the official acoustic 3.0 model on the ``onnx`` backend in ``fp32`` runs
on the GPU, through CoreML; :ref:`Mac GPU <mac-gpu-requirements>` describes the
requirements. The errors of the first six rows are raised when the session is created,
the CoreML errors when it is entered, and those of the last row as described under
`GPUs`_.

.. versionadded:: next
   ``device="GPU"`` on a Mac with Apple silicon runs this model through CoreML.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available on this Mac: birdnet runs a Mac's GPU
       through CoreML, on Apple silicon only.`
     - A Mac with an Intel processor.
     - Use ``device="CPU"``.
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available: a Mac has one GPU, device 'GPU'.`
     - A device index other than 0.
     - Use ``"GPU"``.
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available for this model on a Mac: with the 'onnx'
       backend, CoreML runs the official acoustic 3.0 model in 'fp32' only.`
     - A custom model, or ``fp16``.
     - Use the official model in ``fp32``, or the CPU.
   * - :exc:`ValueError`
     - :errmsg:`segment_size_s=… is not available on a Mac's GPU: CoreML runs this
       model with segments of … s only.`
     - A ``segment_size_s`` other than 3 s.
     - Use 3.0 s, or the CPU for other lengths.
   * - :exc:`ValueError`
     - :errmsg:`device '…' on a Mac needs the 'spawn' start method, which is
       birdnet's default; the method in use is '…'.`
     - ``BIRDNET_START_METHOD`` or your application chose another start method.
     - Use ``spawn`` (:ref:`processes-start-method`).
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available: the installed ONNX Runtime … has no
       '…'.`
     - The installed ONNX Runtime build has no CoreML provider.
     - Install ``onnxruntime`` from PyPI, as the base install does, or use the CPU.
   * - :exc:`RuntimeError`
     - :errmsg:`Preparing … for CoreML failed: …`,
       :errmsg:`Preparing the model for CoreML needs … MiB of free disk space`,
       :errmsg:`… does not start with CoreML`,
       :errmsg:`Starting … with CoreML failed: …`,
       :errmsg:`Starting … with CoreML took more than … s.`,
       :errmsg:`CoreML runs no step of ….`,
       :errmsg:`That was found in an earlier call and is tried again after …`
     - The model could not be prepared or started for CoreML. With
       :errmsg:`If this is a script: …`, the script calls birdnet without the main
       guard (:ref:`processes-main-guard`).
     - Read the reason in the message, or use ``device="CPU"``
       (:ref:`mac-gpu-failures`).
   * - :exc:`ValueError`
     - :errmsg:`No GPU found! TensorFlow lists none on this Mac.`,
       :errmsg:`No GPU found! The 'pt' backend does not run on a Mac's GPU.`,
       :errmsg:`No ONNX Runtime GPU execution provider for this model.`
     - ``device="GPU"`` on a Mac with the ``pt`` backend, with ``pb`` where TensorFlow
       lists no GPU, or with a geo model on ``onnx``.
     - Use ``device="CPU"``.

When a worker on a Mac's GPU ends with an exit code other than 0 and 1, the message adds
that a damaged copy of the model ends a worker this way too; a new session prepares it
again (:ref:`mac-gpu-failures`).

.. _troubleshooting-geo:

Geo model
---------

The geo model, which predicts the species expected at a location and week, runs in your
process, so these errors reach you as raised. The API reference says
:ref:`which check comes when <api-geo-check-order>`.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`Value for 'latitude' is invalid! It needs to be in interval [-90, 90].`,
       :errmsg:`latitude must be a float`
     - ``latitude`` outside -90 to 90, or not a number.
     - Pass decimal degrees. The same messages exist for ``longitude``, with -180 to
       180.
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`Value for 'week' is invalid! It needs to be either None or in interval
       [1, 48].`, :errmsg:`Value for 'week' is invalid! It must be an integer.`
     - ``week`` outside 1 to 48, such as a week of a 52-week calendar, or not an
       integer.
     - Pass a week from 1 to 48, or ``None`` for the whole year (:ref:`geo-weeks`,
       :ref:`faq-weeks`).
   * - :exc:`ValueError`
     - :errmsg:`Value for 'year_round_aggregation' is invalid! It must be either 'max'
       or 'average'.`
     - Another value; it is checked also when ``week`` is given.
     - Pass ``"max"`` or ``"average"`` (:ref:`geo-weeks`).
   * - :exc:`ValueError`, :exc:`TypeError`
     - :errmsg:`Value for 'min_confidence' is invalid! It needs to be in interval
       [0.0, 1.0).`, or Python's
       :extmsg:`'<=' not supported between instances of 'int' and 'str'`
     - ``min_confidence`` outside 0 to below 1, or not a number.
     - Pass a number from 0.0 up to, but not including, 1.0 (:ref:`geo-threshold`).
   * - :exc:`TypeError`, :exc:`ValueError`
     - :errmsg:`device must be a string`,
       :errmsg:`device name must contain 'CPU' or 'GPU'`,
       :errmsg:`half precision must be a boolean`
     - A ``device`` list, a device name without ``CPU`` or ``GPU``, or a
       ``half_precision`` that is not a :class:`bool`. A geo model takes one device.
     - Pass one name, such as ``"CPU"`` (:ref:`backends-device-geo-perch`).
   * - :exc:`ValueError`
     - :errmsg:`device '…' is not available for the '…' backend: its TFLite
       interpreter runs on the CPU only, so device must be 'CPU'`
     - A device other than ``"CPU"`` with the ``tf`` backend.
     - Use ``"CPU"``, or the ``pb``, ``pt`` or ``onnx`` backend on a GPU.
   * - :exc:`RuntimeError`
     - :errmsg:`This session is not open: call run() inside a 'with session:' block.`,
       :errmsg:`This session is already open: 'with session:' cannot be nested. Use the
       open session, or create another one with predict_session(..).`
     - ``run`` outside the ``with`` block, or a nested ``with``.
     - Use the session inside one ``with`` block (:ref:`api-geo-sessions`).

.. versionchanged:: next
   A ``device`` other than ``"CPU"`` on the ``tf`` backend, ``run`` outside the
   ``with`` block and a nested ``with`` raised an :exc:`AssertionError` without a
   message before.

.. _troubleshooting-results:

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
     - The file name of an export or of ``save`` does not end in the suffix of its
       format, in lowercase.
     - Use that suffix (:ref:`result-formats-exports`).
   * - :exc:`FileNotFoundError`
     - :extmsg:`[Errno 2] No such file or directory: '…'`
     - The folder of the output file does not exist; exports create no folders.
     - Create the folder first.
   * - :exc:`LookupError`
     - :extmsg:`unknown encoding: …`
     - An ``encoding`` that Python does not know. The output file is created anyway,
       or emptied if it exists.
     - Use a name such as ``"utf-8"``.
   * - :exc:`ValueError`
     - :errmsg:`sort_by must be either None, 'species' or 'confidences'`
     - Another ``sort_by`` for a geo export.
     - Pass one of the three (:ref:`result-formats-geo`).
   * - :exc:`ValueError` (pyarrow's ``ArrowInvalid``)
     - :extmsg:`Codec 'snappy' doesn't support setting a compression level.`, and for
       ``"none"``
       :extmsg:`Codec 'uncompressed' doesn't support setting a compression level.`
       (pyarrow 25.0.0)
     - ``compression_level`` with ``compression="none"`` or ``"snappy"``.
     - Leave out ``compression_level``, or pick another codec
       (:ref:`result-formats-parquet`).
   * - :exc:`KeyError`
     - the first key the file lacks, such as :extmsg:`'inputs'`
     - ``load`` of a file that another kind of result wrote, such as a geo result
       read as an acoustic one.
     - Load it with the class that saved it.
   * - :exc:`ValueError`
     - :extmsg:`The truth value of an array with more than one element is ambiguous`,
       :extmsg:`The truth value of an empty array is ambiguous`
     - The ``unprocessable_inputs`` of a prediction result used as a condition, as in
       an ``if``: it is a NumPy array (NumPy 2.5.1).
     - Test ``len(result.unprocessable_inputs)`` (:ref:`api-results-kinds`).

.. _troubleshooting-cli:

birdnet-benchmark
-----------------

``birdnet-benchmark`` raises the errors of :func:`~birdnet.load` and ``predict`` above
and ends with exit code 1. The command reference lists :ref:`its exit codes
<cli-exit-codes>`; these messages are its own:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 14 36 25 25

   * - Exception
     - Message
     - Cause
     - What to do
   * - exit code 2
     - :errmsg:`Value needs to be greater than zero!` and the other messages of
       :ref:`cli-option-errors`
     - The parser refused an option.
     - Fix the option the message names.
   * - :exc:`ValueError`
     - :errmsg:`The Perch v2 model is only available with the Protobuf backend.`,
       :errmsg:`The Perch v2 model only supports 'fp32' precision.`
     - ``--use-perch`` without ``-b pb``, or with another ``--precision``.
     - Add ``-b pb`` and keep ``fp32`` (:ref:`cli-run-errors`).
   * - exit code 1
     - :errmsg:`birdnet-benchmark: no segment was analyzed, most likely because no
       input could be read as audio, so no benchmark statistics were written.`
     - No worker finished a batch, such as when no input could be read.
     - Check the inputs.

.. _troubleshooting-wrong-results:

Results that look wrong
-----------------------

These raise no error:

* **The first slot of** ``species_ids`` **is not the best class.** The slots along the
  last axis of ``species_ids`` and ``species_probs`` come in no particular order. Sort
  by score, or use :meth:`~birdnet.AcousticPredictionResultBase.to_structured_array`,
  whose rows are sorted (:ref:`result-formats-rows`).
* **Perch v2 returns values below 0 or above 1.** Perch v2 returns logits by default,
  and its default threshold is compared with logits. Pass ``apply_sigmoid=True`` for
  scores (:ref:`scores-per-model`).
* **A copy of the official 2.4 SavedModel returns values below 0 or above 1.**
  :func:`~birdnet.load_custom` reads a BirdNET 2.4 ``pb`` folder as a Raven export by
  default, so the copy returns logits and cannot encode. Pass ``is_raven=False``
  (:ref:`custom-classifiers-official-files`).
* **The rows come in another order than the inputs.** birdnet sorts the paths and
  searches folders recursively. Match results to your own list by path
  (:ref:`result-formats-rows`).
* **An array gives almost no detections.** The first axis of an array is always time,
  so a ``(channels, samples)`` array is read as a few samples with many channels.
  Transpose the array, or pass one channel (:ref:`audio-arrays-layout`,
  :ref:`known-limitations-channels-first`). In a run of BirdNET 3.0 with the example
  recording as two identical channels, the ``(2, n)`` array gave one row and an input
  of 4.166e-05 s, the ``(n, 2)`` array 86 rows.
* **A file has no detections, and nothing failed.** A file whose header cannot be read
  is skipped. The session log holds :errmsg:`Could not read audio file #… '…': ….
  Skipped file.` from the ``FileAnalyzer`` thread of your process and the same line
  with :errmsg:`Skipping file.` from the producer, and the result lists the file in
  :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`
  (:ref:`errors-unreadable-files`).
* **Non-species classes such as** ``Engine_Engine`` **disappear after a location
  filter.** The geo 3.0 model has no non-species classes, and the geo 2.4 model scores
  them so low that the default ``min_confidence`` of 0.03 can mask them, so the list of
  the geo model leaves them out. Add the labels you need to the list
  (:ref:`location-filter-sound-classes`).
* **A species filter keeps every class.** An empty collection as
  ``custom_species_list`` applies no filter, as ``None`` does; so does the empty set
  that :meth:`~birdnet.GeoPredictionResult.to_set` returns when every class is masked
  (:ref:`species-lists-filter`).
* **No birdnet messages below WARNING appear.** The ``birdnet`` logger does not pass its
  records to the root logger, so :func:`logging.basicConfig` does not show them. Add a
  handler to :func:`~birdnet.get_package_logger` (:doc:`/apps/logging`).
