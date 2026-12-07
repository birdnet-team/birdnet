Environment variables
=====================

The variables birdnet reads, those of Python and its libraries that change what it
does, and those it sets in its processes.

.. _environment-birdnet:

Variables birdnet reads
-----------------------

Each entry says when birdnet reads the variable. A value set in :data:`os.environ`
applies from then on (`When a value takes effect`_).

.. _environment-app-data:

``BIRDNET_APP_DATA``
^^^^^^^^^^^^^^^^^^^^

The app data folder, which holds the model cache, used as given: birdnet adds no
``birdnet`` folder to it. Unset, it is ``birdnet`` in the platform's folder for
application data (:ref:`cache-location`). ``~`` and relative paths work; a relative
path is resolved against the working directory when a process first reads it, and an
empty value means the working directory. Read at import, then whenever birdnet needs a
path in the folder, such as in :func:`~birdnet.load`.

.. versionchanged:: 1.4.0
   A value set after birdnet is imported takes effect.

.. _environment-offline:

``BIRDNET_OFFLINE``
^^^^^^^^^^^^^^^^^^^

Any value but ``0`` or the empty string, ``false`` included, refuses every download. A
load that needs one, because a file is missing or fails its check, raises
``birdnet.utils.downloads.DownloadError`` without a retry, a subclass of
:exc:`ValueError` that is not part of the public API. Current files in the cache load
as usual (:ref:`cache-offline`). Read before each download attempt.

.. versionadded:: 1.5.0

.. _environment-start-method:

``BIRDNET_START_METHOD``
^^^^^^^^^^^^^^^^^^^^^^^^

The start method of birdnet's processes: ``spawn``, ``fork`` or ``forkserver``, on
Windows ``spawn`` only. It takes precedence over
:func:`multiprocessing.set_start_method`; unset or empty, birdnet uses the method your
program fixed, else ``spawn`` (:ref:`processes-start-method`). The value is compared as
written (``Spawn`` is not ``spawn``); one the platform does not offer raises
:exc:`ValueError` (:errmsg:`… is not supported on this platform. Available methods:
…`).

Read when an acoustic session is created, as ``predict`` and the other analysis methods
do, and before each process that :func:`~birdnet.load_custom`,
:func:`~birdnet.inspect_custom_tflite` or a session on a Mac's GPU starts on its own.

.. versionadded:: 1.0.0

.. warning::

   On Linux with Python 3.11 and 3.12, the first process that birdnet starts with
   ``spawn`` fixes the program's global start method to ``fork``, so later sessions and
   checks use ``fork`` while this variable is unset. To stay on ``spawn``, set
   ``BIRDNET_START_METHOD=spawn``, or call ``multiprocessing.set_start_method("spawn")``
   once at the start of your program.

.. _environment-tf-verbose:

``BIRDNET_TF_VERBOSE``
^^^^^^^^^^^^^^^^^^^^^^

Any value but ``0`` or the empty string shows what the native code of TensorFlow and
LiteRT writes to standard error while birdnet imports them or allocates an
interpreter's tensors; otherwise birdnet hides it unless the step fails
(:ref:`logging-native-output`). PyTorch and ONNX Runtime are not affected.

Read where the step runs: in a worker, in the check of :func:`~birdnet.load_custom` or
:func:`~birdnet.inspect_custom_tflite`, or in your process for the geo model, which
predicts the species expected at a location and week, on ``tf`` or ``pb``, for
:func:`~birdnet.load_perch_v2` and for an acoustic ``tf`` model under ``fork``.

.. versionadded:: 1.1.0

.. versionchanged:: 1.6.0
   Covers LiteRT too.

.. _environment-timing:

When a value takes effect
-------------------------

A process that birdnet starts copies an environment as it starts:

* ``spawn`` and ``fork``: your process's environment at that moment. A session's
  processes start when its ``with`` block is entered, which ``predict``, ``encode`` and
  their ``_arrays`` forms do at their start.
* ``forkserver``: the environment your process had when the first ``forkserver``
  process of the program started.

The variables of the temporary folder and ``TF_ENABLE_ONEDNN_OPTS`` count only when set
before their first use in a process: Python reads the first when it first needs that
folder, TensorFlow the second when it is imported.

For one run of a script:

.. code-block:: bash

   BIRDNET_OFFLINE=1 BIRDNET_TF_VERBOSE=1 python analyze.py

In PowerShell, for the rest of the shell session:

.. code-block:: powershell

   $env:BIRDNET_OFFLINE = "1"
   python analyze.py

.. _environment-libraries:

Other variables birdnet uses
----------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 22 50

   * - Variable
     - Read by
     - Effect
   * - ``APPDATA`` (Windows)
     - birdnet, while ``BIRDNET_APP_DATA`` is unset
     - The default app data folder is ``%APPDATA%\birdnet``. Without either variable,
       importing birdnet fails (:ref:`cache-location`).
   * - ``HOME``; ``USERPROFILE`` on Windows
     - :func:`os.path.expanduser`
     - The default app data folder on Linux and macOS is under ``~``, and a leading
       ``~`` of ``BIRDNET_APP_DATA`` is expanded. ``XDG_DATA_HOME`` is not read.
   * - ``TMPDIR``, ``TEMP``, ``TMP``
     - :func:`tempfile.gettempdir`
     - The first that names a writable folder, else a platform folder such as
       ``/tmp``, holds the session logs (:ref:`pipeline-files`), the native output
       birdnet hides and the profile of the CoreML start on a Mac's GPU. On macOS
       ``TMPDIR`` usually names a folder under ``/var/folders``.
   * - ``HTTPS_PROXY``, ``ALL_PROXY``, ``NO_PROXY``, also in lowercase;
       ``REQUESTS_CA_BUNDLE``, ``CURL_CA_BUNDLE``
     - ``requests``, at each download attempt
     - The proxy and the certificate bundle of the downloads
       (`Proxies in the requests documentation
       <https://requests.readthedocs.io/en/latest/user/advanced/#proxies>`_,
       :ref:`hosts <cache-inventory-order>`).
   * - ``TF_ENABLE_ONEDNN_OPTS``
     - TensorFlow, when a process imports it
     - ``0`` turns oneDNN off, which the geo 3.0 SavedModel needs to run on a GPU
       (:ref:`backends-pb`, :ref:`gpus-onednn`).

``NVIDIA_TF32_OVERRIDE`` and ``TF_DETERMINISTIC_OPS`` change the scores of an NVIDIA
GPU; birdnet does not read them (:ref:`gpus-scores`).

.. _environment-set:

Variables birdnet sets
----------------------

birdnet writes these into :data:`os.environ`, and every process started while one is
set inherits it (:ref:`processes-environment`):

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 20 52

   * - Variable
     - Value
     - Where and for how long
   * - ``OPENBLAS_NUM_THREADS``

       Since: :ref:`1.4.0 <changelog-v1-4-0>`
     - ``1``
     - In your process while birdnet starts processes with ``spawn``, if the variable
       is unset; removed afterwards if it still holds ``1``. Not under ``fork`` or
       ``forkserver``.
   * - ``TF_CPP_MIN_LOG_LEVEL``
     - ``3``
     - In each process that loads a model with TensorFlow (``pb``, and ``tf`` with
       ``library="tflite"``): your process for a geo model, and for an acoustic ``tf``
       model under ``fork`` with one device for all workers. A value you set is
       replaced and not restored. ``birdnet-benchmark`` sets it in its own process
       (:ref:`cli-environment`).
   * - ``CUDA_VISIBLE_DEVICES``
     - Empty on the CPU; ``N`` on ``"GPU:N"``, ``0`` on ``"GPU"``
     - In each process that loads a ``pb`` model, replacing the inherited value
       (:ref:`backends-pb`), and it stays set. After a geo model on ``pb`` in your
       process, every process started later inherits it, acoustic workers included.

Restore a variable yourself if a process you start later needs another value.
