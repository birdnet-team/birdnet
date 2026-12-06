Environment variables
=====================

birdnet reads four environment variables of its own, depends on a few more that Python
and its libraries read, and sets three in the processes it runs in. This page lists
each of them with its values, when it is read and what it does, and links the page that
explains it in full.

.. _environment-birdnet:

Variables birdnet reads
-----------------------

birdnet reads each of these variables at the moments its section names, so a value set
in :data:`os.environ` while your program runs applies from the next such moment on. For
the processes birdnet starts, see `When a value takes effect`_.

.. _environment-app-data:

``BIRDNET_APP_DATA``
^^^^^^^^^^^^^^^^^^^^

The app data folder, which holds the model cache. birdnet uses the path as given and
adds no ``birdnet`` folder to it. While the variable is unset, the folder is
``birdnet`` in the platform's folder for application data
(:ref:`location of the model cache <cache-location>`).

The value is a folder path; ``~`` and relative paths work. A relative path is resolved
against the working directory the first time a process reads that value, and an empty
value means the working directory.

birdnet reads the variable once when it is imported, then whenever it needs a path in
the folder, such as in :func:`~birdnet.load`.

.. versionchanged:: 1.4.0
   A value set after birdnet is imported takes effect.

.. _environment-offline:

``BIRDNET_OFFLINE``
^^^^^^^^^^^^^^^^^^^

Any value but ``0`` or the empty string, ``false`` included, makes birdnet refuse every
download. A load that would download a file, because the file is missing or fails its
check, raises ``birdnet.utils.downloads.DownloadError`` without a retry, or an
:exc:`OSError` such as :exc:`PermissionError` in a cache it cannot write to; current
files in the cache load as usual (:ref:`offline mode <cache-offline>`).
``DownloadError`` is a subclass of :exc:`ValueError` and not part of the public API.

birdnet reads the variable before each download attempt.

.. versionadded:: 1.5.0

.. _environment-start-method:

``BIRDNET_START_METHOD``
^^^^^^^^^^^^^^^^^^^^^^^^

The start method of birdnet's processes: ``spawn``, ``fork`` or ``forkserver``, on
Windows ``spawn`` only. It takes precedence over a method your program fixed with
:func:`multiprocessing.set_start_method`. While it is unset or empty, birdnet uses that
method, else ``spawn`` (:ref:`processes-start-method`).

The value is compared as written: ``Spawn`` is not ``spawn``. A value that
:func:`multiprocessing.get_all_start_methods` does not list raises a :exc:`ValueError`
where birdnet reads it, which says :errmsg:`… is not supported on this platform.
Available methods: …`

birdnet reads the variable when an acoustic session is created, which ``predict`` and
the other analysis methods also do, and before each process that
:func:`~birdnet.load_custom`, :func:`~birdnet.inspect_custom_tflite` or a session on a
Mac's GPU starts on its own.

.. versionadded:: 1.0.0

.. warning::

   On Linux with Python 3.11 and 3.12, the first process that birdnet starts with
   ``spawn`` fixes the program's global start method to ``fork``. While
   ``BIRDNET_START_METHOD`` is unset, every later session in the same program, and
   every later check of :func:`~birdnet.load_custom` and
   :func:`~birdnet.inspect_custom_tflite`, then uses ``fork``. To stay on ``spawn``, set
   ``BIRDNET_START_METHOD=spawn``, or call ``multiprocessing.set_start_method("spawn")``
   once at the start of your program (:ref:`processes-start-method`).

.. _environment-tf-verbose:

``BIRDNET_TF_VERBOSE``
^^^^^^^^^^^^^^^^^^^^^^

Any value but ``0`` or the empty string lets through what the native code of
TensorFlow and LiteRT writes to standard error while birdnet imports them or allocates
an interpreter's tensors. Otherwise birdnet hides that output and writes it there only
if the step fails (:ref:`logging-native-output`). PyTorch and ONNX Runtime are not
affected.

birdnet reads the variable at each of these steps, in the process where the step runs:

* a worker;
* the process of a check that :func:`~birdnet.load_custom` or
  :func:`~birdnet.inspect_custom_tflite` starts;
* your process: for the geo model, which predicts the species expected at a location
  and week, on ``tf`` or ``pb``; in :func:`~birdnet.load_perch_v2`; and under ``fork``
  for an acoustic ``tf`` model, which your process loads for the workers.

.. versionadded:: 1.1.0

.. versionchanged:: 1.6.0
   Covers LiteRT too.

.. _environment-timing:

When a value takes effect
-------------------------

Each process reads its own environment. A process that birdnet starts gets a copy of an
environment as it starts, so set a value meant for it before then. Which environment it
copies depends on the start method:

* ``spawn`` and ``fork``: your process's environment at that moment. The processes of a
  session start when its ``with`` block is entered, which ``predict``, ``encode`` and
  their ``_arrays`` forms do at their start.
* ``forkserver``: the environment of the fork server, which keeps the environment your
  process had when the first ``forkserver`` process of the program started. A later
  change in your process does not reach it.

Two kinds of variable count only when they are set before their first use in a process:

* the variables of the temporary folder, which Python reads the first time it needs
  that folder;
* ``TF_ENABLE_ONEDNN_OPTS``, which has to be set before TensorFlow is imported.

To set a variable for one run of your script ``analyze.py``, write it before the
command in bash or zsh:

.. code-block:: bash

   BIRDNET_OFFLINE=1 BIRDNET_TF_VERBOSE=1 python analyze.py

In PowerShell, set it for the rest of the shell session first:

.. code-block:: powershell

   $env:BIRDNET_OFFLINE = "1"
   python analyze.py

In a script, set it in :data:`os.environ` before the call that reads it. This script
sets ``BIRDNET_TF_VERBOSE`` before ``predict`` starts its worker, so the worker shows
the native output of TensorFlow Lite. It needs TensorFlow (``birdnet[tf]``):

.. code-block:: python

   import os

   import birdnet

   if __name__ == "__main__":
     # The worker starts in predict() with a copy of this environment.
     os.environ["BIRDNET_TF_VERBOSE"] = "1"
     model = birdnet.load("acoustic", "3.0", "tf")
     result = model.predict("soundscape.wav", n_workers=1)
     print(result.n_inputs, "recording analyzed")

On an Apple M1 the worker writes the first line, which birdnet hides without the
variable:

.. code-block:: text

   INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
   1 recording analyzed

.. _environment-libraries:

Other variables birdnet uses
----------------------------

These variables are not birdnet's own, but they change where birdnet writes, how it
downloads and whether a model runs on a GPU:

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
       importing birdnet fails (:ref:`location of the model cache <cache-location>`).
   * - ``HOME``; ``USERPROFILE`` on Windows
     - :func:`os.path.expanduser`
     - The default app data folder on Linux and macOS is under ``~``, and a ``~`` at
       the start of ``BIRDNET_APP_DATA`` is expanded. birdnet does not read
       ``XDG_DATA_HOME``.
   * - ``TMPDIR``, ``TEMP``, ``TMP``
     - :func:`tempfile.gettempdir`
     - The temporary folder is the first of them that names a folder Python can write
       to, else a folder of the platform such as ``/tmp``. It holds:

       * the session logs, except the one that ``show_stats="benchmark"`` moves to its
         benchmark folder (:ref:`pipeline-files`);
       * the temporary file that holds the native output birdnet hides;
       * the profile of the CoreML start on a Mac's GPU.

       On macOS ``TMPDIR`` usually names a folder of the user under ``/var/folders``,
       so the logs are there, not in ``/tmp``. A process started without these
       variables uses ``/tmp`` on macOS too.
   * - ``HTTPS_PROXY``, ``ALL_PROXY``, ``NO_PROXY``, also in lowercase;
       ``REQUESTS_CA_BUNDLE``, ``CURL_CA_BUNDLE``
     - ``requests``, at each download attempt
     - The proxy and the certificate bundle of the downloads, as observed with
       ``requests`` 2.34.2 (`Proxies in the requests documentation
       <https://requests.readthedocs.io/en/latest/user/advanced/#proxies>`_). The
       model cache page lists the hosts under
       :ref:`Order and hosts <cache-inventory-order>`.
   * - ``TF_ENABLE_ONEDNN_OPTS``
     - TensorFlow, when a process imports it
     - ``0`` turns TensorFlow's oneDNN optimizations off. Where they are on, the geo
       3.0 SavedModel cannot run on a GPU, and the :exc:`RuntimeError` birdnet raises
       then names this variable. :ref:`The backends reference <backends-pb>` says
       where they are on, :ref:`the GPU guide <gpus-onednn>` where to set the
       variable.

To see the temporary folder that Python picks on a machine, print it with the same
interpreter:

.. code-block:: bash

   python -c "import tempfile; print(tempfile.gettempdir())"

Two more variables change how an NVIDIA GPU computes, and so its scores:
``NVIDIA_TF32_OVERRIDE``, which NVIDIA's cuDNN and cuBLAS read, and TensorFlow's
``TF_DETERMINISTIC_OPS``. birdnet does not read them; :ref:`the GPU guide <gpus-scores>`
says when to set them.

.. _environment-set:

Variables birdnet sets
----------------------

birdnet writes three variables into :data:`os.environ` of a process. A process started
while one of them is set inherits it, as `When a value takes effect`_ describes.
:ref:`Processes and the main guard <processes-environment>` sums up what they mean for
an application that starts processes of its own.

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
       is unset; removed afterwards if it still holds ``1``. A value you set is kept.
       Not set under ``fork`` or ``forkserver``.
   * - ``TF_CPP_MIN_LOG_LEVEL``
     - ``3``
     - In each process that loads a model with TensorFlow: the ``pb`` backend, and the
       ``tf`` backend with ``library="tflite"``. That is your process for a geo model
       on these backends, and for an acoustic ``tf`` model under ``fork`` with one
       device for all workers, which your process loads for them. A value you set is
       replaced and not restored.
   * - ``CUDA_VISIBLE_DEVICES``
     - Empty on the CPU; ``N`` on ``"GPU:N"``, ``0`` on ``"GPU"``
     - In each process that loads a ``pb`` model, replacing the value it inherited
       (:ref:`backends-pb`). It stays set. For a geo model on ``pb`` that is your
       process, so every process started later with ``spawn`` or ``fork``, the workers
       of an acoustic analysis included, inherits it.

The ``birdnet-benchmark`` command sets ``TF_CPP_MIN_LOG_LEVEL`` to ``3`` in its own
process as it starts, so every process it starts inherits that value
(:ref:`birdnet-benchmark: logging and environment <cli-environment>`).

The geo model runs in your process, so after a session on ``pb`` the two TensorFlow
variables remain in your environment. This script needs TensorFlow
(``birdnet[tf]``):

.. code-block:: python

   import os

   import birdnet

   names = ["CUDA_VISIBLE_DEVICES", "TF_CPP_MIN_LOG_LEVEL"]
   model = birdnet.load("geo", "3.0", "pb")
   print("Before:", [os.environ.get(name) for name in names])
   model.predict(42.5, -76.45, week=16)
   print("After: ", [os.environ.get(name) for name in names])

Started without either variable, it prints:

.. code-block:: text

   Before: [None, None]
   After:  ['', '3']

Restore a variable yourself if a process you start later needs another value.
