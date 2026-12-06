Report a problem
================

Report errors, crashes, runs that never end and unexpected results with the `bug report
form <https://github.com/birdnet-team/birdnet/issues/new?template=bug_report.yml>`_ on
GitHub. First search :doc:`/help/troubleshooting` for a distinctive part of the message,
read :doc:`/help/known-limitations`, and try the latest release.

.. _report-a-problem-include:

What to include
---------------

Issues are public: replace folder names that contain your user name before you submit.

.. _report-a-problem-versions:

Versions
^^^^^^^^

Paste the output of this script, which runs where ``import birdnet`` fails:

.. code-block:: python

   import importlib.metadata
   import os
   import platform

   print("Python", platform.python_version(), platform.platform(), platform.machine())
   for name in (
     "birdnet", "numpy", "soundfile", "onnxruntime", "onnxruntime-gpu",
     "onnxruntime-directml", "ai-edge-litert", "tensorflow", "torch",
   ):
     try:
       print(name, importlib.metadata.version(name))
     except importlib.metadata.PackageNotFoundError:
       print(name, "not installed")
   try:
     import soundfile

     print("libsndfile", soundfile.__libsndfile_version__)
   except (ImportError, OSError) as error:
     print("soundfile cannot be imported:", repr(error))
   print({k: v for k, v in os.environ.items() if k.startswith("BIRDNET_")})

Add your install command and, for a checkout, its commit: an editable install reports
the version it was installed with. For a GPU problem, add the output of
:ref:`gpus-install-check`.

A minimal script
^^^^^^^^^^^^^^^^

The shortest script that shows the problem, with its imports and the main guard. Pass
the settings that matter even where they are the default: ``n_workers=None`` can pick
another count on another machine. Use :ref:`the example recording
<quickstart-example-recording>` if it shows the problem; otherwise add what
``print(soundfile.info(path))`` prints. For a custom TFLite classifier, add what
:func:`~birdnet.inspect_custom_tflite` returns.

.. _report-a-problem-session-log:

The traceback and the session log
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Paste the full traceback. A failed analysis names its session log after
:errmsg:`Please check the logs: …`: attach that file. For a run that never ends, attach
the newest ``birdnet_session_*.log`` in the folder that :func:`tempfile.gettempdir`
returns (:ref:`pipeline-session-logs`).

The start-up output of the runtimes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a crash on the ``tf`` or ``pb`` backend, or a GPU that TensorFlow does not find,
include what the script writes to standard error with ``BIRDNET_TF_VERBOSE=1``; without
it, a crash loses that output (:ref:`environment-tf-verbose`):

.. code-block:: bash

   BIRDNET_TF_VERBOSE=1 python repro.py 2> stderr.txt

Other requests
--------------

* A new feature: the `feature request form
  <https://github.com/birdnet-team/birdnet/issues/new?template=feature_request.yml>`_.
* A security problem: report it privately, as :repo:`SECURITY.md` describes.
* A question these pages do not answer: a blank issue from the `list of forms
  <https://github.com/birdnet-team/birdnet/issues/new/choose>`_.
* Without a GitHub account: `ccb-birdnet@cornell.edu <mailto:ccb-birdnet@cornell.edu>`_.
