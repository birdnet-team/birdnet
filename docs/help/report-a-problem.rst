Report a problem
================

Report errors, crashes, runs that never end and results you did not expect on GitHub,
with what lets the maintainers run what you ran. :ref:`The last section
<report-a-problem-send>` also says where questions, feature requests and security
problems go.

Check the known causes first
----------------------------

Before you open an issue:

* search :doc:`/help/troubleshooting` for a distinctive part of the error message;
* read :doc:`/help/known-limitations` and, after an upgrade,
  :doc:`/get-started/upgrading`;
* rule out the four causes the bug report form names: a download that the network
  broke off (:ref:`cache-downloads`), a missing libsndfile
  (:ref:`installation-libsndfile`), a backend that needs TensorFlow used without it
  (:ref:`installation-extras`) and a script that calls birdnet outside
  ``if __name__ == "__main__":`` (:ref:`processes-main-guard`);
* try the latest release, and search the `open and closed issues
  <https://github.com/birdnet-team/birdnet/issues?q=is%3Aissue>`_.

.. _report-a-problem-include:

Collect the details
-------------------

Collect these before you open the form.

.. _report-a-problem-versions:

Print the versions
^^^^^^^^^^^^^^^^^^

Run this script and paste its output. It does not import birdnet, so it also runs where
``import birdnet`` fails:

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

Add your install command, such as ``pip install "birdnet[tf]"``, and for a checkout of
the repository its commit: an editable install reports the version it was installed
with. For a GPU problem, add the output of the script in :ref:`gpus-install-check`.

.. _report-a-problem-script:

Write a minimal script
^^^^^^^^^^^^^^^^^^^^^^

Cut your program down to the shortest script that still shows the problem, with its
imports and the main guard (:ref:`processes-main-guard`). Pass the settings that matter,
even where they are the default: ``n_workers=None`` can pick another count on another
machine (:ref:`performance-default-workers`).

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx", precision="fp32")
     result = model.predict("soundscape.wav", device="CPU", n_workers=1, batch_size=1)
     print(result.to_dataframe().head())

Use the example recording (:ref:`quickstart-example-recording`) if it shows the problem.
Otherwise describe your recording with what ``print(soundfile.info(path))`` prints. For
a custom TFLite classifier, add what :func:`~birdnet.inspect_custom_tflite` returns.

.. _report-a-problem-session-log:

Add the error and the session log
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Paste the full traceback, with both :ref:`parts of the message <errors-failed-run>` of a
failed analysis. That message usually ends with the path of the session log,
after :errmsg:`Please check the logs: …`: attach that file. It holds the traceback of a
process of the session that raised, and a warning for each file that could not be read.

For an acoustic analysis that never ends, or an error you no longer have, attach the
newest ``birdnet_session_*.log`` in the folder that :func:`tempfile.gettempdir` returns
(:ref:`pipeline-session-logs`): usually ``/tmp`` on Linux, a folder under
``/var/folders`` on macOS and the folder that ``%TEMP%`` names on Windows. With
``show_stats="benchmark"`` an open session logs to its benchmark folder instead, at the
path it printed after :errmsg:`Writing logs to: …`.

.. _report-a-problem-start-up-output:

Show the start-up output of the runtimes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a crash on the ``tf`` or ``pb`` backend, or a GPU that TensorFlow does not find, run
the minimal script again with ``BIRDNET_TF_VERBOSE=1`` and include what it writes to
standard error:

.. code-block:: bash

   BIRDNET_TF_VERBOSE=1 python repro.py 2> stderr.txt

In PowerShell, set the variable first with ``$env:BIRDNET_TF_VERBOSE = "1"``. Without
the variable, birdnet shows the start-up output of TensorFlow and LiteRT only when a
step raises, so a crash loses it (:ref:`environment-tf-verbose`).

.. _report-a-problem-send:

Send the report
---------------

Open the `bug report form
<https://github.com/birdnet-team/birdnet/issues/new?template=bug_report.yml>`_ on GitHub
(it needs an account) and paste what you collected into its fields. Issues are public,
and tracebacks, session logs and the output of the scripts can contain folder names
with your user name: replace what you do not want to share before you submit.

These take another route:

* A new feature or a change of behavior: use the `feature request form
  <https://github.com/birdnet-team/birdnet/issues/new?template=feature_request.yml>`_.
* A security problem: report it privately, as :repo:`SECURITY.md` describes, not in an
  issue.
* A question that this documentation and :doc:`/help/faq` do not answer: open a blank
  issue from the `list of forms
  <https://github.com/birdnet-team/birdnet/issues/new/choose>`_.
* Without a GitHub account: write to `ccb-birdnet@cornell.edu
  <mailto:ccb-birdnet@cornell.edu>`_ with the same details.
