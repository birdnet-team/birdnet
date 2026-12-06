Logging
=======

birdnet logs through Python's :mod:`logging` module, to loggers below the logger named
``birdnet``, which has no handler. Each acoustic session also collects the records of
its processes in a log file, which the error of a failed run names. This page shows how
to see the records, read the session logs, and show the native start-up output of
TensorFlow and LiteRT.

.. _logging-see-records:

See birdnet's records
---------------------

Add a handler to the logger that :func:`birdnet.get_package_logger` returns:

.. code-block:: python

   import logging

   import birdnet

   if __name__ == "__main__":
     handler = logging.StreamHandler()
     handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
     birdnet.get_package_logger().addHandler(handler)

     model = birdnet.load("acoustic", "3.0", "onnx")
     # The default n_workers=None would first log the count it chose.
     result = model.predict("soundscape.wav", n_workers=1)

It printed to standard error:

.. code-block:: text

   2026-12-05 00:57:29,545 INFO Got 1 inputs for analysis.

Importing birdnet sets the ``birdnet`` logger to ``INFO``, turns its ``propagate`` off
and adds no handler, so :func:`logging.basicConfig` alone shows none of its records. To
hand them to the root logger's handlers instead, set
``birdnet.get_package_logger().propagate = True``.

While the ``birdnet`` logger has no handler, Python's last-resort handler prints the
records of ``WARNING`` and above to standard error as the bare message, and drops the
rest. That is how the warnings about retried downloads (:ref:`cache-downloads`), also
while a download callback is registered (:ref:`downloads-register`), and the repaired
Polish 2.4 labels (:ref:`species-lists-fallbacks`) reach the console.

.. _logging-where:

Know where each record goes
---------------------------

Where a record ends up depends on the process that logs it and on its logger:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 55 45

   * - Logged by
     - Reaches
   * - Your process, outside a session: loading, downloads, the choice of
       ``n_workers``, the start of a session on a Mac's GPU
     - Your handler; without one, standard error for ``WARNING`` and above
   * - Your process, through a session: each run, the session's threads
       (:ref:`pipeline-stages`), leaving the session
     - The session log and your handler
   * - The producers, workers and performance tracker of a session
     - The session log; under ``fork`` also the handlers your process had when they
       started

The last-resort handler never prints a record that passes through a session, because
the session's own handler takes it: without a handler of yours, the warning about a
file that cannot be read is in the session log only. A few records of the session's
processes, such as the hidden native output (`Show the native start-up output`_),
bypass the session: they reach no file, reach your handler only under ``fork``, and
otherwise reach standard error if they are ``WARNING`` or above.

.. _logging-level:

Choose the level
----------------

Set the level, such as ``birdnet.get_package_logger().setLevel(logging.DEBUG)``, before
the session is entered, which ``predict`` and the other analysis methods do at their
start. The processes of a session keep the level the logger had then; the records of
your process follow its level at the time they are logged.

At ``INFO``, the default, birdnet logs:

* the worker count it chose for ``n_workers=None`` (:ref:`performance-default-workers`);
* the number of inputs of each run (:errmsg:`Got … inputs for analysis.`);
* how many of the model's steps CoreML takes, when a session on a Mac's GPU is entered
  (:ref:`mac-gpu-session-start`);
* the unpacking of a downloaded archive.

A session log at ``INFO`` therefore holds one line for each run without problems, plus
two warnings for each file that cannot be read (one from the file analyzer thread of
your process, one from the producer) and, for a process or thread that raised, the
exception with its traceback at ``ERROR``.

.. versionchanged:: 1.4.0
   A worker logs its exception with the traceback at ``ERROR``, not at ``DEBUG`` only.

At ``DEBUG`` every producer and worker writes several records for each batch: one run
of BirdNET 3.0 on ``onnx`` over the example recording with one worker left more than
450 lines on an Apple M1, against one at ``INFO``.

.. _logging-session-logs:

Find and read the session logs
------------------------------

Each acoustic session writes two log files and deletes neither: one while it is open,
and a copy when it is left. :ref:`The pipeline reference <pipeline-session-logs>` gives
their names and says which of them entering the same session object again overwrites.
Both are in the folder that :func:`tempfile.gettempdir` returns
(:ref:`environment-libraries`), on macOS usually under ``/var/folders``, not ``/tmp``;
with ``show_stats="benchmark"`` the first one is in the session's benchmark folder.
Sessions of the geo model, which predicts the species expected at a location and week,
write no log.

Each line holds the time without a date, the name of the process that logged the record
(``MainProcess`` for yours, :ref:`pipeline-names`) and the message, not the level. A
traceback follows its line, as the example in the next section shows.

**Completeness.** The log writer, a thread of your process, writes the first file. It
holds records back until one of ``WARNING`` or above arrives, none has arrived for
0.1 s, or the session is left, so the file is complete once the session is left, unless
the writer was given up. Two warnings that leaving a session can log, about a log writer
or a queue reader that is still blocked (:ref:`pipeline-limits`), come after the writer
has stopped or been given up, so they reach your handler only
(:ref:`Troubleshooting <troubleshooting-failed-run>` quotes them).

**File mode.** On Linux and macOS the files get the mode that the umask of your process
allows: ``0644`` under the common umask ``022``.

.. _logging-open-log:

Open the log of a failed run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A session has no property with the path of its log. The message of a failed run usually
ends with the path, after :errmsg:`Please check the logs: …` (:ref:`errors-failed-run`),
so an "Open log" button can take it from there:

.. code-block:: python

   import re
   from pathlib import Path

   import numpy as np

   import birdnet

   LOG_PATH = re.compile(r"Please check the logs: (.+)\Z")


   def session_log(error: RuntimeError) -> Path | None:
     match = LOG_PATH.search(str(error))
     return Path(match.group(1)) if match else None


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # A 2-D array needs at least two channels; this one has one.
     audio = np.zeros((96_000, 1), dtype=np.float32)
     try:
       model.predict_arrays((audio, 32_000), n_workers=1)
     except RuntimeError as error:
       log = session_log(error)
       print(log)
       print(*log.read_text(encoding="utf-8").splitlines()[:3], sep="\n")

On macOS it printed:

.. code-block:: text

   /var/folders/…/T/birdnet_session_1afb520946265757.log
   00:57:58 MainProcess Got 1 inputs for analysis.
   00:57:58 1afb5-Producer-0 Producer encountered an exception.
   Traceback (most recent call last):

``predict_arrays`` has left its session when the error reaches your code, so the file
is complete; it is the file to attach to a bug report
(:ref:`report-a-problem-session-log`). ``session_log`` returns ``None`` for an error
without the path, such as one raised before a run started.

.. _logging-clean-up:

Remove old logs
^^^^^^^^^^^^^^^

This script removes the session logs in the temporary folder that have not changed for
a week:

.. code-block:: python

   import tempfile
   import time
   from pathlib import Path

   week_ago = time.time() - 7 * 24 * 3600
   for log in Path(tempfile.gettempdir()).glob("birdnet_session_*.log"):
     try:
       if log.stat().st_mtime < week_ago:
         log.unlink()
     except OSError:
       pass  # Removed meanwhile, or not yours to remove.

.. warning::

   On Linux and macOS, leaving a session whose first file was removed raises
   :exc:`FileNotFoundError`: a ``predict`` call that was running loses its result, and
   the session object cannot be entered again. A session that logs nothing for a week
   leaves its file unchanged, so remove logs only while none of your programs has a
   session open.

.. _logging-native-output:

Show the native start-up output
-------------------------------

TensorFlow and LiteRT write some lines from native code to standard error as they are
imported and as an interpreter allocates its tensors, out of reach of :mod:`logging`.
birdnet catches that output in a temporary file and writes it to standard error if the
step fails. Otherwise it logs the output at ``DEBUG`` on the ``birdnet`` logger, which
in a worker started with ``spawn``, birdnet's default, has no handler, so it is lost.

To see it, set ``BIRDNET_TF_VERBOSE=1`` before the session is entered, in your program
or in the shell; :ref:`its entry <environment-tf-verbose>` gives the values and when
each process reads it. This example runs the ``tf`` backend with TensorFlow
(``birdnet[tf]``):

.. code-block:: python

   import os

   import birdnet

   if __name__ == "__main__":
     # Each worker reads it as it imports the runtime and allocates its tensors.
     os.environ["BIRDNET_TF_VERBOSE"] = "1"
     model = birdnet.load("acoustic", "3.0", "tf")
     result = model.predict("soundscape.wav", n_workers=1)

With TensorFlow 2.21.0 on an Apple M1, the worker printed this line to standard error,
which birdnet hides without the variable:

.. code-block:: text

   INFO: Created TensorFlow Lite XNNPACK delegate for CPU.

birdnet hides nothing where it cannot redirect the output: when ``sys.stderr`` is
missing, as under ``pythonw.exe``, or no temporary file can be created. It does not
redirect what TensorFlow writes after these steps, nor the output of PyTorch and ONNX
Runtime. The variable does not change ``TF_CPP_MIN_LOG_LEVEL``, which birdnet sets to
``3`` in a process that loads a model with TensorFlow (:ref:`environment-set`).

.. versionadded:: 1.1.0

.. versionchanged:: 1.6.0
   The start-up output of LiteRT is hidden and shown the same way.
