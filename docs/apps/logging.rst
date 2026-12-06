Logging
=======

birdnet logs through Python's :mod:`logging` module, to loggers below the logger named
``birdnet``, which has no handler. Each acoustic session also collects the records of
its processes in a log file, which the error of a failed run names.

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

.. code-block:: text

   2026-12-05 00:57:29,545 INFO Got 1 inputs for analysis.

The ``birdnet`` logger does not propagate, so :func:`logging.basicConfig` alone shows
none of its records; set ``birdnet.get_package_logger().propagate = True`` to hand them
to the root logger's handlers instead. Without a handler of yours, Python's last-resort
handler prints records of ``WARNING`` and above to standard error, except those that
pass through a session: the session log takes them, such as the warning about a file
that cannot be read. The records of the producers and workers reach the session log
only, and under ``fork`` also your handlers.

.. _logging-level:

Choose the level
----------------

Set the level, such as ``birdnet.get_package_logger().setLevel(logging.DEBUG)``, before
the session is entered, which the analysis methods do at their start: the processes of
a session keep the level the logger had then. At ``INFO``, the default, birdnet logs
the worker count it chose for ``n_workers=None``, the number of inputs of each run,
warnings for files that cannot be read and, for a process or thread that raised, the
exception with its traceback at ``ERROR``. At ``DEBUG`` every producer and worker
writes several records for each batch.

.. versionchanged:: 1.4.0
   A worker logs its exception with the traceback at ``ERROR``, not at ``DEBUG`` only.

.. _logging-session-logs:

Find and read the session logs
------------------------------

Each acoustic session writes two log files and deletes neither: one while it is open,
and a copy when it is left, both in the folder that :func:`tempfile.gettempdir` returns
(:ref:`pipeline-session-logs` gives their names). The first file is complete once the
session is left. Sessions of the geo model write no log.

.. _logging-open-log:

Open the log of a failed run
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A session has no property with the path of its log, but the message of a failed run
usually ends with it (:ref:`errors-failed-run`), so an "Open log" button can take it
from there:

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

.. code-block:: text

   /var/folders/…/T/birdnet_session_1afb520946265757.log
   00:57:58 MainProcess Got 1 inputs for analysis.
   00:57:58 1afb5-Producer-0 Producer encountered an exception.
   Traceback (most recent call last):

It is the file to attach to a bug report (:ref:`report-a-problem-session-log`).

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

   On Linux and macOS, leaving a session whose log file was removed raises
   :exc:`FileNotFoundError`, and a ``predict`` call that was running loses its result.
   Remove logs only while none of your programs has a session open.

.. _logging-native-output:

Show the native start-up output
-------------------------------

TensorFlow and LiteRT write some lines from native code to standard error as they start,
out of reach of :mod:`logging`. birdnet hides that output and shows it only if the step
fails. To see it, set ``BIRDNET_TF_VERBOSE=1`` before the session is entered
(:ref:`environment-tf-verbose`). This example needs ``birdnet[tf]``:

.. code-block:: python

   import os

   import birdnet

   if __name__ == "__main__":
     # Each worker reads it as it imports the runtime and allocates its tensors.
     os.environ["BIRDNET_TF_VERBOSE"] = "1"
     model = birdnet.load("acoustic", "3.0", "tf")
     result = model.predict("soundscape.wav", n_workers=1)

.. code-block:: text

   INFO: Created TensorFlow Lite XNNPACK delegate for CPU.

.. versionadded:: 1.1.0

.. versionchanged:: 1.6.0
   The start-up output of LiteRT is hidden and shown the same way.
