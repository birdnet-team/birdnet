Error handling
==============

birdnet raises Python's built-in exception types and exports no exception class, so
catch the built-in types. Wrong arguments and inputs raise :exc:`ValueError` or
:exc:`TypeError` before anything runs, and an acoustic analysis that fails once it runs
raises :exc:`RuntimeError`. :doc:`/help/troubleshooting` lists the messages.

.. _errors-phases:

Catch errors by phase
---------------------

A failed download raises a subclass of :exc:`ValueError` (:ref:`downloads-errors`).

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 56 22

   * - Phase
     - Raises
     - Afterwards
   * - ``import birdnet``
     - :exc:`OSError` from soundfile, when it finds no libsndfile
       (:ref:`installation-libsndfile`).
     - Nothing is imported.
   * - Loading: :func:`~birdnet.load`, :func:`~birdnet.load_custom`,
       :func:`~birdnet.load_perch_v2`
     - :exc:`ValueError` for an argument, a missing runtime, a custom file that fails
       its checks or a failed download; :exc:`RuntimeError` for a TensorFlow version the
       model does not accept or a file that fails its checksum; :exc:`OSError` for
       network and file errors (:ref:`loading-download-errors`).
     - No model is returned.
   * - Creating a session: ``predict_session``, ``encode_session``, and the start of
       ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays``
     - :exc:`TypeError` or :exc:`ValueError` for a parameter of the wrong type, out of
       range or in conflict with the backend, a label the model does not have, or a
       species list that cannot be read.
     - No process has started.
   * - Entering a session: ``with session:``
     - :exc:`RuntimeError` when the session is already open, the main guard is missing
       (:ref:`processes-main-guard`) or the model does not start on a Mac's GPU
       (:ref:`mac-gpu-failures`).
     - The block does not run.
   * - Checking the inputs of a run
     - :exc:`ValueError` for an input that does not exist or has no supported suffix,
       :exc:`RuntimeError` for more files than ``max_n_files`` or a session that is not
       open.
     - The session can run again.
   * - A run
     - :exc:`RuntimeError` (`Read a failed analysis`_).
     - Leave the ``with`` block before the next run.
   * - Exporting or saving a result
     - :exc:`ValueError` for a wrong suffix or option, :exc:`LookupError` for an
       unknown ``encoding``, :exc:`OSError` from the file system.
     - A CSV file can be left empty or incomplete.

The analysis methods run a session of their own, so a :exc:`ValueError` or
:exc:`TypeError` from them means that nothing ran. The folder ``results`` must exist:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     try:
       model = birdnet.load("acoustic", "3.0", "onnx")
     except (ValueError, OSError, RuntimeError) as error:
       raise SystemExit(f"The model could not be loaded: {error}") from error

     try:
       result = model.predict("soundscape.wav")
     except (ValueError, TypeError) as error:
       # Raised before any process started: the call or an input is wrong.
       raise SystemExit(f"Invalid input or setting: {error}") from error
     except RuntimeError as error:
       # The analysis could not start, failed or was cancelled.
       raise SystemExit(f"The analysis failed:\n{error}") from error

     try:
       result.to_csv("results/detections.csv")
     except (ValueError, OSError) as error:
       raise SystemExit(f"The detections could not be saved: {error}") from error

The geo model, which predicts the species expected at a location and week, runs in your
process and raises :exc:`ValueError` or :exc:`TypeError` for a parameter, a location or
a week (:ref:`api-geo-check-order`). A model whose file was deleted after loading
raises an :exc:`AssertionError` without a message when a session is created: load it
again.

.. _errors-failed-run:

Read a failed analysis
----------------------

A run that fails or is cancelled raises :exc:`RuntimeError`. Its message usually has
two parts, separated by a blank line: what happened, and
:errmsg:`Analysis was cancelled. Please check the logs: …` with the path of the session
log (:ref:`logging-open-log`). What happened takes one of these shapes, and the
exception's ``__cause__`` tells them apart:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 24 50 26

   * - What failed
     - Message before the blank line
     - ``__cause__``
   * - A process of the session died
     - :errmsg:`Pipeline process '…' exited unexpectedly with exit code … before it
       finished its work.` with advice for the exit code, or :errmsg:`Pipeline process
       '…' has already shut down, so this session can no longer run.`
     - A :exc:`ChildProcessError` with the same text
   * - A process of the session raised
     - :errmsg:`Pipeline process '…' failed: …` and the type and message of its
       exception
     - ``None``
   * - A thread of your process raised, such as a callback
     - The class name and message of the exception
     - The exception
   * - :meth:`~birdnet.AcousticSessionBase.cancel`
     - Nothing: the message is the last line alone
     - ``None``

.. versionchanged:: 1.4.0
   The message carries the type and message of an exception raised in a process of
   the session, and starts with an exception raised in your process, which is also its
   cause. Both ended with the last line alone before.

This script makes a producer fail with an array of one channel:

.. code-block:: python

   import numpy as np

   import birdnet


   def show(error: RuntimeError) -> None:
     description, _, last_line = str(error).rpartition("\n\n")
     print("description:", description)
     print("cause:", repr(error.__cause__))
     print("last line:", last_line)


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     # A 2-D array needs at least two channels; this one has one.
     audio = np.zeros((96_000, 1), dtype=np.float32)
     try:
       model.predict_arrays((audio, 32_000))
     except RuntimeError as error:
       show(error)

.. code-block:: text

   description: Pipeline process '2b541-Producer-0' failed: ValueError: 2-D audio data must have more than one channel, got 1.
   cause: None
   last line: Analysis was cancelled. Please check the logs: /var/folders/…/T/birdnet_session_2b5417c3b4d5ff8c.log

To show the error to a user, show the part before the blank line and offer the session
log.

* **A process that raised** sends its exception as text, so it cannot be caught by its
  class; the session log keeps the traceback.
* **Your callbacks.** An exception from ``progress_callback``, or an :exc:`Exception`
  from ``on_file_complete``, cancels the run and becomes its ``__cause__``. A
  :exc:`SystemExit` from ``on_file_complete`` makes the run wait forever
  (:ref:`per-file-results-errors`).
* **A cancel** gives the last line alone as the message, and so can a failure that
  records no cause: keep a flag that says your code called ``cancel()``
  (:ref:`progress-cancel`).

.. _errors-process-died:

A process that died
^^^^^^^^^^^^^^^^^^^

The exit code in the message says how the process ended:

* ``0``: it exited on its own, usually because the session was cancelled or closed and
  is being run again.
* ``1``: most likely it raised before it could report, with the traceback on standard
  error, or the main guard is missing (:ref:`processes-main-guard`).
* Any other code: a kill from outside, such as by the out-of-memory killer, or a crash
  in native code. Try a lower ``n_workers`` or ``batch_size``. A negative code is the
  signal that ended the process: ``-9`` is ``SIGKILL``.

A last message of a process that does not arrive in time also fails the run
(:ref:`pipeline-limits`).

.. _errors-first-run:

Check the device at startup
---------------------------

Entering a session starts the workers without waiting for them, so a model that a
worker cannot load, such as on a GPU its runtime cannot use, fails the first run and not
the ``with`` statement. To find out at startup, run one segment of silence on the
device:

.. code-block:: python

   import numpy as np

   import birdnet

   # One segment of silence at the model's sample rate.
   SILENCE = (np.zeros(96_000, dtype=np.float32), 32_000)


   def device_works(model: birdnet.AcousticModelV3_0, device: str) -> bool:
     try:
       with model.predict_session(device=device, n_workers=1) as session:
         session.run_arrays(SILENCE)
     except (ValueError, RuntimeError) as error:
       print(f"{device} cannot be used: {error}")
       return False
     return True


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     device = "GPU" if device_works(model, "GPU") else "CPU"
     print("analyzing on", device)

The check catches a device the backend refuses and a model that a worker cannot load.
:ref:`Troubleshooting <troubleshooting-gpus>` lists the errors of each runtime. Under the ``fork``
start method, entering raises when your process cannot load the model it shares with
the workers, and the producers it had started remain until your process ends.

.. _errors-session-state:

Use a session inside its block
------------------------------

A session refuses a call that its state does not allow with :exc:`RuntimeError`
(:ref:`api-sessions-state-errors`). After a run that failed or was cancelled, and after
``cancel()`` or ``end()``, leave the block and enter the session again before the next
run (:ref:`sessions-recover`).

.. versionchanged:: 1.7.0
   ``run`` and ``run_arrays`` outside the block and entering an open session raise
   :exc:`RuntimeError`, for the geo sessions too; they raised an
   :exc:`AssertionError` without a message before.

.. _errors-unreadable-files:

Find files that could not be read
---------------------------------

A file that libsndfile cannot open, such as an empty file, does not raise: the run logs
a warning in the session log and lists the file in
:attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`
(:ref:`results-unreadable`). A file whose header reads but whose audio cannot be
decoded, such as a FLAC file with damaged frames, fails the whole run without naming
the file. Find such files before a long run:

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
