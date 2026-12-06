Error handling
==============

birdnet raises Python's built-in exception types or subclasses of them. Most wrong
arguments and inputs are refused with :exc:`ValueError` or :exc:`TypeError` before
anything is analyzed. An acoustic analysis that fails once it runs raises
:exc:`RuntimeError` in one of three shapes: two keep the root cause in ``__cause__``,
one in its message only. This page says what each phase raises, what is still usable
afterwards and how to reach the root cause; :doc:`/help/troubleshooting` lists the
messages themselves.

.. _errors-phases:

Catch errors by phase
---------------------

birdnet exports no exception class. The few it defines derive from a built-in type and
live in modules outside the public API, such as
``birdnet.utils.downloads.DownloadError``, a :exc:`ValueError`, and
``birdnet.core.coreml.CoreMLError``, a :exc:`RuntimeError`, so catch the built-in
types, and tell a failed download apart as :ref:`Download progress <downloads-errors>`
shows. Each phase raises these:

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
     - * :exc:`ValueError`: an argument value it does not accept, a runtime that is
         not installed, a custom file that fails its checks, a download that fails or
         that ``BIRDNET_OFFLINE`` refuses.
       * :exc:`RuntimeError`: an installed TensorFlow whose version the geo 3.0 ``tf``
         model or Perch v2 does not accept, ``library="litert"`` with the geo 3.0
         ``tf`` model, a file that fails its checksum or label check.
       * :exc:`OSError`: Perch v2 on an Intel Mac, network and file errors of a
         download (:ref:`loading-download-errors`).
       * :exc:`TypeError`, from Python: an argument passed by name that is
         positional-only, or the reverse.

       What your download progress callback raises passes through unchanged, except
       on a ``"failed"`` event (:ref:`downloads-cancel`).
     - No model is returned.
   * - Creating a session: ``predict_session``, ``encode_session``, and the start of
       ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays``
     - * :exc:`TypeError`: a parameter of the wrong type.
       * :exc:`ValueError`: a parameter out of range or in conflict with another one
         or with the backend, such as a ``device`` other than ``"CPU"`` for the ``tf``
         backend, or a GPU on a Mac with the ``onnx`` backend where the machine, the
         model or a setting does not fit (:ref:`mac-gpu-requirements`); a label the
         model does not have; a species list file that cannot be read; a
         ``BIRDNET_START_METHOD`` the platform does not offer.

       A GPU that another backend cannot use is not refused here
       (`Check the device at startup`_).
     - No process has started.
   * - Entering a session: ``with session:``
     - :exc:`RuntimeError` when the session is already open, in a process that is
       importing your main script unless the start method is ``fork``
       (:ref:`processes-main-guard`), when the model does not start on a Mac's GPU
       (:ref:`mac-gpu-failures`), and under the ``fork`` start method when your
       process cannot load the model it shares with the workers.
     - The block does not run.
   * - Checking the inputs of a run
     - * :exc:`ValueError`: an input that does not exist, has no supported suffix or
         is not a ``(samples, sample_rate)`` tuple of the accepted types; no input
         found.
       * :exc:`RuntimeError`: more files than ``max_n_files``, ``run_arrays`` on a
         session with ``on_file_complete``, a session that is not open.
     - Nothing has run, and the session can run again.
   * - A run
     - :exc:`RuntimeError` in one of the shapes that `Read a failed analysis`_
       describes.
     - No result. The session's processes stop: leave the ``with`` block before the
       next run.
   * - Exporting or saving a result
     - * :exc:`ValueError`: a wrong suffix or option.
       * :exc:`LookupError`: an ``encoding`` that does not exist.
       * :exc:`OSError` from the file system, such as :exc:`FileNotFoundError` for a
         folder that does not exist.
     - The result is unchanged. A CSV file can be left empty or incomplete.

The analysis methods, ``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays``,
check their inputs first, then create, enter, run and leave a session of their own,
also when they raise. A :exc:`ValueError` or :exc:`TypeError` from them therefore means
that nothing ran, and a :exc:`RuntimeError` that the analysis could not start its
processes or failed. The script saves the detections into the folder ``results``,
which must exist:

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

**Geo models.** The geo model, which predicts the species expected at a location and
week, runs in your process and starts no other, so its errors reach you as raised.
``predict`` creates, enters and runs a session of its own, so it raises all of these
(:ref:`api-geo-check-order`):

* creating a session (``predict_session``, or the start of ``predict``):
  :exc:`ValueError` or :exc:`TypeError` for a parameter, such as a ``device`` other
  than ``"CPU"`` on the ``tf`` backend;
* entering it, which loads the model: :exc:`ValueError` for a GPU the backend cannot
  use;
* ``run``: :exc:`ValueError` or :exc:`TypeError` for a location or week, and
  :exc:`RuntimeError` when the ``pb`` backend cannot run the model on the GPU because
  TensorFlow's oneDNN optimizations are on (:ref:`gpus-onednn`).

**A deleted model file.** Creating a session still checks the model with ``assert``:
an acoustic or geo model whose file or folder was deleted or moved after it was loaded
raises an :exc:`AssertionError` without a message when a session is created, also from
``predict``, unless Python runs with ``-O``, which skips the check. Load the model
again.

.. versionchanged:: next
   A ``segment_size_s`` of 0 or less for BirdNET 3.0 and a ``device`` other than
   ``"CPU"`` for a geo model on the ``tf`` backend raise :exc:`ValueError` when the
   session is created; both raised an :exc:`AssertionError` without a message before.

.. _errors-failed-run:

Read a failed analysis
----------------------

A run that fails or is cancelled raises :exc:`RuntimeError` from ``run``,
``run_arrays`` or the analysis method. Its message usually has two parts, separated by
a blank line: what happened, and then
:errmsg:`Analysis was cancelled. Please check the logs: …` with the absolute path of the
session log (:ref:`pipeline-session-logs`). What happened takes one of three shapes,
and the exception's ``__cause__`` tells them apart:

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

The processes of a session are its producers, its workers and the performance tracker;
their names in the messages say which is which (:ref:`pipeline-names`). This script
makes a producer fail with an array of one channel and prints the two parts of the
message and the cause:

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

On macOS it prints:

.. code-block:: text

   description: Pipeline process '2b541-Producer-0' failed: ValueError: 2-D audio data must have more than one channel, got 1.
   cause: None
   last line: Analysis was cancelled. Please check the logs: /var/folders/…/T/birdnet_session_2b5417c3b4d5ff8c.log

``rpartition`` leaves ``description`` empty where the message is the last line alone.

.. _errors-process-died:

A process that died
^^^^^^^^^^^^^^^^^^^

Your process notices a dead process when the output of the run pauses, and one that
died with its last message unsent when that message does not arrive in time
(:ref:`the pipeline reference <pipeline-limits>` gives the intervals, the deadline and
the messages). The exit code in the message says how the process ended:

* ``0``: the process exited on its own. The message names the usual cause, a session
  that was cancelled or closed and is being run again, and, on a first run, a process
  that failed as it started, which the session log explains.
* ``1``: most likely the process raised an error before it could report one, with its
  traceback, if any, on standard error; a process ended from outside can leave this
  code too. Under ``spawn`` and ``forkserver`` the message adds
  :errmsg:`If this is a script: …` and names the main guard
  (:ref:`processes-main-guard`).
* Any other code: the message names a kill from outside, such as by the out-of-memory
  killer, or a crash in native code, and suggests a lower ``n_workers`` or
  ``batch_size``. A negative code is the signal that ended the process on Linux and
  macOS, as Python reports it: ``-9`` is ``SIGKILL``. For a worker on a Mac's GPU the
  message adds that a damaged copy of the model ends a worker this way too.

A last message that does not arrive fails the run in one of two forms:

* A worker's end-of-work marker, a producer's per-file markers (with
  ``on_file_complete``) and the tracker's last progress update (with a
  ``progress_callback``): the shape of a dead process, with the message before the
  blank line and a :exc:`ChildProcessError` cause. The tracker's update fails the run
  this way also when the tracker is still alive and the update was lost; the message
  then says so.
* The producers' reports of unreadable inputs and the tracker's summary (with
  ``show_stats``): a :exc:`RuntimeError` without a cause or a blank line,
  :errmsg:`Only … of … … arrived within … s of the senders finishing.`, which ends with
  :errmsg:`Please check the logs: …` and the session log's path. A
  :meth:`~birdnet.AcousticSessionBase.cancel` that comes while the run collects them
  raises :errmsg:`The run was cancelled while collecting …` alone.

A process that raised
^^^^^^^^^^^^^^^^^^^^^

The process caught its own exception, wrote the exception's type and message where
your process reads them, logged its traceback at ERROR in the session log and exited.
Your process receives text only. The type is a name in the message, with its module
unless it is a built-in type, such as ``ValueError`` or ``soundfile.LibsndfileError``,
so it cannot be caught by its class.

A long message loses its end (:ref:`pipeline-limits`); the session log keeps the
traceback. On Windows, a failure with Windows error 1455 is followed by advice that
begins :errmsg:`WinError 1455 means the page file is too small for this run`.

This is the shape of a model that a worker cannot load (`Check the device at
startup`_), of audio that cannot be decoded (`Find files that could not be read`_) and
of an array of the wrong shape.

An exception in your process
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These exceptions in your own process cancel the run:

* an exception that ``progress_callback`` raises;
* an :exc:`Exception` that ``on_file_complete`` raises;
* an :exc:`Exception` in a thread birdnet runs in your process, such as the thread that
  reads the file headers. That thread raises for an input with more segments than the
  segment index that ``max_audio_duration_min`` sizes can hold.

The message starts with the class name of the exception, without its module, and its
message; ``__cause__`` holds the exception with its traceback.

A progress dispatcher thread that ends without reporting an error gets birdnet's own
diagnosis instead, :errmsg:`Progress dispatcher thread '…' ended … the performance
tracker's last progress update and reported no error.`, with an internal subclass of
:exc:`RuntimeError` as the cause.

.. warning::

   An exception from ``on_file_complete`` that is not an :exc:`Exception`, such as
   :exc:`SystemExit`, is not caught: the run waits until another thread cancels its
   session, and ``predict`` and ``encode`` wait forever
   (:ref:`known limitation <known-limitations-callback-exit>`).

A cancelled run
^^^^^^^^^^^^^^^

After :meth:`~birdnet.AcousticSessionBase.cancel`, the message is the last line alone,
without a cause. A failure that records no cause can end with the same line, so keep a
flag that says your code called ``cancel()``; a cancel that comes as the run ends can
also let it return its result (:ref:`progress-cancel`).

.. _errors-first-run:

Check the device at startup
---------------------------

Entering a session starts the workers and returns without waiting for them. Each worker
imports its runtime and loads the model as it starts, so a model it cannot load, such
as on a GPU that its runtime cannot use, does not fail the ``with`` statement. The
first run raises instead, in the second shape: :errmsg:`Pipeline process '…' failed: …`
followed by the type and message of the worker's exception.

To find out at startup, before your users' files are queued, run one segment of silence
in a session on the device you want to use:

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

A device the backend refuses raises :exc:`ValueError` when the session is created. A
model that a worker cannot load raises :exc:`RuntimeError` from the run, or already
from entering on a Mac's GPU, which starts the model before the workers
(:ref:`mac-gpu-fallback`). The check catches both, and costs one more start of a
worker and its model.

Pass the device it chose to the analysis, with an ``n_workers`` that fits the GPU's
memory. :ref:`The GPU guide <gpus-errors>` lists the errors of each runtime.

Under the ``fork`` start method, where every worker uses the same device and the
backend lets forked workers share the model, your process loads the model before it
starts the workers. A model it cannot load then raises
:errmsg:`Error during backend initialization: …` when the session is entered
(:ref:`processes-start-method`), and the producers and the shared memory of the session
remain until your process ends (:ref:`known limitation <known-limitations-fork-entry>`).

.. _errors-session-state:

Use a session inside its block
------------------------------

A session refuses a call that its state does not allow with :exc:`RuntimeError`.
``run`` and ``run_arrays`` check their inputs first, and two of those checks raise
:exc:`RuntimeError` as well: :ref:`Calls in the wrong state <api-sessions-state-errors>`
gives the calls, the order of the checks and the messages.

After a run that failed or was cancelled, and after ``cancel()`` or ``end()``, leave
the block and enter the session again before the next run. Another run in the same
block can raise, return a result or wait forever (:ref:`sessions-recover`).

.. versionchanged:: next
   ``run`` and ``run_arrays`` outside the block and entering an open session raise
   :exc:`RuntimeError`, for the geo sessions too; they raised an
   :exc:`AssertionError` without a message before.

.. _errors-unreadable-files:

Find files that could not be read
---------------------------------

A file that libsndfile cannot open, such as an empty file, does not raise. The run
logs a warning in the session log, gives the file no detections and marks it
unprocessable: its index is in
:attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs`, and
:meth:`~birdnet.AcousticFilePredictionResult.get_unprocessed_files` returns its path
(:ref:`results-unreadable`).

A file whose header can be read but whose audio cannot be decoded fails the whole run
instead, in the second shape. Neither the message nor the session log at its default
level names the file. :ref:`Its entry among the known limitations
<known-limitations-undecodable>` has a script that finds such files before a run.
:doc:`/apps/per-file-results` describes ``on_file_complete``, which hands over the
result of each file as soon as it is done.

Measured with soundfile 0.14.0 and libsndfile 1.2.2 on macOS:

* A FLAC file with most of its audio frames overwritten gave
  :errmsg:`Pipeline process '…' failed: …` followed by
  :extmsg:`soundfile.LibsndfileError: Error : unknown error in flac decoder.` Other
  damage gives other texts of libsndfile, such as
  :extmsg:`Error : flac decoder lost sync.`
* A WAV file that ends before its header says was analyzed up to its end, without an
  error.

.. _errors-messages:

Map errors to messages
----------------------

An application that shows errors to its users can map them by type and phase
(`Catch errors by phase`_). A :exc:`ValueError` or :exc:`TypeError` means that nothing
ran, and its message says what is wrong, such as an argument, an input, a runtime that
is not installed or a download, so show it as it is. A :exc:`RuntimeError` from
entering a session or from the checks before a run has no blank line in its message.
For a :exc:`RuntimeError` from a run, show the part before the blank line, offer the
session log (:ref:`logging-open-log`), and let ``__cause__`` say what failed
(`Read a failed analysis`_):

* a :exc:`ChildProcessError`: a process died or lost its last message, and the message
  says which;
* any other exception: your own callback or a thread of your process raised, and the
  cause is that exception or birdnet's diagnosis of it;
* ``None``, with a message that starts with ``Pipeline process``: a process raised,
  and the type in the text says what failed;
* ``None`` otherwise: the run was cancelled, failed without recording a cause or lost
  a last message.

:doc:`/help/troubleshooting` gives the cause and the remedy of each message.
