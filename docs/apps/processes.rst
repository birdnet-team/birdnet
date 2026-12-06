Processes and the main guard
============================

An acoustic analysis runs in processes that birdnet starts, and under ``spawn``,
birdnet's default start method, each of them imports your main script again. This page
lists the calls that start processes, shows how to structure scripts, notebooks, GUIs
and frozen applications for them, says what birdnet does in your own process, and what
a run does on :kbd:`Ctrl+C` and ``SIGTERM``. How the processes of an analysis work
together is on :doc:`/reference/pipeline`.

.. _processes-calls:

Calls that start processes
--------------------------

These calls start processes, so a script makes them under the main guard:

``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` of an acoustic model
   The processes of a session, stopped before the call returns, also when it raises.

``with session:``, for a session from ``predict_session`` or ``encode_session``
   The processes of a session, started when the block is entered and stopped when it is
   left. Creating the session starts none.

:func:`~birdnet.load_custom`
   One process for each check of the model, unless ``check_validity=False`` and the
   version is given (:ref:`loading-check-order`).

:func:`~birdnet.inspect_custom_tflite`
   One process that opens the file.

An analysis or session on a Mac's GPU :bdg-warning:`experimental`
   With ``device="GPU"`` and the ``onnx`` backend, besides the processes of the session:
   one process that starts the model with CoreML each time the session is entered,
   before the workers start, and up to two more when a start fails
   (:ref:`mac-gpu-session-start`).

:func:`~birdnet.load`, :func:`~birdnet.load_perch_v2`, the geo models and their
sessions, and the methods of results start no process.

The processes of a session are its producers, its workers and, with
``show_stats="progress"`` or ``"benchmark"``, a performance tracker
(:ref:`pipeline-stages`). :doc:`/reference/api/acoustic-models` documents the methods
of the three acoustic model classes.

Each check of ``load_custom`` or ``inspect_custom_tflite`` opens the model on the CPU,
and the call waits for each at most
:bn-const:`birdnet.core.backends._SUBPROCESS_TIMEOUT_S | int` s.

.. versionchanged:: 1.2.0
   The checks of ``load_custom`` and ``inspect_custom_tflite`` run in a process of their
   own, started like the processes of a session.

.. versionadded:: next
   The CoreML start of a session on a Mac's GPU.

.. _processes-main-guard:

Use the main guard
------------------

Put every call listed above under ``if __name__ == "__main__":``, together with the
code that prepares it, and keep the module level to imports, constants and
definitions. Under ``spawn``, each new process imports your main script before it does
its work, under the name ``__mp_main__`` instead of ``__main__``: code at module level
runs again in that process, and code under the guard does not. This script shows it:

.. code-block:: python

   import multiprocessing

   import birdnet

   print("Imported in", multiprocessing.current_process().name)

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav", n_workers=1)
     print(result.n_inputs, "recording analyzed")

With ``n_workers=1``, ``predict`` starts one producer and one worker, and each of them
prints the first line again:

.. code-block:: text

   Imported in MainProcess
   Imported in 224ed-Worker-0
   Imported in 224ed-Producer-0
   1 recording analyzed

The producer and the worker print in either order, and the five characters before their
names change from session to session.

Scripts without the guard
^^^^^^^^^^^^^^^^^^^^^^^^^

Without the guard, the import in each new process calls birdnet once more. On macOS and
Windows, and on Linux with Python 3.13 or newer, birdnet refuses that call: the new
process prints a traceback to standard error that holds a :exc:`RuntimeError`,
:errmsg:`birdnet was called while a process it started was importing the main script:
…`, and exits with code 1. Your own call then raises:

An acoustic analysis
   A :exc:`RuntimeError` that begins with :errmsg:`Pipeline process '…' exited
   unexpectedly with exit code 1 before it finished its work.`

:func:`~birdnet.load_custom` and :func:`~birdnet.inspect_custom_tflite`
   A :exc:`ValueError` that contains :errmsg:`The subprocess exited with code … before
   reporting.`

An analysis on a Mac's GPU
   A :exc:`RuntimeError` from the CoreML start that contains :errmsg:`The subprocess
   exited with code … before reporting.`

Each message goes on to name the guard. Two cases are different:

* On Linux with Python 3.11 or 3.12, birdnet does not detect the call, and each new
  process runs the analysis of your script once more before it does its own work
  (:ref:`processes-start-method`).
* Under ``fork``, a new process does not import your script, and the guard is not
  needed.

.. versionchanged:: 1.5.1
   The errors of an unguarded script name the guard.

.. _processes-notebooks:

Work in a notebook or the interpreter
-------------------------------------

Code in a Jupyter notebook, in the interactive interpreter or in ``python -c`` needs no
guard: its ``__main__`` module has no file, so the processes birdnet starts import
nothing of yours. A function or lambda defined there works as ``progress_callback`` or
``on_file_complete``, because birdnet calls both on threads of your process and never
sends them to the processes it starts.

Save code to a file and run the file; do not pipe it into Python on standard input, as
in ``python - < analyze.py``. Piped code does not run under ``spawn``, with or without
the guard: each new process looks for a script file named ``<stdin>``, raises
:exc:`FileNotFoundError` and exits with code 1, so your call raises the error of an
unguarded script.

.. _processes-gui:

Run analyses from a GUI or a service
------------------------------------

Call ``predict``, ``encode``, their ``_arrays`` variants, a session's ``run`` and
``run_arrays``, ``load_custom`` and ``inspect_custom_tflite`` on a thread of their own,
so that the event loop of a GUI or a server keeps running. Each of them holds the thread
that calls it: an analysis returns only when its result is ready, and ``load_custom``
and ``inspect_custom_tflite`` wait for their check. So do ``load`` and
``load_perch_v2`` while they download a missing model (:ref:`downloads-register`).
birdnet does not need the main thread.

.. code-block:: python

   from concurrent.futures import ThreadPoolExecutor

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     with ThreadPoolExecutor(max_workers=1) as executor:
       future = executor.submit(model.predict, "soundscape.wav")
       # An event loop keeps running here while the analysis does.
       result = future.result()
     print(result.n_inputs, "recording analyzed")

``progress_callback`` and ``on_file_complete`` run on threads that birdnet starts in
your process, not on the thread of your event loop: hand their data to that thread
(:ref:`progress-threads`). An analysis can be stopped from the interface
(:ref:`progress-stop-button`), and a session keeps the processes and the loaded models
between analyses (:ref:`sessions-service`).

Keep the main script of a GUI small. Under ``spawn``, each process birdnet starts runs
its module level again: a toolkit imported there is imported in every producer and
worker, and a window created there is created in each of them. Create the window under
the guard, and import the interface there or in the functions that build it.

.. _processes-frozen:

Package a frozen application
----------------------------

A frozen application is an executable in which a packager has bundled Python and your
code. In its entry point, call :func:`multiprocessing.freeze_support` first under the
guard, before anything that calls birdnet:

.. code-block:: python

   import multiprocessing

   import birdnet


   def main() -> None:
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     print(result.n_inputs, "recording analyzed")


   if __name__ == "__main__":
     multiprocessing.freeze_support()
     main()

Python starts a ``spawn`` process in a frozen application by running the executable
again with the argument ``--multiprocessing-fork``. ``freeze_support`` recognizes the
argument, does the work of the new process and ends it; a process that does not call it
runs your application again from its entry point.

In the Python releases checked for this page, ``freeze_support`` does nothing when the
program is not frozen, so the script also runs as it is. In a frozen program it acts:

* in 3.11.7 and 3.12.0, on Windows only;
* in 3.13.14 and 3.14.6, on every platform, unless the application fixed a start method
  other than ``spawn``.

Where it does not act, starting the processes correctly is up to the packager.

birdnet does nothing of its own for frozen applications, and its tests build none, so no
packager is tested with it. Check each build: start an analysis and see that the
application starts only once.

.. _processes-start-method:

Choose a start method
---------------------

birdnet picks the start method in this order:

1. The environment variable ``BIRDNET_START_METHOD``, if it is set and not empty. It
   must name a method that :func:`multiprocessing.get_all_start_methods` returns, which
   are ``spawn``, ``fork`` and ``forkserver`` on Linux and macOS and ``spawn`` only on
   Windows. Another value raises a :exc:`ValueError` that names it: :errmsg:`… is not
   supported on this platform. Available methods: …`
2. The method your application fixed with :func:`multiprocessing.set_start_method`.
3. ``spawn``.

It picks when a session is created, by ``predict_session`` or ``encode_session``, which
``predict``, ``encode`` and their ``_arrays`` variants call at their start, and again
for each check and each CoreML start. A session keeps the method it was created with,
so set either one before you create the session. birdnet reads the fixed method without
fixing one itself. To run a script with ``forkserver``, for example:

.. code-block:: bash

   BIRDNET_START_METHOD=forkserver python analyze.py

birdnet defaults to ``spawn``, not ``fork``, because forking a process in which
TensorFlow has started its threads can deadlock the child. The three methods differ in
what your script needs and where the model is loaded:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 18 82

   * - Method
     - What it changes
   * - ``spawn``
     - Each new process starts a fresh Python, which imports your main script: the
       guard is needed. Each worker imports the runtime and loads the model. The
       processes start with ``OPENBLAS_NUM_THREADS=1`` (:ref:`processes-environment`).
       The only method a Mac's GPU runs with.
   * - ``fork``
     - Each new process is a copy of yours and imports nothing: the guard is not needed.
       With the ``tf`` backend and one device for all workers, your process loads the
       model and the workers inherit it; with the other backends each worker loads it.
       A Mac's GPU raises :exc:`ValueError` when the session is created:
       :errmsg:`device '…' on a Mac needs the 'spawn' start method, which is birdnet's
       default; the method in use is '…'.`
   * - ``forkserver``
     - A server process imports your main script once and forks each new process from
       itself: the guard is needed. Each worker loads the model. A Mac's GPU raises as
       with ``fork``.

.. warning::

   On Linux, the global start method can be fixed to the platform default although
   nobody chose it, and birdnet then starts its processes with that method instead of
   ``spawn``:

   * With Python 3.11 and 3.12, the first process that birdnet starts with ``spawn``
     fixes it to ``fork``: the standard library asks for the global method while it
     starts the process, and that fixes it. Every later session and check in the same
     process uses ``fork``, and a script without the guard goes undetected.
   * With every Python version, your code or a library fixes it when it calls
     :func:`multiprocessing.get_start_method` without ``allow_none=True`` or uses
     multiprocessing's default context, for example to create a
     ``multiprocessing.Queue``. The default it fixes is ``fork`` up to Python 3.13 and
     ``forkserver`` from 3.14.

   To stay on ``spawn``, set ``BIRDNET_START_METHOD=spawn``, or call
   ``multiprocessing.set_start_method("spawn")`` once at the start of your program.

.. versionadded:: 1.0.0
   ``BIRDNET_START_METHOD``. birdnet starts its processes with ``spawn`` unless a method
   is chosen, also on Linux.

.. _processes-your-process:

What runs in your process
-------------------------

Where a runtime is imported and a model opened decides which libraries your process
loads and what its memory holds. This is what each call does in your process:

:func:`~birdnet.load`
   The checks, the download of missing files and the reading of the labels, in the
   calling thread. The model is not opened, and no runtime is imported, with one
   exception: for the geo 3.0 ``tf`` backend, a TensorFlow installed under another
   distribution name than ``tensorflow`` is imported to read its version.

:func:`~birdnet.load_perch_v2`
   As for ``load``, and TensorFlow is imported to read its version.

:func:`~birdnet.load_custom` and :func:`~birdnet.inspect_custom_tflite`
   ``load_custom`` reads the labels. A check opens the model in a process of its own, so
   the runtime is not imported into yours.

A geo model's ``predict`` or session
   The runtime is imported and the model loaded when the session is entered, which
   ``predict`` does at its start, and the model is released when the session ends. The
   runtime stays imported.

An acoustic analysis
   The inputs are checked, the headers of the files read and the outputs of the workers
   written into the result; callbacks and the session log run on threads. Each worker
   imports the runtime and loads its own copy of the model.

Two cases load more into your process for an acoustic analysis:

* Under ``fork``, with the ``tf`` backend and one device for all workers, your process
  loads the model, and so imports TensorFlow or LiteRT, before it starts the workers.
* On a Mac with Apple silicon, a session with ``device="GPU"`` and the ``onnx`` backend
  imports ONNX Runtime into your process when it is created, to check for the CoreML
  provider.

The runtime and the model of an acoustic analysis take memory in each worker, the
result in your process: :ref:`Throughput and memory <performance-session>` estimates
both.

.. _processes-environment:

Environment variables birdnet sets
----------------------------------

birdnet writes three environment variables into your process, and a process started
with ``spawn`` or ``fork`` while one of them is set inherits it, also one that your own
code starts (:ref:`Variables birdnet sets <environment-set>` gives their values and how
long each stays). Where you have not set ``OPENBLAS_NUM_THREADS``, birdnet sets it to
``1`` only while it starts processes with ``spawn``, which keeps OpenBLAS in each new
process to one thread instead of one per logical core; on Windows each thread commits
memory. After a geo model on ``pb`` has run in your process, ``TF_CPP_MIN_LOG_LEVEL``
and ``CUDA_VISIBLE_DEVICES`` stay set, so every process started later with ``spawn`` or
``fork`` starts with them, and the ``tensorflow`` logger and absl stay at ``ERROR``.

.. versionchanged:: 1.4.0
   Processes started with ``spawn`` get ``OPENBLAS_NUM_THREADS=1``.

.. _processes-exit:

When your process ends
----------------------

Each call in the list at the top of this page (:ref:`processes-calls`) stops the
processes it started before it returns, and a session stops its processes when its
``with`` block is left, in the steps of :ref:`leaving a session <pipeline-leaving>` and
within the :ref:`teardown budget <pipeline-limits>`.

If your process is killed or crashes, and so leaves no ``with`` block, the producers,
workers and performance tracker of its sessions exit within a few seconds: each notices
within about a second, or once its batch is done, and then waits a little for its last
log records (:ref:`pipeline-limits`). In a test on macOS the last of them was gone
within 0.8 s between two runs and within 2.6 s during a run
(:ref:`processes-interrupt`). Two cases keep them waiting:

* Under ``forkserver``, they wait as long as another process that your process forked
  is still running.
* A producer that was receiving a large array from ``run_arrays`` at that moment waits
  too.

.. versionchanged:: 1.5.0
   The processes of a session exit after your process dies.

.. _processes-interrupt:

Interrupt a run
---------------

birdnet installs no signal handlers, so a signal acts on your process and on the
processes of a session as it does by default: ``SIGINT`` raises
:exc:`KeyboardInterrupt`, and ``SIGTERM`` ends the process at once. How an acoustic
run ends then depends on which processes receive the signal. In a terminal on macOS,
:kbd:`Ctrl+C` sends ``SIGINT`` to every process of the foreground process group, and
the processes of your sessions are in the group of your process; ``kill`` with a
process ID and :func:`os.kill` signal only that process.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 22 39 39

   * - Signal
     - Your process
     - The processes of the session
   * - ``SIGINT`` to every process, as from :kbd:`Ctrl+C`
     - ``run`` raises :exc:`KeyboardInterrupt` at once, and the ``with`` block is left
       within 0.8 s of the signal; ``predict`` raises it within 0.8 s, once the
       processes of the session have exited. Between two runs, the exception comes
       from your own code, and leaving the block takes at most 0.3 s.
     - Each prints the traceback of its own :exc:`KeyboardInterrupt` to standard
       error, headed with its name, such as :extmsg:`Process 61fe3-Worker-0:`, and
       exits.
   * - ``SIGINT`` to your process alone, as from ``kill -INT``
     - During a run, ``run`` raises :exc:`KeyboardInterrupt` at once, but leaving the
       ``with`` block, and so ``predict``, waits until the processes of the session
       have exited: about 25 s, or less when they finish sooner. Between two runs,
       leaving the block takes at most 0.3 s.
     - During a run, they go on with it. Leaving the session terminates each one that
       is left after about 25 s: the producer and a worker still in the run, a worker
       with output that your process no longer reads, and the performance tracker,
       which waits for your process to report the end of the run. The session log
       holds :errmsg:`Process '…' did not exit within the teardown budget;
       terminating.` for each. Between two runs, they exit at once.
   * - ``SIGTERM``, to your process alone or to every process
     - Ends at once, without an exception: no ``except`` or ``finally`` clause runs,
       and no ``with`` block is left.
     - Exit at once when they receive the signal too, otherwise within 2.6 s of your
       process (:ref:`processes-exit`).

In a shell, an uncaught :exc:`KeyboardInterrupt` ends your process with exit status
130, ``SIGTERM`` with 143.

The 25 s are the teardown budget of
:bn-const:`birdnet.acoustic.inference.process_manager.TEARDOWN_BUDGET_S | int` s less
the :bn-const:`birdnet.acoustic.inference.process_manager._KILL_RESERVE_S | int` s it
keeps back for terminating (:ref:`pipeline-limits`). A :exc:`KeyboardInterrupt` does
not cancel the run: during a run, the producers and workers look for a cancel and for
the death of your process, not for the end of the session, and the performance tracker
waits for your process to report the end of the run
(:ref:`known-limitations-sigint-alone`). Where you catch the :exc:`KeyboardInterrupt`
of ``run`` inside the ``with`` block, call :meth:`~birdnet.AcousticSessionBase.cancel`
before you leave the block: the processes then stop as after a cancel. Do not run the
session again in that block (:ref:`sessions-recover`).

Nothing remained after any of these signals: no process of the session was alive 5 s
after your process had ended, no shared memory segment or semaphore of the session was
left, and a new analysis started right afterwards ran normally. After ``SIGINT`` your
process leaves the session, so the session log and its copy are written
(:ref:`pipeline-session-logs`). After ``SIGTERM`` the copy is missing, and Python's
resource tracker removes the shared memory and the semaphores and reports them on
standard error, as after a kill (:ref:`pipeline-shared-memory-cleanup`).

Measured on macOS 15.1 on an Apple M1 with Python 3.13, the ``spawn`` start method and
BirdNET 3.0 on the ``onnx`` backend, with one producer and one worker: each case three
to eight times, with ``predict`` and with ``predict_session``, with and without
``show_stats="progress"`` and a ``progress_callback``, while the worker loaded its
model, in the middle of a run and, for a session, between two runs; :kbd:`Ctrl+C` also
through a terminal. Not run: Linux and Windows, the ``fork`` and ``forkserver`` start
methods, a GPU, several workers or producers, ``show_stats="benchmark"``, the encoding
methods, ``run_arrays``, and a second signal while the first is still handled.

.. _processes-interrupt-handler:

Stop a run on a signal
^^^^^^^^^^^^^^^^^^^^^^

To stop a run cleanly on :kbd:`Ctrl+C` or ``SIGTERM``, let a signal handler call
:meth:`~birdnet.AcousticSessionBase.cancel` (:ref:`progress-cancel`). A handler acts in
your process only, so this script also starts the processes of the session with both
signals ignored. They keep that setting, so :kbd:`Ctrl+C` stops them through
``cancel()`` and not through a :exc:`KeyboardInterrupt` of their own. The script saves
the detections into the folder ``results``, which must exist:

.. code-block:: python

   import contextlib
   import signal
   import sys

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     session = model.predict_session()
     received: list[int] = []

     def stop(signum: int, frame: object) -> None:
       received.append(signum)
       # A signal can come as the block is left, when cancel() raises.
       with contextlib.suppress(RuntimeError):
         session.cancel()

     # Ignored while the session starts its processes, which keep that setting: a
     # Ctrl+C that reaches every process then stops them through cancel() alone.
     signal.signal(signal.SIGINT, signal.SIG_IGN)
     signal.signal(signal.SIGTERM, signal.SIG_IGN)
     with session:
       signal.signal(signal.SIGINT, stop)
       signal.signal(signal.SIGTERM, stop)
       try:
         result = session.run("recordings")
       except RuntimeError:
         if not received:
           raise
     signal.signal(signal.SIGINT, signal.default_int_handler)
     signal.signal(signal.SIGTERM, signal.SIG_DFL)
     if received:
       print("Stopped by signal", received[0])
       sys.exit(128 + received[0])
     result.to_csv("results/recordings.csv")

On a signal during a run, ``run`` raises the :exc:`RuntimeError` of a cancel, or
returns its result when the signal comes as the run ends (:ref:`progress-cancel`), and
leaving the block stops the processes. While the session starts its processes, between
the two pairs of ``signal.signal`` calls before the run, both signals are ignored, and
one that comes then is lost. The processes also ignore the ``SIGTERM`` with which
leaving the session terminates a process that has not exited in time, so such a
process is killed instead, within the same budget (:ref:`pipeline-limits`).

On macOS, sent in the middle of a run eight times each, ``SIGINT`` and ``SIGTERM`` to
every process and to the script's process alone made the script print ``Stopped by
signal 2`` or ``Stopped by signal 15`` and end 0.2 to 1.3 s after the signal with exit
status 130 or 143, with nothing on standard error and no process of the session left.
Without the two ``SIG_IGN`` lines the script stopped the same way, except that on
``SIGINT`` to every process each process of the session printed its
:exc:`KeyboardInterrupt` traceback, and ``SIGTERM`` to every process ended them through
the signal.
