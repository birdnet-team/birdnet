Processes and the main guard
============================

An acoustic analysis runs in processes that birdnet starts, and under ``spawn``,
birdnet's default start method, each of them imports your main script again.
:doc:`/reference/pipeline` describes how the processes work together.

.. _processes-calls:

Calls that start processes
--------------------------

``predict``, ``predict_arrays``, ``encode`` and ``encode_arrays`` of an acoustic model
   The producers and workers of a session, stopped before the call returns.

``with session:``, for a session from ``predict_session`` or ``encode_session``
   The same processes, started when the block is entered and stopped when it is left.
   Creating the session starts none.

:func:`~birdnet.load_custom` and :func:`~birdnet.inspect_custom_tflite`
   One process for each check of the model, none for ``load_custom`` with
   ``check_validity=False`` and the version given (:ref:`loading-check-order`).

A session with ``device="GPU"`` on a Mac :bdg-warning:`experimental`
   One more process each time the session is entered, which starts the model with
   CoreML (:ref:`mac-gpu-session-start`).

:func:`~birdnet.load`, :func:`~birdnet.load_perch_v2`, the geo models and the methods of
results start no process.

.. versionchanged:: 1.2.0
   The checks of ``load_custom`` and ``inspect_custom_tflite`` run in a process of their
   own.

.. versionadded:: next
   The CoreML start of a session on a Mac's GPU.

.. _processes-main-guard:

Use the main guard
------------------

Put every call listed above under ``if __name__ == "__main__":``, together with the
code that prepares it, and keep the module level to imports, constants and definitions.
Under ``spawn``, each new process imports your main script as ``__mp_main__``: code at
module level runs again there, and code under the guard does not.

.. code-block:: python

   import multiprocessing

   import birdnet

   print("Imported in", multiprocessing.current_process().name)

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav", n_workers=1)
     print(result.n_inputs, "recording analyzed")

The producer and the worker print the first line again, in either order:

.. code-block:: text

   Imported in MainProcess
   Imported in 224ed-Worker-0
   Imported in 224ed-Producer-0
   1 recording analyzed

Without the guard, each new process calls birdnet once more. On macOS and Windows, and
on Linux with Python 3.13 or newer, birdnet refuses that call: an analysis raises
:exc:`RuntimeError`, ``load_custom`` and ``inspect_custom_tflite`` raise
:exc:`ValueError`, and the message names the guard. On Linux with Python 3.11 or 3.12,
birdnet does not detect it, and each new process runs your analysis once more
(:ref:`known-limitations-linux-fork`). Under ``fork`` the guard is not needed.

.. versionchanged:: 1.5.1
   The errors of an unguarded script name the guard.

.. _processes-notebooks:

Work in a notebook or the interpreter
-------------------------------------

Code in a Jupyter notebook, the interactive interpreter or ``python -c`` needs no guard:
its ``__main__`` module has no file, so the new processes import nothing of yours. A
function defined there works as ``progress_callback`` or ``on_file_complete``, because
birdnet calls both on threads of your process. Code piped into Python, as in
``python - < analyze.py``, does not run under ``spawn``: run the file instead.

.. _processes-gui:

Run analyses from a GUI or a service
------------------------------------

An analysis, a session's ``run``, ``load_custom`` and ``inspect_custom_tflite`` hold the
calling thread until they are done, and so do ``load`` and ``load_perch_v2`` while they
download a model (:ref:`downloads-register`). Call them on a thread of their own so that
the event loop keeps running:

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

``progress_callback`` and ``on_file_complete`` run on threads that birdnet starts, not
on the thread of your event loop (:ref:`progress-threads`). A stop button calls
``cancel()`` (:ref:`progress-stop-button`), and a session keeps the workers and models
between analyses (:ref:`sessions-service`). Create the window under the guard, and
import the toolkit there or in the functions that build the interface: each process
birdnet starts runs the module level of your main script again.

.. _processes-frozen:

Package a frozen application
----------------------------

In the entry point of an executable built by a packager, call
:func:`multiprocessing.freeze_support` first under the guard:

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

Whether ``freeze_support`` acts depends on the Python version, the platform and the
start method; where it does not, starting the processes is up to the packager. birdnet
is tested with no packager: start an analysis in each build and check that the
application starts only once.

.. _processes-start-method:

Choose a start method
---------------------

birdnet takes the first of these:

1. ``BIRDNET_START_METHOD``, if it is set and not empty
   (:ref:`environment-start-method`).
2. The method your application fixed with :func:`multiprocessing.set_start_method`.
3. ``spawn``.

A session takes the method when it is created, which the analysis methods do at their
start, so set either one before:

.. code-block:: bash

   BIRDNET_START_METHOD=forkserver python analyze.py

``spawn`` and ``forkserver`` import your main script, so they need the guard, and each
worker loads the model. Under ``fork`` each new process is a copy of yours, and with the
``tf`` backend and one device for all workers, your process loads the model for them.
A Mac's GPU runs with ``spawn`` only. birdnet defaults to ``spawn`` because forking a
process in which TensorFlow has started its threads can deadlock the child.

.. warning::

   On Linux the global start method can be fixed to the platform default without anyone
   choosing it, and birdnet then uses that method: with Python 3.11 and 3.12 by the
   first process birdnet starts (:ref:`known-limitations-linux-fork`), and with any
   version by code that calls :func:`multiprocessing.get_start_method` without
   ``allow_none=True`` or uses its default context, such as ``multiprocessing.Queue()``.
   To stay on ``spawn``, set ``BIRDNET_START_METHOD=spawn``, or call
   ``multiprocessing.set_start_method("spawn")`` once at the start of your program.

.. versionadded:: 1.0.0
   ``BIRDNET_START_METHOD``. birdnet starts its processes with ``spawn`` unless a method
   is chosen, also on Linux.

.. _processes-your-process:
.. _processes-environment:

What runs in your process
-------------------------

* :func:`~birdnet.load` and the other loaders check, download and read the labels. They
  open no model and import no runtime, except that ``load_perch_v2`` imports TensorFlow
  to read its version.
* A geo model imports its runtime and loads the model when its session is entered, and
  releases the model when the session ends. The runtime stays imported.
* An acoustic analysis checks the inputs, reads the file headers and collects the
  result in your process, while each worker loads its own copy of the model
  (:ref:`performance-session`).

birdnet also sets environment variables in your process, which processes you start
inherit (:ref:`environment-set`). After a geo model on ``pb`` has run,
``TF_CPP_MIN_LOG_LEVEL`` and ``CUDA_VISIBLE_DEVICES`` stay set and the ``tensorflow``
logger and absl stay at ``ERROR``. ``OPENBLAS_NUM_THREADS=1`` lasts only while birdnet
starts processes with ``spawn``.

.. versionchanged:: 1.4.0
   Processes started with ``spawn`` get ``OPENBLAS_NUM_THREADS=1``.

.. _processes-exit:

When your process ends
----------------------

A session stops its processes when it is left (:ref:`pipeline-leaving`). If your
process is killed or crashes, the processes of its sessions exit within a few seconds
(:ref:`pipeline-limits`), unless another process forked from yours still runs under
``forkserver``, or a producer is receiving a large array from ``run_arrays``.

.. versionchanged:: 1.5.0
   The processes of a session exit after your process dies.

.. _processes-interrupt:

Interrupt a run
---------------

birdnet installs no signal handlers. :kbd:`Ctrl+C` in a terminal sends ``SIGINT`` to
every process of the foreground group: ``run`` raises :exc:`KeyboardInterrupt` at once,
``predict`` once the processes of the session have exited, and each of those prints a
traceback of its own. ``SIGINT`` to your process alone, as from ``kill -INT``, does not
reach them: they go on with the run, and leaving the block waits up to about 25 s for
them (:ref:`known-limitations-sigint-alone`). ``SIGTERM`` ends your process at once,
without an exception, and the processes of the session exit within a few seconds.

A :exc:`KeyboardInterrupt` does not cancel the run. Where you catch it inside the
``with`` block, call :meth:`~birdnet.AcousticSessionBase.cancel` before you leave it
(:ref:`sessions-recover`).

.. _processes-interrupt-handler:

Stop a run on a signal
^^^^^^^^^^^^^^^^^^^^^^

To stop a run cleanly on :kbd:`Ctrl+C` or ``SIGTERM``, let a signal handler call
``cancel()`` (:ref:`progress-cancel`). A handler acts in your process only, so this
script starts the processes of the session with both signals ignored, and they stop
through ``cancel()``. The folder ``results`` must exist:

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

A signal that comes while the session starts its processes is lost.
