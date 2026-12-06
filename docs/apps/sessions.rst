Sessions
========

``predict``, ``encode`` and their ``_arrays`` variants start the processes of an
analysis for each call, so every call pays again for starting the workers and loading
the model. A session keeps the processes and the loaded models for any number of runs.
The geo model, which predicts the species expected at a location and week, has sessions
too, which keep the model loaded in your process (:ref:`geo-sessions`).

.. _sessions-open:
.. _sessions-runs:

Open a session
--------------

Create a session with ``predict_session`` or ``encode_session`` of an acoustic model,
and run it inside a ``with`` block:

.. code-block:: python

   import soundfile

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     audio, sample_rate = soundfile.read("soundscape.wav", dtype="float32")

     session = model.predict_session(top_k=3)  # checks the settings
     with session:  # starts the processes
       folder = session.run("recordings")
       single = session.run("soundscape.wav")
       array = session.run_arrays((audio, sample_rate))

     for result in (folder, single, array):
       print(type(result).__name__, result.n_inputs)

.. code-block:: text

   AcousticFilePredictionResult 2
   AcousticFilePredictionResult 1
   AcousticDataPredictionResult 1

* **Creating** the session checks its parameters, which are those of ``predict`` or
  ``encode`` without the inputs, plus ``max_n_files``. It starts no process. Every
  setting is fixed from then on: for another ``top_k``, threshold, species list or
  device, create another session.
* **Entering** the block starts the processes, so a script does it under the main
  guard (:ref:`processes-main-guard`). It does not wait for the workers to load their
  models: a model that a worker cannot load fails the first run
  (:ref:`errors-first-run`).
* **Inside** the block, call ``run`` with files and folders and ``run_arrays`` with
  arrays (:ref:`audio-arrays-pass`), as often as you need. Each call blocks until its
  result is ready and returns a new result object.
* **Leaving** the block stops the processes, also when an exception leaves it
  (:ref:`pipeline-leaving`). The results stay usable.

.. _sessions-states:

Know the state of a session
---------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 28 25 23 24

   * - State
     - ``run``, ``run_arrays``
     - ``cancel``, ``end``
     - ``with session:``
   * - Not open: not yet entered, or left
     - :exc:`RuntimeError`
     - :exc:`RuntimeError`
     - Starts the processes, with the session's settings.
   * - Open
     - Runs.
     - Return at once. The session is then stopped.
     - :exc:`RuntimeError`
   * - Stopped: still open, after a failed or cancelled run, ``cancel`` or ``end``
     - Not supported: raises, returns a result or waits forever.
     - Return at once.
     - :exc:`RuntimeError`

An invalid input raises its own error and leaves the state as it was
(:ref:`api-sessions-state-errors`).

.. _sessions-recover:

Recover from a failed run
-------------------------

After a run that failed or was cancelled, and after
:meth:`~birdnet.AcousticSessionBase.cancel` or :meth:`~birdnet.AcousticSessionBase.end`,
the session is stopped. Leave the ``with`` block, then enter the same session again,
which starts new processes, or create a new one, such as with ``device="CPU"`` after a
GPU failed (:ref:`gpus-errors`). Another run in the same block is not supported: it can
raise, return a result or wait forever.

Entering the same session again overwrites its session log, so copy the file that the
error names first (:ref:`pipeline-session-logs`).

.. _sessions-service:

Keep a session open in a service or GUI
---------------------------------------

The runs of a session must not overlap (:ref:`api-sessions-threads`), so give the
session a thread of its own and send it the jobs through a queue:

.. code-block:: python

   import queue
   import threading
   from concurrent.futures import Future

   import birdnet

   Job = tuple[str, Future]


   def serve(model: birdnet.AcousticModelV3_0, jobs: queue.Queue[Job | None]) -> None:
     failed = True
     while failed:
       failed = False
       with model.predict_session() as session:
         for path, future in iter(jobs.get, None):
           try:
             future.set_result(session.run(path))
           except ValueError as error:
             # The input was refused before the run started.
             future.set_exception(error)
           except RuntimeError as error:
             # The run failed: leave the block and open a new session.
             future.set_exception(error)
             failed = True
             break


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     jobs: queue.Queue[Job | None] = queue.Queue()
     server = threading.Thread(target=serve, args=(model, jobs))
     server.start()

     futures: dict[str, Future] = {}
     for path in ("soundscape.wav", "missing.wav", "recordings"):
       futures[path] = Future()
       jobs.put((path, futures[path]))
     jobs.put(None)  # ends the thread after the jobs before it

     for path, future in futures.items():
       try:
         print(path, future.result().n_inputs)
       except (ValueError, RuntimeError) as error:
         print(path, type(error).__name__)
     server.join()

.. code-block:: text

   soundscape.wav 1
   missing.wav ValueError
   recordings 2

In an ``asyncio`` program, :func:`asyncio.wrap_future` turns the future into one the
event loop can await.

.. _sessions-max-n-files:

Limit the files of a run
------------------------

``run`` takes at most ``max_n_files`` audio files per call, counted after folders are
searched. More raise :exc:`RuntimeError` before anything runs, and the session stays
usable. The default:

.. bn-parameter-defaults::
   :methods: predict_session
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: max_n_files

A larger value costs almost no memory, so pass one that covers the largest folder a run
gets. Pass ``run_arrays`` at most that many arrays: it does not check the count, and
more can fail the run with an :exc:`OverflowError`.

.. _sessions-several:

Run several sessions
--------------------

Sessions that are open at the same time can run at the same time, each from its own
thread. Each starts its own processes and loads its own models, so their memory adds up
(:ref:`performance-session`): pass ``n_workers`` to each. Predictions and embeddings of
one model need a session each.
