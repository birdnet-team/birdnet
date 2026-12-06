Sessions
========

``predict``, ``encode`` and their ``_arrays`` variants of an acoustic model start the
processes of an analysis for each call and stop them before they return, so every call
pays again for starting the workers and loading the model. A session keeps the
processes and the loaded models for any number of runs. This page shows how to open and
reuse one in a script, a service or a user interface, what each state of a session
allows, and how to recover from a failed run.

.. _sessions-open:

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

The three runs share one start of the processes. The script prints the class of each
result and its number of inputs:

.. code-block:: text

   AcousticFilePredictionResult 2
   AcousticFilePredictionResult 1
   AcousticDataPredictionResult 1

A session goes through three steps:

* **Creating it** checks the parameters and raises :exc:`ValueError` or
  :exc:`TypeError` for an invalid one. It settles ``n_workers`` and ``batch_size`` where
  they are ``None``, and starts no process. ``predict_session`` and ``encode_session``
  take every parameter of ``predict`` and ``encode`` except the inputs, with the same
  defaults, and add ``max_n_files`` (`Limit the files of a run`_).
* **Entering the block** starts the producers and the workers (:ref:`processes-calls`),
  so a script enters it under the main guard (:ref:`processes-main-guard`). It returns
  the session itself, so ``with model.predict_session(top_k=3) as session:`` creates
  and enters it in one line. It does not wait for the workers to load their models: the
  first run waits for them, and a model that a worker cannot load fails that run
  (:ref:`errors-first-run`).
* **Leaving the block** stops the processes and removes their shared memory, also when
  an exception leaves it (:ref:`pipeline-leaving`). The results stay usable afterwards.

.. _sessions-runs:

Run many analyses
-----------------

Inside the block, call ``run`` with files and folders (:ref:`analyze-recordings-inputs`)
and ``run_arrays`` with arrays (:ref:`audio-arrays-pass`), as often as you need and in
any order. Each call blocks until its result is ready and returns a new result object,
which later runs do not change. :ref:`The pipeline reference <pipeline-each-run>` lists
the steps of a run.

Between runs, the session keeps:

* its producer and worker processes, each worker with its runtime imported and its
  model loaded;
* the ring of shared memory between them (:ref:`pipeline-shared-memory`);
* the threads that serve it in your process while it is open (:ref:`pipeline-stages`),
  and its session log (:ref:`pipeline-session-logs`).

The settings are fixed when the session is created: the model, every parameter,
including the ``n_workers`` and ``batch_size`` settled then, and the start method
(:ref:`processes-start-method`). Only the inputs change from run to run. For another
``top_k``, threshold, species list or device, create another session.

.. _sessions-states:

Know the state of a session
---------------------------

An acoustic session is in one of three states, and each state allows different calls:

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

``run`` and ``run_arrays`` check their inputs before the state, so an invalid input
raises its own error and leaves the state as it was. That error is usually a
:exc:`ValueError`, except for the two input checks that raise :exc:`RuntimeError`;
:ref:`Calls in the wrong state <api-sessions-state-errors>` names them along with the
message of each :exc:`RuntimeError` in the table.

.. _sessions-recover:

Recover from a failed run
-------------------------

After a run that failed or was cancelled, and after
:meth:`~birdnet.AcousticSessionBase.cancel` (:ref:`progress-cancel`) or
:meth:`~birdnet.AcousticSessionBase.end`, also when no run was in progress, the session
is stopped: its processes exit. Leave the ``with`` block before the next run, then
either:

* enter the same session again, which starts new processes with the same settings; or
* create a new session, with the same settings or others, such as ``device="CPU"``
  after a GPU could not be used (:ref:`gpus-errors`).

Another run in the same block is not supported: depending on timing it raises, returns
a result or waits forever (:ref:`known limitation <known-limitations-session-reuse>`).

A run that fails or is cancelled raises :exc:`RuntimeError` (:ref:`errors-failed-run`).
A ``cancel`` that arrives after the run has made its last check for one does not fail
the run, which returns its result; the processes exit all the same, so leave the block
then too.

.. warning::

   Entering the same session again writes its session log to the same files, and the
   log of the failed run is lost. Copy the file that the error names first, or create a
   new session, which writes new files (:ref:`pipeline-session-logs`). With
   ``show_stats="benchmark"`` the log of each entry stays in a folder named after the
   time of that entry, to the second, unless the session is entered again within that
   second (:ref:`pipeline-benchmark-folder`).

.. _sessions-service:

Keep a session open in a service or GUI
---------------------------------------

A service or a user interface that analyzes on request keeps one session open while it
runs. The runs of a session must not overlap (:ref:`api-sessions-threads`), so give the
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

Each job is a path and a :class:`~concurrent.futures.Future` that receives the result or
the error. The script prints:

.. code-block:: text

   soundscape.wav 1
   missing.wav ValueError
   recordings 2

The loop tells the errors of ``run`` apart:

* :exc:`ValueError`: ``run`` refused the inputs before anything ran, and the same
  session takes the next job.
* :exc:`RuntimeError`: the run failed or was cancelled, or got more files than
  ``max_n_files``. The loop handles each as a failed run: it leaves the block and opens
  a new session (`Recover from a failed run`_).

In an ``asyncio`` program, do not block on ``result()``: :func:`asyncio.wrap_future`
turns the future into one the event loop can await. To keep a user interface
responsive, run the analysis on a thread of its own (:ref:`processes-gui`).

.. _sessions-max-n-files:

Limit the files of a run
------------------------

``run`` takes at most ``max_n_files`` audio files per call, counted after folders are
searched and repeated paths dropped. More files raise :exc:`RuntimeError` before
anything runs, and the session stays usable. The default of ``predict_session``, which
``encode_session`` shares:

.. bn-parameter-defaults::
   :methods: predict_session
   :classes: AcousticModelV2_4, AcousticModelV3_0, AcousticModelPerchV2
   :parameters: max_n_files

``max_n_files`` takes an integer from 1 to ``2**64``. It sets the integer type of the
input index that the shared memory holds for each segment of a batch, so a larger value
costs almost no memory: pass one that covers the largest folder a run gets.

``run_arrays`` does not check it, but more arrays than ``max_n_files`` are not supported
and can make the run fail (:ref:`known limitation <known-limitations-max-n-files>`).
``predict``, ``encode`` and their ``_arrays`` variants set ``max_n_files`` to the number
of their inputs.

.. _sessions-several:

Run several sessions
--------------------

Sessions that are open at the same time can run at the same time, each from its own
thread. Each session starts its own processes, with the model loaded for that session,
and has its own shared memory and session log, so the memory of open sessions adds up
(:ref:`performance-session`). Pass ``n_workers`` to each
(:ref:`api-sessions-threads`). Predictions and embeddings of one model need a session
each.

Each session takes its start method when it is created. On Linux with Python 3.11 and
3.12, a session created after birdnet has started its first process gets ``fork``
instead of ``spawn``, the new session after a failed run included, unless
``BIRDNET_START_METHOD`` or your application sets the method
(:ref:`processes-start-method`).

.. _sessions-geo:

Keep a geo model loaded
-----------------------

The geo model, which predicts the species expected at a location and week, has
sessions too. Entering one loads the model into your process, and leaving it unloads
the model. No process starts, so a script needs no main guard. Its ``predict_session``
takes ``min_confidence``, ``half_precision`` and ``device``, and each ``run`` takes a
location, a week and ``year_round_aggregation``:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   with model.predict_session(min_confidence=0.1) as session:
     for week in (8, 16, 24, 32, 40, 48):
       species = session.run(42.5, -76.45, week=week).to_set()
       print(f"week {week}: {len(species)} species")

The model loads once for the six weeks. The script prints:

.. code-block:: text

   week 8: 200 species
   week 16: 361 species
   week 24: 373 species
   week 32: 401 species
   week 40: 335 species
   week 48: 209 species

``run`` outside the block and entering an open session raise :exc:`RuntimeError`, as
for an acoustic session; a geo session has no ``cancel`` or ``end``. The geo guide
shows its sessions at work (:ref:`geo-sessions`), and the API reference says what stays
in your process after the block (:ref:`api-geo-sessions`).
