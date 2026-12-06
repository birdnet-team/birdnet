Acoustic sessions
=================

An acoustic session keeps the processes of an analysis running, each worker with its
model loaded, for any number of runs inside a ``with`` block. You get one from the
``predict_session`` or ``encode_session`` method of an acoustic model.

.. currentmodule:: birdnet

.. list-table::
   :header-rows: 1
   :stub-columns: 1

   * -
     - Prediction session
     - Encoding session
   * - Created by
     - ``predict_session``
     - ``encode_session``
   * - Class
     - :class:`~birdnet.AcousticPredictionSession`
     - :class:`~birdnet.AcousticEncodingSession`
   * - ``run`` returns
     - :class:`~birdnet.AcousticFilePredictionResult`
     - :class:`~birdnet.AcousticFileEncodingResult`
   * - ``run_arrays`` returns
     - :class:`~birdnet.AcousticDataPredictionResult`
     - :class:`~birdnet.AcousticDataEncodingResult`

The settings of a session are the parameters of the method that creates it
(:ref:`acoustic-models-parameters`). :ref:`Sessions <sessions-service>` shows how to
keep one open in a service or a user interface, and :ref:`pipeline-session` what
happens inside it.

.. _api-sessions-with-block:

The ``with`` block
------------------

Entering the block starts the processes and returns the session itself. Leaving it
calls :meth:`~birdnet.AcousticSessionBase.end` and waits for the processes
(:ref:`pipeline-leaving`), also when an exception leaves the block, which it does not
suppress.

Entering raises :exc:`RuntimeError` when the session is already open, in a process that
is still importing your main script unless the session uses ``fork``
(:ref:`processes-main-guard`), on a Mac's GPU when the model does not start with CoreML
(:ref:`mac-gpu-failures`), and with ``fork`` and the ``tf`` backend when your process
cannot load the model (:ref:`known-limitations-fork-entry`). It does not wait for the
workers to load the model: a model they cannot load fails the first run
(:ref:`errors-first-run`, :ref:`errors-phases`).

.. _api-sessions-state-errors:

Calls in the wrong state
^^^^^^^^^^^^^^^^^^^^^^^^

Entering an open session, and ``run``, ``run_arrays``, ``cancel`` or ``end`` outside the
block, raise :exc:`RuntimeError`. :ref:`sessions-states` gives the rules for every
state, and :ref:`sessions-recover` what to do after a cancelled or failed run.

.. versionchanged:: next
   ``run`` and ``run_arrays`` outside the ``with`` block, and entering a session that is
   already open, raise :exc:`RuntimeError`.

.. _api-sessions-threads:

Threads and parallel sessions
-----------------------------

``run`` and ``run_arrays`` block the calling thread until the run is done. Call them on
one session from one thread at a time; :meth:`~birdnet.AcousticSessionBase.cancel` can
be called from any thread. Two open sessions can run at the same time, each from its
own thread: pass ``n_workers`` to each, since with ``None`` each plans its workers for
the memory available when it is created (:ref:`performance-default-workers`).

.. _api-sessions-prediction:

Prediction sessions
-------------------

:doc:`/guides/scores`, :doc:`/guides/analyze-recordings` and
:doc:`/guides/audio-arrays` explain the rules behind ``run`` and ``run_arrays``.

.. autoclass:: AcousticPredictionSession
   :members: run, run_arrays

.. _api-sessions-encoding:

Encoding sessions
-----------------

:doc:`/guides/embeddings` shows how to use the embeddings.

.. autoclass:: AcousticEncodingSession
   :members: run, run_arrays

.. _api-sessions-base:

Cancel, end and type annotations
--------------------------------

Both session classes inherit ``cancel`` and ``end`` from
:class:`~birdnet.AcousticSessionBase`. ``cancel`` is how a progress callback or a stop
button stops a run (:ref:`progress-cancel`).

Annotate code that takes either session with the union of the two classes; a type
checker then types the result of ``run`` as the union of their result classes:

.. code-block:: python

   import birdnet

   Session = birdnet.AcousticPredictionSession | birdnet.AcousticEncodingSession
   Result = birdnet.AcousticFilePredictionResult | birdnet.AcousticFileEncodingResult


   def analyze(session: Session, path: str) -> Result:
     return session.run(path)


   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     for session in (model.predict_session(), model.encode_session()):
       with session:
         result = analyze(session, "soundscape.wav")
       print(type(session).__name__, type(result).__name__)

.. code-block:: text

   AcousticPredictionSession AcousticFilePredictionResult
   AcousticEncodingSession AcousticFileEncodingResult

The base class suits only code that cancels or ends a session, because it types the
result of ``run`` with an internal class. It is generic, so ``mypy --strict`` wants
``birdnet.AcousticSessionBase[Any, Any, Any]`` (:ref:`typing-annotations`).

.. autoclass:: AcousticSessionBase
   :members: cancel, end
