Acoustic sessions
=================

An acoustic session keeps the processes of an analysis running, each worker with its
model loaded, for any number of runs. You get one from the ``predict_session`` or
``encode_session`` method of an acoustic model, not from a constructor, and run it
inside a ``with`` block. This page states the contract of that block and documents
:class:`~birdnet.AcousticPredictionSession`, :class:`~birdnet.AcousticEncodingSession`
and their base class :class:`~birdnet.AcousticSessionBase`.

.. currentmodule:: birdnet

Each of the three acoustic model classes creates both kinds of session
(:ref:`analysis methods of the acoustic models <acoustic-models-methods>`), and each
kind returns one result class for files and one for arrays:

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

The settings of a session are the parameters of ``predict_session`` and
``encode_session`` (:ref:`parameters of the acoustic models
<acoustic-models-parameters>`). The :ref:`Sessions <sessions-service>` page shows how to
keep a session open in a service or a user interface, and the pipeline reference
describes what happens inside it (:ref:`pipeline-session`).

.. _api-sessions-with-block:

The ``with`` block
------------------

A session runs only while its ``with`` block is open. Entering the block
(``__enter__``) and leaving it (``__exit__``) keep this contract:

* Entering starts the session's processes and returns the session itself, so
  ``with model.predict_session() as session:`` binds the object that
  ``predict_session`` returned. You can also create the session first, which checks
  the settings and starts nothing, and enter it later: ``with session:``.
* Leaving calls :meth:`~birdnet.AcousticSessionBase.end` and waits for the processes
  (:ref:`pipeline-leaving`), also when an exception leaves the block. It does not
  suppress that exception, which reaches your code once leaving is done.

Entering raises :exc:`RuntimeError`:

* when the session is already open (:ref:`api-sessions-state-errors`);
* in a process that is still importing your main script, unless the session uses the
  ``fork`` start method (:ref:`processes-main-guard`);
* on a Mac's GPU, when the model does not start with CoreML (:ref:`mac-gpu-failures`);
* under the ``fork`` start method with the ``tf`` backend, when your process cannot
  load the model the workers would inherit
  (:errmsg:`Error during backend initialization: …`), which leaves processes behind
  (:ref:`known limitation <known-limitations-fork-entry>`).

Entering does not wait for the workers to load the model. A model they cannot load,
such as on a GPU their runtime cannot use, fails the first run instead
(:ref:`errors-first-run`). :ref:`Error handling <errors-phases>` lists what each phase
of an analysis raises.

.. _api-sessions-state-errors:

Calls in the wrong state
^^^^^^^^^^^^^^^^^^^^^^^^

These calls raise :exc:`RuntimeError` when the session is not in the state they need:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 32 68

   * - Call
     - Message
   * - ``with session:`` while the session is open
     - :errmsg:`This session is already open: 'with session:' cannot be nested.`
   * - ``run`` or ``run_arrays`` while it is not open
     - :errmsg:`This session is not open: call run() and run_arrays() inside a 'with
       session:' block.`
   * - ``cancel`` or ``end`` while it is not open
     - :errmsg:`Pipeline is not initialized.`

.. versionchanged:: next
   ``run`` and ``run_arrays`` outside the ``with`` block, and entering a session that is
   already open, raise :exc:`RuntimeError` with the messages above.

``run`` and ``run_arrays`` check their inputs before the state of the session, so
outside the block an invalid input raises its own error, not the one in the table. Two
of these checks raise :exc:`RuntimeError` as well:

* ``run`` raises :errmsg:`Number of input files (…) exceeds the maximum allowed (…).`
  for more files than the session's ``max_n_files``.
* ``run_arrays`` of a session created with ``on_file_complete`` raises
  :errmsg:`on_file_complete is only supported for file inputs (run), not run_arrays.`
  before any other check.

The :doc:`/apps/sessions` page gives the rules for every state of a session
(:ref:`sessions-states`) and what to do after a cancelled or failed run
(:ref:`sessions-recover`).

.. _api-sessions-threads:

Threads and parallel sessions
-----------------------------

``run`` and ``run_arrays`` block the thread that calls them until the run is done.
Nothing makes a second call wait for the first, so call them on one session from one
thread at a time. :meth:`~birdnet.AcousticSessionBase.cancel` can be called from any
thread.

Two sessions that are open at the same time can run at the same time, each from its
own thread. Pass ``n_workers`` to each of them: with ``n_workers=None``, each session
plans its workers for the memory that is available when it is created
(:ref:`performance-default-workers`).

.. _api-sessions-prediction:

Prediction sessions
-------------------

A prediction session returns the best classes of each segment with their values: scores
by default, logits for Perch v2. Three guides explain the rules behind ``run`` and
``run_arrays``:

* :doc:`/guides/scores`: the values of each model, and how ``top_k``, thresholds and
  the species list select the classes;
* :doc:`/guides/analyze-recordings`: how ``run`` finds and orders files;
* :doc:`/guides/audio-arrays`: how ``run_arrays`` reads arrays.

.. autoclass:: AcousticPredictionSession
   :members: run, run_arrays

.. _api-sessions-encoding:

Encoding sessions
-----------------

An encoding session returns one embedding per segment instead of scores; the
:doc:`/guides/embeddings` guide shows how to use them. Not every model has embeddings:
the Embeddings columns of the :doc:`/reference/support-matrix` say which do, and
``encode_session`` raises :exc:`ValueError` with
:errmsg:`loaded backend does not support embeddings` for one that does not. A custom
TFLite file that :func:`~birdnet.load_custom` did not inspect can pass this check and
fail during the run instead (:ref:`custom-classifiers-validity`).

.. autoclass:: AcousticEncodingSession
   :members: run, run_arrays

.. _api-sessions-base:

Cancel, end and type annotations
--------------------------------

Both session classes inherit :meth:`~birdnet.AcousticSessionBase.cancel` and
:meth:`~birdnet.AcousticSessionBase.end` from :class:`~birdnet.AcousticSessionBase`.
``cancel`` is how a progress callback or the stop button of a user interface stops a
run (:ref:`progress-cancel`).

**Code that takes either session.** Annotate it with the union of the two classes. A
type checker then types the result of ``run`` and ``run_arrays`` as the union of their
result classes:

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

It prints each session class with the class of its result:

.. code-block:: text

   AcousticPredictionSession AcousticFilePredictionResult
   AcousticEncodingSession AcousticFileEncodingResult

**Code that only cancels or ends a session.** The base class suits it. For code that
uses a result, take the union above: the base class types ``run`` as returning
``birdnet.core.base.ResultBase``, a class outside the public API. It is generic in three
type parameters, two of which take internal classes. mypy 2.3.0 with ``--strict``
refuses the bare name with
:extmsg:`Missing type arguments for generic type "AcousticSessionBase"` and accepts
``birdnet.AcousticSessionBase[Any, Any, Any]``, with :data:`typing.Any`.

:doc:`/apps/typing` covers type checking with birdnet in general and names the
annotations for code that takes more than one class (:ref:`typing-annotations`).

.. autoclass:: AcousticSessionBase
   :members: cancel, end
