Download progress
=================

:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download the files of an
official model that are missing from the model cache, in the calling thread. A download
progress callback receives the events of these downloads, so that an application can
show them, log them or cancel one. :doc:`/reference/cache` states the retry, lock and
file rules.

.. _downloads-register:

Register a callback
-------------------

A download progress callback takes one :class:`~birdnet.DownloadProgress`. This script
logs the progress of each file in steps of 10 %:

.. code-block:: python

   import birdnet

   # The last tenth of each file that was logged.
   logged: dict[str, int] = {}


   def log_download(event: birdnet.DownloadProgress) -> None:
     name = event.description
     if event.status == "started":
       logged[name] = -1
       print(f"{name}: attempt {event.attempt} of {event.max_attempts}")
     elif event.status == "progress" and event.fraction is not None:
       tenth = int(event.fraction * 10)
       if tenth > logged[name]:
         logged[name] = tenth
         print(f"{name}: {tenth * 10} %")
     elif event.status == "retrying":
       print(f"{name}: {event.error}, next attempt in {event.retry_in_s:.0f} s")
     elif event.status == "failed":
       print(f"{name}: failed, {event.error}")
     elif event.status == "finished":
       print(f"{name}: finished")


   with birdnet.download_progress_callback(log_download):
     model = birdnet.load("acoustic", "3.0", "onnx")
   print("model file:", model.model_path.name)

* :func:`~birdnet.download_progress_callback` registers the callback for a ``with``
  block, :func:`~birdnet.set_download_progress_callback` until you replace it (``None``
  unregisters).
* One callback serves the whole process. birdnet calls it in the thread that called
  ``load``, and the download waits while it runs. A load that finds its files in the
  cache does not call it.
* While a callback is registered, downloads show no progress bar on standard error.

Where several threads load models, register one callback at startup with
``set_download_progress_callback``: a ``with`` block restores on exit the callback it
found on entry, and so undoes what another thread registered meanwhile.

.. versionadded:: 1.1.0
   The download progress callback.

.. _downloads-events:

Read the events
---------------

The download of each file sends ``"started"`` once per attempt, ``"progress"`` while
data arrives and ``"retrying"`` before another attempt, and ends with exactly one
``"finished"`` or ``"failed"`` (:class:`~birdnet.DownloadProgress` describes each). Key
the files of one load on ``description`` or ``url``. Two stretches send no event: after
``"finished"`` the load still checks the file and unpacks or generates files, so keep a
busy display until ``load`` returns, and a load that waits for another process's
download sends nothing meanwhile (:ref:`cache-locks`).

.. _downloads-cancel:

Cancel a download
-----------------

Raise an exception in the callback to cancel the download it reports. In a GUI,
``load`` runs on a thread of its own (:ref:`processes-gui`), and the interface sets an
event:

.. code-block:: python

   import threading
   from concurrent.futures import ThreadPoolExecutor

   import birdnet


   class DownloadCancelled(Exception):
     pass


   cancel_requested = threading.Event()


   def on_download(event: birdnet.DownloadProgress) -> None:
     # Hand the event to the interface here, then honor a cancel request.
     if cancel_requested.is_set():
       raise DownloadCancelled(event.description)


   birdnet.set_download_progress_callback(on_download)
   with ThreadPoolExecutor(max_workers=1) as executor:
     future = executor.submit(birdnet.load, "acoustic", "3.0", "onnx")
     # The event loop runs here; a cancel button calls cancel_requested.set().
     try:
       model = future.result()
     except DownloadCancelled as error:
       print("Cancelled:", error)
     else:
       print("Loaded:", model.model_path.name)

``load`` raises your exception unchanged, the download stops without a retry, and
nothing of the cancelled file stays in the cache; files the load finished before stay.
The cancel takes effect at the next event, so a stalled connection holds it until its
request times out (:ref:`cache-downloads`). An exception raised on ``"failed"`` is
ignored.

.. _downloads-errors:

Catch a failed download
-----------------------

``DownloadError`` is a subclass of :exc:`ValueError`: catch it by its own class, so that
an argument that ``load`` refuses with a :exc:`ValueError` is not mistaken for a failed
download (:ref:`loading-download-errors`):

.. code-block:: python

   import birdnet
   from birdnet.utils.downloads import DownloadError

   try:
     model = birdnet.load("acoustic", "3.0", "onnx")
   except DownloadError as error:
     if error.status_code is None:
       raise SystemExit(f"Not cached, and downloads are off: {error}") from error
     raise SystemExit(f"The server did not deliver the file: {error}") from error
   except OSError as error:
     # Network errors after the last attempt, a timed-out lock wait, file errors.
     raise SystemExit(f"The download failed: {error}") from error
   except RuntimeError as error:
     # A file that failed its checksum or label check.
     raise SystemExit(f"A downloaded file is not valid: {error}") from error
   print("Loaded:", model.model_path.name)

``DownloadError`` is not part of the public API, so its module path can change in a
release. Its ``status_code`` is ``None`` for a download that ``BIRDNET_OFFLINE`` refused
(:ref:`cache-offline`).

.. _downloads-ahead:

Download before first use
-------------------------

Load each model your application uses once in a setup step, such as an installer or a
first-start dialog, with a callback that shows the progress
(:ref:`model-cache-fill`). Where the application must not download later, set
``BIRDNET_OFFLINE=1``: a model missing from the cache then fails the load at once
(:ref:`model-cache-offline`).
