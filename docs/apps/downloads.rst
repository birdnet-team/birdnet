Download progress
=================

:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download the files of an
official model that are missing from the model cache, up to three per call, in the
calling thread before they return. A download progress callback receives the events of
these downloads, so that an application can show them, log them or cancel one. This page
also shows how to catch a failed download; :doc:`/reference/cache` states the retry,
lock and file rules.

.. _downloads-register:

Register a callback
-------------------

A download progress callback is a function that takes one
:class:`~birdnet.DownloadProgress`. This script registers one while it loads BirdNET
3.0, and logs the progress of each file in steps of 10 %:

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

A load that finds its files in the cache does not call the callback, so from the second
run on the script prints its last line only.

* :func:`~birdnet.download_progress_callback` registers the callback for a ``with``
  block, :func:`~birdnet.set_download_progress_callback` until you replace it (``None``
  unregisters); :func:`~birdnet.get_download_progress_callback` returns it. Annotate a
  variable that holds one with :data:`~birdnet.DownloadProgressCallback`.
* One callback serves the whole process. birdnet calls it in the thread that called
  ``load``, and the download waits while it runs.
* birdnet looks the callback up as the download of each file starts, so a change applies
  from the next file on.
* While a callback is registered, downloads show no progress bar on standard error. A
  retry is still logged as a warning (:ref:`cache-downloads`).

.. versionadded:: 1.1.0
   The download progress callback.

In a GUI, call ``load`` on a thread of its own (:ref:`processes-gui`) and pass each
event to the interface thread, for example through a :class:`queue.Queue`. Where
several threads load models, register one callback at startup with
``set_download_progress_callback``: a ``with`` block restores on exit the callback it
found on entry, and so undoes what another thread registered in the meantime.

.. _downloads-events:

Read the events
---------------

The download of each file sends events named by
:attr:`~birdnet.DownloadProgress.status`, a :data:`~birdnet.DownloadStatus`. Unless the
callback cancels it (:ref:`downloads-cancel`), it ends with exactly one ``"finished"``
or ``"failed"``, for which :attr:`~birdnet.DownloadProgress.is_terminal` is ``True``:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 16 46 38

   * - Status
     - Sent
     - Fields
   * - ``"started"``
     - Once per attempt, before the request.
     - ``attempt`` counts from 1; ``bytes_done`` is 0, since every attempt starts at
       the first byte.
   * - ``"progress"``
     - After the first chunk of an attempt, then at most once every
       :bn-const:`birdnet.utils.download_progress._PROGRESS_MIN_INTERVAL_S` s while
       data arrives.
     - ``bytes_done`` and ``fraction`` grow.
   * - ``"retrying"``
     - After a failed attempt, before the wait for the next one.
     - ``error`` holds the error's text, ``retry_in_s`` the wait.
   * - ``"finished"``
     - The server sent status 200 and every byte of the file.
     - ``bytes_done`` equals ``bytes_total``.
   * - ``"failed"``
     - The last attempt failed, or an error that is not retried occurred. The load
       raises that error next.
     - ``error`` holds its text.

``bytes_total`` is the size that birdnet declares for the file, for a zip the size of
the zip (:ref:`cache-inventory`), from ``"started"`` on; ``max_attempts`` is
:bn-const:`birdnet.utils.downloads._DOWNLOAD_ATTEMPTS | int`. Three cases need care:

* **Offline.** A download that ``BIRDNET_OFFLINE`` refuses sends one event only,
  ``"failed"``, with ``attempt`` 0 and ``bytes_total`` ``None``.
* **After "finished".** The load still checks the file's digest where it has one,
  unpacks a zip or generates label files. A digest that does not match raises
  :exc:`RuntimeError` with no ``"failed"`` event, so keep a busy display until ``load``
  returns.
* **Waiting.** A load that waits for another process's download of the same zip, 3.0
  label file or taxonomy sends no event meanwhile (:ref:`cache-locks`). The ``tf``,
  ``onnx`` and ``pt`` files of a 3.0 model take no lock, so each process downloads and
  reports its own copy.

.. _downloads-descriptions:

Tell the files of a load apart
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key the files of one load on :attr:`~birdnet.DownloadProgress.description` or
:attr:`~birdnet.DownloadProgress.url`. The descriptions, in the order a load downloads
the files (:ref:`cache-inventory-order`), with ``<backend>`` and ``<precision>`` taken
from the call:

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 30 70

   * - Model and backend
     - ``description``
   * - Acoustic 3.0, ``tf``, ``onnx`` or ``pt``
     - ``Downloading acoustic model v3.0 labels``, then ``Downloading acoustic model
       v3.0 (<backend>, <precision>)``
   * - Acoustic 3.0, ``pb``
     - ``Downloading acoustic model v3.0 (pb)``, then ``Downloading acoustic model v3.0
       labels``
   * - Geo 3.0, ``tf``, ``onnx`` or ``pt``
     - ``Downloading geo model v3.0 labels``, ``Downloading shared v3.0 taxonomy``, then
       ``Downloading geo model v3.0 (<backend>, <precision>)``
   * - Geo 3.0, ``pb``
     - The label file and the taxonomy as above, then ``Downloading geo model v3.0
       (pb)``
   * - Acoustic 2.4
     - ``Downloading acoustic model v2.4 (tf, <precision>)`` or ``Downloading acoustic
       model v2.4 (pb)``
   * - Geo 2.4
     - ``Downloading geo model v2.4 (tf)`` or ``Downloading geo model v2.4 (pb)``
   * - Perch v2
     - ``Downloading Perch v2 model (cpu)`` or ``Downloading Perch v2 model (gpu)``,
       by the ``device`` of :func:`~birdnet.load_perch_v2`

.. _downloads-cancel:

Cancel a download
-----------------

Raise an exception in the callback to cancel the download it reports. This script loads
the model on a worker thread and cancels when the interface sets an event:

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

What a cancel does:

* The download stops without a retry and sends no further event, not even
  ``"failed"``, and ``load`` raises your exception unchanged.
* Nothing of the cancelled file stays in the cache, whichever event you raise on. Files
  the load finished before it stay, such as the label file that a 3.0 ``onnx`` model
  downloads before its model file.
* A cancel takes effect at the next event: raised on ``"started"``, before the request;
  on ``"retrying"``, before the wait. A stalled connection sends no event until its
  request times out (:ref:`cache-downloads`), and the wait before a retry sends none.
* An exception raised on ``"failed"`` is ignored, and the download's own error
  propagates.

.. _downloads-errors:

Catch a failed download
-----------------------

A failed download raises one of three kinds of exception
(:ref:`loading-download-errors`). ``DownloadError`` is a subclass of
:exc:`ValueError`: catch it by its own class, so that an argument that ``load`` refuses
with a :exc:`ValueError` (:ref:`loading-check-order`) is not mistaken for a failed
download:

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
(:ref:`cache-offline`), and otherwise the HTTP status of the last attempt: a status
other than 200, or 200 for a transfer of the wrong size. Without the import, a callback
recognizes the refusal by a ``"failed"`` event with ``attempt`` 0.
:ref:`Troubleshooting <troubleshooting-downloads>` explains each message.

.. _downloads-ahead:

Download before first use
-------------------------

To keep downloads out of the first analysis, load each model your application uses once
in a setup step, such as an installer or a first-start dialog, with a callback that
shows the progress; :ref:`the model cache guide <model-cache-fill>` has a script for a
list of models. Where the application must not download later, set
``BIRDNET_OFFLINE=1`` for it: a model missing from the cache then fails the load at
once (:ref:`model-cache-offline`).
