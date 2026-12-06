Model cache and offline use
===========================

The first load of an official model downloads its files into one folder, birdnet's app
data folder, and later loads read them from there. This page shows how to place that
folder, fill it ahead of time, use it without network access, copy and share it, let
its downloads through a firewall, clean it up and keep it in CI.
:doc:`The model cache reference </reference/cache>` states the rules these tasks rely
on.

.. _model-cache-location:

Choose where models are stored
------------------------------

Set ``BIRDNET_APP_DATA`` to the folder birdnet should use:

.. code-block:: bash

   export BIRDNET_APP_DATA=/data/birdnet-models

birdnet uses the value as it is, without adding a ``birdnet`` folder to it. It reads the
variable whenever it needs a path, so setting it in :data:`os.environ` before the first
:func:`~birdnet.load` works too.

Without the variable, the models go into a folder named ``birdnet`` in the platform's
folder for application data, such as ``~/.local/share/birdnet`` on Linux. In a container
or a CI job whose home folder does not outlive the run, point the variable at storage
that does; otherwise every run downloads the models again.

The :ref:`Location <cache-location>` section of the model cache reference lists the
default folder of each platform and the exact rules, such as what an empty value means,
which ``BIRDNET_APP_DATA=$CACHE`` sets where ``CACHE`` is unset, and what importing
birdnet does on Windows without ``APPDATA``.

.. versionchanged:: 1.4.0
   birdnet reads ``BIRDNET_APP_DATA`` whenever it needs a path, not only once at import.

.. _model-cache-fill:

Download models ahead of time
-----------------------------

birdnet has no public function that only downloads. :func:`~birdnet.load` downloads
what is missing and returns the model, so a script that loads each model once fills the
cache. Save this script as ``fill_cache.py`` and list the models your analyses load in
``MODELS``. This list holds BirdNET 3.0 and the geo model, which predicts the species
expected at a location and week, on the ``onnx`` backend:

.. code-block:: python

   import birdnet

   # The models your analyses load: model type, version, backend, precision.
   MODELS = [
     ("acoustic", "3.0", "onnx", "fp32"),
     ("geo", "3.0", "onnx", "fp32"),
   ]

   for model_type, version, backend, precision in MODELS:
     model = birdnet.load(model_type, version, backend, precision=precision)
     print(model_type, version, backend, precision, model.model_path.name)

``load`` checks that the runtime of the backend is installed before it downloads, so run
the script on a machine that has the runtime of every backend in the list, with
``BIRDNET_APP_DATA`` set to the folder to fill:

.. code-block:: bash

   BIRDNET_APP_DATA=/data/birdnet-models python fill_cache.py

It prints the model file that each load found or downloaded:

.. code-block:: text

   acoustic 3.0 onnx fp32 model-fp32-1486452fd754.onnx
   geo 3.0 onnx fp32 model-fp32-0de81d222c23.onnx

One load fills the files of one model, backend and precision, which :ref:`the download
inventory <cache-inventory>` lists with their sizes:

* Each precision is a file of its own, and each backend has its own label files, so
  list every combination your analyses load.
* The species names come in every language, whatever ``lang`` is.
* Perch v2 is not loaded by ``load``: call :func:`~birdnet.load_perch_v2` once for each
  ``device`` you use, since ``"CPU"`` and ``"GPU"`` are two downloads.

The Runtime column of :doc:`/reference/support-matrix` names the runtime of each
backend. The ``tf`` backend downloads the same file for both libraries, so
``library="litert"`` fills it where LiteRT is installed but TensorFlow is not. The geo
3.0 ``tf`` model is the exception: it loads only with TensorFlow 2.18 or 2.19
(:ref:`support-matrix-geo-3-0-tf`) and raises before it downloads with any other
runtime.

.. _model-cache-offline:

Work offline
------------

On a machine without network access, and in runs that must not download, set
``BIRDNET_OFFLINE`` to ``1`` or another of
:ref:`the values that turn it on <environment-offline>`:

.. code-block:: bash

   export BIRDNET_OFFLINE=1

With the variable set, a load whose files are in the cache works as usual, and
generates the label files of a 3.0 model from cached files where they need generating.
A load that misses a file raises ``DownloadError`` at once: :errmsg:`Not downloading …
to …: …=… disables all downloads.` In a cache that it cannot write to, it raises an
:exc:`OSError` such as :exc:`PermissionError` instead. ``DownloadError`` is a subclass
of :exc:`ValueError` in ``birdnet.utils.downloads`` and is not part of the public API.
Only :func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download;
:func:`~birdnet.load_custom` and the analyses never do.

:ref:`The model cache reference <cache-offline>` states the rules and shows how to test
whether a model is cached, and :ref:`the downloads page <downloads-errors>` how to catch
the error.

.. versionadded:: 1.5.0
   ``BIRDNET_OFFLINE``.

.. _model-cache-copy:

Copy a cache to another machine
-------------------------------

Copy the app data folder and point ``BIRDNET_APP_DATA`` at the copy. Keep the
modification times, which birdnet compares to the nanosecond: ``cp -p`` keeps them, and
the ``rsync -a`` that macOS 15 ships did not in a test. Without them, the first load of
each 3.0 model and backend hashes its label files and records their new times; in a
copy it cannot write, every load hashes them.

To copy only the models you need, take the folder of each model and backend together
with what a 3.0 model keeps outside it: its label file in ``acoustic-models/v3.0/`` or
``geo-models/v3.0/`` and, for the geo model, the ``taxonomy-v3`` folder
(:ref:`cache-layout`). Without them, a load downloads them again, or raises while
``BIRDNET_OFFLINE`` is set. You can leave out the ``labels`` folders of the 3.0 models:
the first load generates them from the model's label file, and for the geo model the
taxonomy, without a download, if it can write to the folder.

The models and their labels record no paths: a load checks names, sizes, digests,
modification times and download URLs (:ref:`cache-identity`), so the birdnet release
that filled the cache uses a copy in any folder as it is. Only the folders in
``coreml-v1/`` depend on the model's path, so a session on a Mac's GPU prepares the
model again for a copy in another folder.

Another birdnet release uses only the files that pass its own checks: it downloads the
others, or raises while ``BIRDNET_OFFLINE`` is set, and generates the label files again
where they fail (:ref:`cache-identity`).

A model file without a cache around it, such as one downloaded by hand or copied from
another machine, loads with :func:`~birdnet.load_custom` and a label file, except
Perch v2 (:ref:`custom-classifiers-official-files`).

.. _model-cache-share:

Share a cache between machines and accounts
-------------------------------------------

Jobs on several machines, or under several accounts, can use one folder on shared
storage. Set it up in three steps:

1. Fill the folder with ``fill_cache.py`` from one machine and one account before the
   jobs start.
2. Give the other accounts read access, here for the group that owns each file and
   folder:

   .. code-block:: bash

      chmod -R g+rX /data/birdnet-models

3. Set ``BIRDNET_OFFLINE=1`` in the jobs, so that a model missing from the cache fails a
   job at once instead of being downloaded by every job, and run the same birdnet
   release in all of them (`Copy a cache to another machine`_).

Without the first step, jobs that start together on an empty cache each download the
3.0 model files of ``tf``, ``onnx`` and ``pt``, a job that waits for another's download
of a 3.0 label file or the taxonomy gives up after 300 s with :exc:`TimeoutError`, and
two machines can download the same zip at once (:ref:`cache-locks`). Without the
second, the load of another account fails with :exc:`PermissionError` on Linux and
macOS, where those model files, the label files of the 3.0 models and the taxonomy are
readable by their owner only (:ref:`cache-file-modes`).

A load from a cache that holds every file it needs takes no lock and needs no write
access (:ref:`cache-identity`). Two features still write into the folder during an
analysis: ``show_stats="benchmark"`` and the ``birdnet-benchmark`` command write
``acoustic-benchmarks/``, and a session on a Mac's GPU writes ``coreml-v1/``.

.. _model-cache-firewall:

Let downloads through a firewall or proxy
-----------------------------------------

birdnet downloads over HTTPS from these hosts:

.. bn-download-hosts::

:ref:`The download inventory <cache-inventory>` says which file comes from which host.
A server can redirect a download to a host this list does not name, and birdnet follows
the redirect, so allow those hosts too.

The downloads go through the ``requests`` package, which takes a proxy from
``HTTPS_PROXY`` and, for a proxy that inspects TLS, a certificate bundle from
``REQUESTS_CA_BUNDLE`` (:ref:`environment-libraries`):

.. code-block:: bash

   HTTPS_PROXY=http://proxy.example.org:3128 python fill_cache.py

Every attempt starts the file from its first byte, and the download of each file gives
up after at most :bn-const:`birdnet.utils.downloads._DOWNLOAD_ATTEMPTS | int` attempts
(:ref:`cache-downloads`). Where a connection drops too often to finish the large
files, fill the cache on another machine and copy it (`Copy a cache to another
machine`_).

.. _model-cache-clean-up:

Remove the files of other releases
----------------------------------

birdnet does not delete the model files of other releases, so after an upgrade those
of the earlier release can stay in the cache next to the new ones. This script prints
the full path of each model file or folder that lies next to one of your models and
that none of them uses: the copies of other releases, and the precisions you did not
list. It loads with ``BIRDNET_OFFLINE`` set, so it downloads nothing:

.. code-block:: python

   import os

   import birdnet

   # Raise for a missing model instead of downloading it.
   os.environ["BIRDNET_OFFLINE"] = "1"

   MODELS = [
     ("acoustic", "3.0", "onnx", "fp32"),
     ("geo", "3.0", "onnx", "fp32"),
   ]

   used = set()
   for model_type, version, backend, precision in MODELS:
     model = birdnet.load(model_type, version, backend, precision=precision)
     used.add(model.model_path)

   for folder in sorted({path.parent for path in used}):
     for path in sorted(folder.glob("model-*")):
       if path not in used:
         print(path)

Delete what it prints only while no birdnet process runs. If another installed birdnet
release uses the same folder, it downloads what you deleted again.

The script leaves out the label files of the 3.0 models and the taxonomy, because no
public attribute names the ones this release reads; :ref:`the download inventory
<cache-inventory>` lists their sizes. :ref:`The model cache reference <cache-clean-up>`
says what deleting each part of the cache costs.

.. _model-cache-ci:

Cache the models in CI
----------------------

Four steps keep the models between CI runs and the downloads out of the tests:

1. Set ``BIRDNET_APP_DATA`` to a folder that the CI system keeps between runs.
2. Make the folder's cache key from the birdnet release and the list of models you
   load. A release can change the files it downloads and does not delete the old ones,
   so a key with the release gives each release a folder of its own. This command
   prints the installed release:

   .. code-block:: bash

      python -c "from importlib.metadata import version; print(version('birdnet'))"

3. Fill the folder in a step that may download, with ``fill_cache.py`` from `Download
   models ahead of time`_.
4. Run the tests with ``BIRDNET_OFFLINE=1``: a model that the fill step did not cache
   then fails at once instead of being downloaded during the tests.
