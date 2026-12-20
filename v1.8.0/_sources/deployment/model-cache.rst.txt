Model cache and offline use
===========================

The first load of an official model downloads its files into birdnet's app data
folder, and later loads read them from there. :doc:`The model cache reference
</reference/cache>` states the rules behind these tasks.

.. _model-cache-location:

Choose where models are stored
------------------------------

.. code-block:: bash

   export BIRDNET_APP_DATA=/data/birdnet-models

birdnet uses the folder as it is, and reads the variable whenever it needs a path, so
setting :data:`os.environ` before the first :func:`~birdnet.load` works too. Without
it, the models go into the platform's folder for application data, such as
``~/.local/share/birdnet`` on Linux (:ref:`cache-location`). In a container or a CI
job, point it at storage that outlives the run.

.. versionchanged:: 1.4.0
   birdnet reads ``BIRDNET_APP_DATA`` whenever it needs a path, not only once at import.

.. _model-cache-fill:

Download models ahead of time
-----------------------------

:func:`~birdnet.load` downloads what is missing, so ``fill_cache.py``, which loads each
model your analyses use once, fills the cache:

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

Run it where the runtime of every backend in the list is installed:

.. code-block:: bash

   BIRDNET_APP_DATA=/data/birdnet-models python fill_cache.py

Each model, backend and precision has files of its own (:ref:`cache-inventory`), so
list every combination you load. ``library="litert"`` fills the ``tf`` files without
TensorFlow. Perch v2 needs :func:`~birdnet.load_perch_v2` once for each ``device``
you use.

.. _model-cache-offline:

Work offline
------------

On a machine without network access, and in runs that must not download, set
``BIRDNET_OFFLINE`` (:ref:`environment-offline`):

.. code-block:: bash

   export BIRDNET_OFFLINE=1

A load whose files are in the cache works as usual. A load that misses a file raises
``DownloadError``, a :exc:`ValueError`, at once (:ref:`downloads-errors`). Only
:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download
(:ref:`cache-offline`).

.. versionadded:: 1.5.0
   ``BIRDNET_OFFLINE``.

.. _model-cache-copy:

Copy a cache to another machine
-------------------------------

Copy the app data folder with its modification times, such as with ``cp -p``, and point
``BIRDNET_APP_DATA`` at the copy; without them, loads of 3.0 and geo 4.0 models hash
their label files again. The same birdnet release uses a copy in any folder; another release
downloads the files that fail its checks (:ref:`cache-identity`). To copy only some
models, take each model's folder, the label file in ``acoustic-models/v3.0/``,
``geo-models/v3.0/`` or ``geo-models/v4.0/`` and, for a geo model, ``taxonomy-v3`` or
``taxonomy-v4`` (:ref:`cache-layout`).

.. _model-cache-share:

Share a cache between machines and accounts
-------------------------------------------

1. Fill the folder with ``fill_cache.py`` from one account before the jobs start, or
   jobs that start together each download the models (:ref:`cache-locks`).
2. Give the other accounts read access, here for the group that owns each file:

   .. code-block:: bash

      chmod -R g+rX /data/birdnet-models

   On Linux and macOS, the model files are readable by their owner only
   (:ref:`cache-file-modes`).
3. Set ``BIRDNET_OFFLINE=1`` in the jobs, and run the same birdnet release in all of
   them.

A load from a filled cache needs no write access. ``show_stats="benchmark"`` and
``birdnet-benchmark`` write ``acoustic-benchmarks/`` into it, and a session on a Mac's
GPU ``coreml-v1/``.

.. _model-cache-firewall:

Let downloads through a firewall or proxy
-----------------------------------------

birdnet downloads over HTTPS from these hosts, and follows redirects to others:

.. bn-download-hosts::

The downloads take a proxy from ``HTTPS_PROXY`` and, for a proxy that inspects TLS, a
certificate bundle from ``REQUESTS_CA_BUNDLE``:

.. code-block:: bash

   HTTPS_PROXY=http://proxy.example.org:3128 python fill_cache.py

Each file gives up after
:bn-const:`birdnet.utils.downloads._DOWNLOAD_ATTEMPTS | int` attempts, each from the
first byte (:ref:`cache-downloads`); over a poor connection, fill the cache elsewhere
and copy it.

.. _model-cache-clean-up:

Remove the files of other releases
----------------------------------

birdnet does not delete the model files of other releases. This script prints each
model file or folder next to yours that none of your models uses, without downloading:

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

Delete what it prints only while no birdnet process runs; another installed release
that uses the folder downloads it again. The script leaves out label files and the
taxonomy (:ref:`cache-clean-up`).

.. _model-cache-ci:

Cache the models in CI
----------------------

1. Set ``BIRDNET_APP_DATA`` to a folder that the CI system keeps between runs.
2. Key that folder on the birdnet release and the list of models, since a release can
   change its files and does not delete the old ones. This prints the release:

   .. code-block:: bash

      python -c "from importlib.metadata import version; print(version('birdnet'))"

3. Fill the folder with ``fill_cache.py`` in a step that may download.
4. Run the tests with ``BIRDNET_OFFLINE=1``.
