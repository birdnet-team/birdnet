Model cache
===========

birdnet keeps the official models it downloads, their labels and a few working files in
one folder, its app data folder. This page states where that folder is, what it holds,
how birdnet decides that a cached file is current, how downloads behave and fail, how
processes share the folder, and what is safe to delete. :doc:`/deployment/model-cache`
shows how to place, fill, share and clean a cache, and :doc:`/apps/downloads` how to
report downloads in an application.

.. _cache-location:

Location
--------

The app data folder is the value of ``BIRDNET_APP_DATA`` when that environment variable
is set. Otherwise it is a folder named ``birdnet`` in the platform's folder for
application data:

.. list-table::
   :header-rows: 1

   * - Platform
     - Default folder
   * - Linux and other POSIX systems
     - ``~/.local/share/birdnet`` (``XDG_DATA_HOME`` is not read)
   * - macOS
     - ``~/Library/Application Support/birdnet``
   * - Windows
     - ``%APPDATA%\birdnet``

``BIRDNET_APP_DATA`` follows these rules:

* The value is the folder itself: birdnet does not add a ``birdnet`` folder to it.
* birdnet reads the variable whenever it needs a path in the folder, not only at import,
  so a value set in :data:`os.environ` while the program runs applies to the next
  :func:`~birdnet.load`.
* ``~`` is expanded, and the path is made absolute with symbolic links resolved. A
  relative path is resolved against the working directory the first time the process
  uses that value, so a later :func:`os.chdir` does not move the folder.
* A variable that is set but empty means the current working directory, not the
  default folder.

Importing birdnet creates no folder; birdnet creates each folder when it first writes
into it. On Windows, importing birdnet fails when neither ``BIRDNET_APP_DATA`` nor
``APPDATA`` is set: with an :exc:`AssertionError` without a message, or with a
:exc:`TypeError` under ``python -O``.

.. versionchanged:: 1.4.0
   birdnet reads ``BIRDNET_APP_DATA`` whenever it needs a path, and importing birdnet
   no longer creates the folder.

birdnet has no public function that returns the app data folder. A loaded official model
names its file, or its SavedModel folder, in
:attr:`~birdnet.AcousticModelV3_0.model_path`. ``birdnet.utils.local_data.APP_DIR``,
which is not part of the public API, holds the folder as it was when birdnet was
imported and does not follow later changes.

.. _cache-layout:

Layout
------

The app data folder holds a folder per model type and version, with a folder per
backend inside; ``geo-models`` holds the geo model, which predicts the species expected
at a location and week. With every official model of this release downloaded, the
folder looks like this:

.. code-block:: text

   birdnet/                                  the app data folder
   ├── acoustic-models/
   │   ├── v2.4/
   │   │   ├── tf/
   │   │   │   ├── model-fp32.tflite         also model-fp16 and model-int8
   │   │   │   ├── labels/                   <lang>.txt
   │   │   │   └── .download.lock/
   │   │   └── pb/
   │   │       ├── model-fp32/               SavedModel, .birdnet_source
   │   │       ├── labels/
   │   │       └── .download.lock/
   │   ├── v3.0/
   │   │   ├── labels_raw-<tag>.csv          the model's label file
   │   │   ├── .labels_setup.lock/
   │   │   ├── tf/
   │   │   │   ├── model-fp32-<tag>.tflite   also model-fp16-<tag>.tflite
   │   │   │   └── labels/                   <lang>.txt, .birdnet_labels.json
   │   │   ├── onnx/                         as tf/, with .onnx files
   │   │   ├── pt/                           as tf/, with model-fp32-<tag>.pt
   │   │   └── pb/
   │   │       ├── model-fp32-<tag>/         SavedModel, .birdnet_source
   │   │       ├── labels/
   │   │       └── .download.lock/
   │   └── perch-v2/
   │       ├── perch-v2-cpu/                 SavedModel with assets/labels.csv
   │       ├── perch-v2-gpu/
   │       └── .download.lock/
   ├── geo-models/
   │   ├── v2.4/                             tf/ and pb/ as for acoustic 2.4
   │   └── v3.0/
   │       ├── labels_raw-<tag>.txt          the model's label file
   │       ├── tf/                           model-<precision>-<tag>.tflite, labels/
   │       ├── onnx/                         model-<precision>-<tag>.onnx, labels/
   │       ├── pt/                           model-fp32-<tag>.pt, labels/
   │       └── pb/                           model-fp32/, labels/, .download.lock/
   ├── taxonomy-v3/<tag>/                    the taxonomy of the geo 3.0 labels
   ├── .geo_model_v3_0_setup.lock/
   ├── .taxonomy_v3_0.lock/
   ├── coreml-v1/                            models prepared for a Mac's GPU
   └── acoustic-benchmarks/                  files of benchmark runs

Each folder appears when birdnet first writes into it. A lock folder (a name ending in
``.lock``) exists while a process holds it or after a holder was killed; the tree shows
each one where it appears while it is held. A folder that is not in this tree, such as
a ``models/`` folder left by a release before 1.0, is neither read nor removed by this
release.

``<tag>`` stands for the first 12 hexadecimal digits of the SHA-256 digest of the
downloaded file, or of the zip for the acoustic 3.0 ``pb`` folder. A release that
publishes other bytes therefore gets other names, and the files of two birdnet releases
lie side by side. `Download inventory`_ lists the files of this release, and
`Label files`_ describes the ``labels`` folders of the 3.0 models.

Two folders hold files that birdnet makes rather than downloads:

``coreml-v1``
   The models that the Mac GPU path prepares for CoreML; :ref:`Mac GPU <mac-gpu-disk>`
   says how much space they take and when birdnet removes them.

``acoustic-benchmarks``
   What ``show_stats="benchmark"`` and the ``birdnet-benchmark`` command write, in a
   folder ``lib-v<version>`` per birdnet release; :ref:`the pipeline reference
   <pipeline-benchmark-folder>` and :ref:`the command reference <cli-files>` describe
   its files.

.. _cache-identity:

Identity of cached files
^^^^^^^^^^^^^^^^^^^^^^^^

Each load checks the files it needs before it takes a lock (see `Locks`_) or opens a
connection. A file that passes is used as it is; one that fails is downloaded or
generated again and replaces what is there.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - Files
     - Current when
   * - 2.4 ``tf`` model files, acoustic and geo
     - The file has the byte size this release declares for the unpacked file, not
       the size of its zip, and ``labels/`` holds a file for every language.
   * - SavedModel folders of ``pb`` and Perch v2
     - The folder holds ``saved_model.pb`` and the two files in ``variables/``, and
       ``.birdnet_source`` holds the URL this release downloads from. For 2.4 ``pb``,
       ``labels/`` also holds every language; for Perch v2, ``assets/labels.csv``
       exists.
   * - 3.0 ``tf``, ``onnx`` and ``pt`` model files, acoustic and geo
     - The file with this release's tag has the byte size this release declares.
   * - 3.0 ``labels_raw-<tag>`` files and the taxonomy
     - The label manifest records them with the same size and modification time, or
       with the same SHA-256 digest. Before birdnet generates labels from them, it
       hashes them.
   * - 3.0 ``labels`` folders
     - The manifest matches, as `The label manifest`_ describes.

What follows from these checks:

* A load that finds every file current uses no network, takes no lock and writes
  nothing, except that it records new modification times in a label manifest whose
  files have other times than recorded, where it can (`The label manifest`_).
  A read-only cache therefore works, as long as every file in it can be read (see
  `File modes`_).
* Content is checked only for files of the 3.0 models, except the geo 3.0 ``pb`` zip.
  birdnet hashes a 3.0 model file once, after the download and before the file gets its
  name; later loads compare only its size, so a file that you put at that name yourself
  is not hashed.
* Where a name carries no tag (the 2.4 files, geo 3.0 ``pb`` and Perch v2), two birdnet
  releases that download different files would replace each other's copy at every load.
  A 2.4 ``tf`` file is the exception: another release's file of the declared byte size
  passes the check and is used as it is.
* A 3.0 file that an earlier release cached under a name without a tag
  (``model-<precision>.<suffix>``, ``labels_raw.csv``, ``labels_raw.txt``, and
  ``taxonomy_v3_0.csv`` in the app data folder) is renamed to the tagged name when its
  SHA-256 digest matches, instead of being downloaded again. One that does not match
  stays where it is.

.. versionchanged:: 1.1.1
   The 3.0 ``tf``, ``onnx`` and ``pt`` files are checked against their SHA-256 digest
   and cached under names that carry it.

.. versionchanged:: 1.5.0
   The acoustic 3.0 ``pb`` folder is cached under a name that carries its zip's digest.

.. _cache-file-modes:

File modes
^^^^^^^^^^

On Linux and macOS, the mode of a cached file depends on how birdnet writes it:

* Files that birdnet writes through a temporary file keep the mode of that file,
  readable and writable by their owner only (``0600``): the 3.0 model files of ``tf``,
  ``onnx`` and ``pt``, the ``labels_raw-<tag>`` files, the taxonomy, and the generated
  label files with their manifests.
* Files unpacked from a zip (the 2.4 models and labels, the SavedModels of ``pb`` and
  Perch v2), ``.birdnet_source`` and all folders get the modes that the process's umask
  allows.

A cache that one user fills therefore cannot serve a 3.0 model to another user: that
user's load cannot read the label manifest, tries to generate the labels again and fails
with :exc:`PermissionError`. Make the files readable for the others after the cache is
filled; :ref:`Model cache and offline use <model-cache-share>` shows how to share a
cache.

.. _cache-inventory:

Download inventory
------------------

These are the files this release downloads, with the size in bytes that its code
declares for each; a transfer of another size fails (see `Download behavior`_).

.. _cache-inventory-3-0:

BirdNET 3.0
^^^^^^^^^^^

The acoustic model comes from ``zenodo.org`` into ``acoustic-models/v3.0/``. Every file
is checked against its digest; the ``pb`` zip is checked before it is unpacked.

.. list-table::
   :header-rows: 1

   * - Download
     - Bytes
     - Cached as
   * - Label file, for every backend
     - :bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | int`
     - ``labels_raw-<tag>.csv``
   * - ``tf``, ``fp32``
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp32"].dl_size | int`
     - ``tf/model-fp32-<tag>.tflite``
   * - ``tf``, ``fp16``
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp16"].dl_size | int`
     - ``tf/model-fp16-<tag>.tflite``
   * - ``onnx``, ``fp32``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].dl_size | int`
     - ``onnx/model-fp32-<tag>.onnx``
   * - ``onnx``, ``fp16``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].dl_size | int`
     - ``onnx/model-fp16-<tag>.onnx``
   * - ``pt``, ``fp32``
     - :bn-const:`birdnet.acoustic.models.v3_0.pt.models["fp32"].dl_size | int`
     - ``pt/model-fp32-<tag>.pt``
   * - ``pb``, ``fp32``, a zip
     - :bn-const:`birdnet.acoustic.models.v3_0.pb._PB_DL_SIZE | int`
     - ``pb/model-fp32-<tag>/``

The geo model and the taxonomy come from the geomodel repository on ``github.com``; the
model's files go into ``geo-models/v3.0/``. Its label file, the taxonomy and the ``tf``,
``onnx`` and ``pt`` files are checked against their digests; the ``pb`` zip is not, and
its folder carries no tag.

.. list-table::
   :header-rows: 1

   * - Download
     - Bytes
     - Cached as
   * - Label file, for every backend
     - :bn-const:`birdnet.geo.models.v3_0.model._LABELS_DL_SIZE | int`
     - ``labels_raw-<tag>.txt``
   * - Taxonomy, for every backend
     - :bn-const:`birdnet.utils.taxonomy_v3._TAXONOMY_V3_DL_SIZE | int`
     - ``taxonomy-v3/<tag>/`` in the app data folder
   * - ``tf``, ``fp32``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["fp32"].dl_size | int`
     - ``tf/model-fp32-<tag>.tflite``
   * - ``tf``, ``fp16``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["fp16"].dl_size | int`
     - ``tf/model-fp16-<tag>.tflite``
   * - ``tf``, ``int8``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["int8"].dl_size | int`
     - ``tf/model-int8-<tag>.tflite``
   * - ``onnx``, ``fp32``
     - :bn-const:`birdnet.geo.models.v3_0.onnx.models["fp32"].dl_size | int`
     - ``onnx/model-fp32-<tag>.onnx``
   * - ``onnx``, ``fp16``
     - :bn-const:`birdnet.geo.models.v3_0.onnx.models["fp16"].dl_size | int`
     - ``onnx/model-fp16-<tag>.onnx``
   * - ``pt``, ``fp32``
     - :bn-const:`birdnet.geo.models.v3_0.pt.models["fp32"].dl_size | int`
     - ``pt/model-fp32-<tag>.pt``
   * - ``pb``, ``fp32``, a zip
     - :bn-const:`birdnet.geo.models.v3_0.pb._PB_DL_SIZE | int`
     - ``pb/model-fp32/``

.. _cache-inventory-2-4:

BirdNET 2.4
^^^^^^^^^^^

Both 2.4 models come from ``zenodo.org`` as zips, into ``acoustic-models/v2.4/`` and
``geo-models/v2.4/``. Each zip holds the model and a label file for every language, and
none is checked against a digest. The table gives the size of each zip, not of the file
unpacked from it.

A download also puts the label files into ``labels/`` beside the model. The exception is
an acoustic ``tf`` precision: it leaves ``labels/`` as it is while another precision in
that folder passes its check. The geo model takes its files from two of the acoustic
model's zips and downloads its own copy of each.

.. list-table::
   :header-rows: 1

   * - Download
     - Bytes
     - Cached as
   * - Acoustic ``tf``, ``fp32``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].dl_size | int`
     - ``tf/model-fp32.tflite``
   * - Acoustic ``tf``, ``fp16``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp16"].dl_size | int`
     - ``tf/model-fp16.tflite``
   * - Acoustic ``tf``, ``int8``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].dl_size | int`
     - ``tf/model-int8.tflite``
   * - Acoustic ``pb``
     - :bn-const:`birdnet.acoustic.models.v2_4.pb._PB_DL_SIZE | int`
     - ``pb/model-fp32/``
   * - Geo ``tf``, the acoustic ``int8`` zip
     - :bn-const:`birdnet.geo.models.v2_4.tf.GeoTFDownloaderV2_4._model_info.dl_size | int`
     - ``tf/model-fp32.tflite``
   * - Geo ``pb``, the acoustic ``pb`` zip
     - :bn-const:`birdnet.geo.models.v2_4.pb._PB_DL_SIZE | int`
     - ``pb/model-fp32/``

.. _cache-inventory-perch-v2:

Perch v2
^^^^^^^^

Perch v2 comes from ``tuc.cloud`` into ``acoustic-models/perch-v2/``. The ``device`` of
:func:`~birdnet.load_perch_v2` picks one of two zips; neither is checked against a
digest.

.. list-table::
   :header-rows: 1

   * - Download
     - Bytes
     - Cached as
   * - SavedModel for the CPU
     - :bn-const:`birdnet.acoustic.models.perch_v2.pb.AcousticPBDownloaderPerchV2.MODEL_DOWNLOAD_SIZE_CPU | int`
     - ``perch-v2-cpu/``
   * - SavedModel for the GPU
     - :bn-const:`birdnet.acoustic.models.perch_v2.pb.AcousticPBDownloaderPerchV2.MODEL_DOWNLOAD_SIZE_GPU | int`
     - ``perch-v2-gpu/``

.. _cache-inventory-order:

Order and hosts
^^^^^^^^^^^^^^^

A load downloads only what is missing or fails its check, in this order:

* acoustic 3.0 ``tf``, ``onnx`` and ``pt``: the label file, then the model file;
* acoustic 3.0 ``pb``: the zip, then the label file;
* geo 3.0, every backend: the label file, the taxonomy, then the model file or zip;
* 2.4 and Perch v2: one zip with the model and its labels.

A second backend of a 3.0 model reuses the label file and the taxonomy that the first
one downloaded, and generates its own label files from them.

birdnet downloads from these hosts:

.. bn-download-hosts::

The ``requests`` package that fetches the files follows redirects, so a server can send
a download on to a host that this list does not name.

.. _cache-downloads:

Download behavior
-----------------

:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download what is missing in the
calling thread, before they return; :func:`~birdnet.load_custom` never downloads. Every
download follows the same rules.

**Transport.** birdnet fetches a file with an HTTPS ``GET`` request of the ``requests``
package, with a timeout of 120 s for the connection and for each wait for data, and no
limit on the whole transfer. ``requests`` reads the proxy variables ``HTTPS_PROXY`` and
``NO_PROXY`` and a certificate bundle in ``REQUESTS_CA_BUNDLE`` from the environment.

**One attempt.** An attempt succeeds when the server answers with status 200 and sends
exactly the declared number of bytes. Another status or another number of bytes raises
``DownloadError``, a subclass of :exc:`ValueError` in ``birdnet.utils.downloads`` that
is not part of the public API: :errmsg:`Failed to download the file. Status code: …
Expected size: … bytes, downloaded size: … bytes.` Every attempt starts at the first
byte; a download is never resumed.

**Retries.** birdnet makes up to
:bn-const:`birdnet.utils.downloads._DOWNLOAD_ATTEMPTS | int` attempts. Before each
attempt after the first it waits, in turn,
:bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[0] | int`,
:bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[1] | int`,
:bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[2] | int` and
:bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[3] | int` s.

* Retried: an error of ``requests``, such as a refused connection or a timeout; a status
  other than 200, unless it lies from 400 to 499; and a wrong number of bytes.
* Not retried: a status from 400 to 499, a refusal by ``BIRDNET_OFFLINE``, an exception
  that a download progress callback raises, and every other error, such as a full disk,
  a folder that cannot be written, or :exc:`KeyboardInterrupt`. They end the download
  at once.
* Each retry is logged as a warning, which birdnet's default logging setup prints to
  standard error: :errmsg:`Download of … failed (attempt …/…): …. Retrying in … s`.
  :ref:`The logging guide <logging-see-records>` explains the setup.
* After the last attempt, the error of that attempt propagates out of the load:
  ``DownloadError``, or the exception of ``requests``, which is a subclass of
  :exc:`OSError`.

**Checksums.** A checked file whose SHA-256 digest differs from the one this release
pins is deleted, and the load raises :exc:`RuntimeError`, without a retry:
:errmsg:`The file downloaded from … does not match its expected checksum (… instead of
…).`

**Temporary files.** A file is written under a temporary name in its target folder,
``<name>.<random>.tmp``, and gets its own name only after the checks, so a partial file
never carries the final name. A checked file other than a zip is renamed first to
``<name>.<random>.unverified``, and to its name once its digest matches. A zip is
downloaded and unpacked in a folder ``birdnet_download<random>`` beside its destination,
and each part is then moved into place, replacing what was there. An old folder that
birdnet cannot delete completely receives the new one inside it instead. birdnet removes
these temporary files and folders when a download ends with any Python exception,
:exc:`KeyboardInterrupt` included. A process that is killed leaves them behind, and
birdnet never removes them later.

Without a download progress callback, birdnet shows each download as a progress bar on
standard error; :doc:`/apps/downloads` shows how to report downloads in an application
instead. :ref:`The loading reference <loading-download-errors>` lists the exceptions of
a failed download.

.. _cache-offline:

Offline mode
^^^^^^^^^^^^

``BIRDNET_OFFLINE`` set to any value other than ``0`` or an empty string refuses every
download. birdnet reads it before each attempt, so a value set in :data:`os.environ`
applies at once.

.. versionadded:: 1.5.0
   ``BIRDNET_OFFLINE``.

With it set, a load that needs a missing file raises ``DownloadError`` without a retry.
Its message names the URL and the temporary name, not the file's place in the cache:
:errmsg:`Not downloading … to …: …=… disables all downloads.` In a cache that the load
cannot write to, such as one that another account filled, it raises
:exc:`PermissionError` instead, or :exc:`OSError` on a read-only file system, from a
folder, lock folder or temporary file that it creates before it reads the variable.
Files that are current load as usual, and labels that need generating are generated
from the cached files.

birdnet has no public function that tells whether a model is in the cache. A load with
``BIRDNET_OFFLINE`` set answers the question, as in this script for the ``fp16`` file of
the geo model:

.. code-block:: python

   import os

   import birdnet
   from birdnet.utils.downloads import DownloadError

   # Raise for a missing file instead of downloading it.
   os.environ["BIRDNET_OFFLINE"] = "1"

   try:
     model = birdnet.load("geo", "3.0", "onnx", precision="fp16")
   except DownloadError as error:
     print("Not cached:", error)
   else:
     print("Cached:", model.model_path.name)

With the files in the cache it prints:

.. code-block:: text

   Cached: model-fp16-80e410f811bf.onnx

The load raises for the first file it misses, in the order of `Order and hosts`_.

.. _cache-locks:

Locks
-----

Processes that share an app data folder use lock folders, so that two of them do not
download or generate the same files at once. Creating the folder succeeds for one
process only, which then holds the lock, writes its process ID to the file ``owner``
inside, and removes the folder when it is done.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - Lock folder
     - Held while
   * - ``.download.lock`` in a backend's folder, and in ``perch-v2/``
     - a zip of that folder is downloaded: 2.4 (one lock for the three acoustic ``tf``
       precisions), 3.0 ``pb`` and Perch v2 (one lock for both)
   * - ``.labels_setup.lock`` in ``acoustic-models/v3.0/``
     - the acoustic 3.0 label file is downloaded and labels are generated from it
   * - ``.geo_model_v3_0_setup.lock``
     - the geo 3.0 label file is downloaded and labels are generated
   * - ``.taxonomy_v3_0.lock``
     - the taxonomy is downloaded, inside the geo 3.0 label setup
   * - ``coreml-v1/.prepare.lock``
     - a model is prepared for a Mac's GPU (:ref:`mac-gpu-session-start`)

The 3.0 model files of ``tf``, ``onnx`` and ``pt`` take no lock. Processes that miss
the same file each download it to a temporary file of their own, check it and rename it
into place, so processes that start together on an empty cache download one copy each.

A process that finds a lock held checks it again every 0.1 s. When the lock is free, the
waiter checks the files again and uses what the holder downloaded or generated. How long
it waits depends on whether the holder keeps a heartbeat:

* While a zip is downloaded and unpacked, its holder touches the file ``heartbeat`` in
  the lock folder every 30 s. A waiter gives up when the heartbeat has not changed for
  300 s, or 300 s after it began to wait if there is none yet, so it waits for as long
  as a live holder downloads.
* The label and taxonomy locks have no heartbeat: a waiter gives up 300 s after it began
  to wait, even while the holder is alive and still downloading.

Giving up raises :exc:`TimeoutError`: :errmsg:`Timed out while waiting for ….
Another process is holding …; if none is running, remove that directory.`

A lock is taken over in these cases:

* A waiter removes a lock at once when no process with the ID in ``owner`` runs on its
  own machine, and a lock without a readable process ID once the lock folder is
  :bn-const:`birdnet.utils.filesystem._LOCK_ADOPTION_GRACE_S | int` s old.
* The holder of the CoreML lock touches ``heartbeat`` every
  :bn-const:`birdnet.core.coreml._LOCK_HEARTBEAT_S | int` s, and a waiter takes that
  lock over once the heartbeat has not changed for
  :bn-const:`birdnet.core.coreml._LOCK_STALE_AFTER_S | int` s, even while its holder
  still runs.
* Process IDs are compared on the local machine only. On an app data folder that several
  machines share, a lock held by a process on another machine is removed whenever no
  process with that ID runs on this one, so two machines can download the same zip at
  once. :ref:`Model cache and offline use <model-cache-share>` shows how to fill a
  shared cache from one machine.
* A holder that cannot remove its lock folder, which Windows refuses while another
  process reads ``owner``, tries
  :bn-const:`birdnet.utils.filesystem._LOCK_RELEASE_ATTEMPTS | int` times,
  :bn-const:`birdnet.utils.filesystem._LOCK_RELEASE_WAIT_S` s apart. Then it logs a
  warning, :errmsg:`Could not remove the lock directory …; it will be adopted after …
  s.`, and empties ``owner``, so a waiter takes the lock over once the folder is old
  enough.

.. _cache-labels:

Label files
-----------

The 2.4 models and Perch v2 bring their label files with their download. The 3.0 models
do not: birdnet generates their label files from downloaded inputs, one ``<lang>.txt``
for each language in :data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`, in a ``labels``
folder of each backend, and records how in the manifest ``.birdnet_labels.json``.

* The acoustic 3.0 model's label file holds the names in every language, and is the
  only input.
* The geo 3.0 model's label file is joined with the taxonomy on the species code; the
  taxonomy supplies the names.

Each generated file has one line per class, in the order of the model's outputs, encoded
in UTF-8, with a line feed after every line but the last on every platform.
:doc:`/guides/species-lists` describes the names, the languages and
:ref:`which name a language falls back to <species-lists-fallbacks>`.

The label manifest
^^^^^^^^^^^^^^^^^^

The manifest records:

* its own format version;
* the generator, ``acoustic_v3_0`` or ``geo_v3_0``, and its version, which a birdnet
  release raises when it changes how labels are generated;
* each language and the column of the input its names come from;
* each input with its URL, the SHA-256 digest of the bytes that were parsed, its size
  and its modification time;
* each label file with its SHA-256 digest, size and modification time;
* the number of classes.

Each load of a 3.0 model checks the manifest, and generates the labels again when:

* the manifest is missing or cannot be read;
* its format version, generator, generator version or languages differ from this
  release's;
* an input's URL, size or digest differs from what this release pins, or its file no
  longer matches the record;
* the folder does not hold exactly one ``.txt`` file per language;
* a label file no longer matches its record.

A file matches its record when its size and modification time are the recorded ones,
or, when only the time differs, when its SHA-256 digest is the recorded one. birdnet
then records the new time if it can write the manifest, so a cache copied without its
timestamps stays valid and is hashed once.

Generation
^^^^^^^^^^

birdnet generates the labels under the model's label setup lock (see `Locks`_). It
downloads the inputs that are missing or fail their digest, deletes the manifest, writes
each label file through a temporary file, deletes ``.txt`` files it no longer produces,
and writes the manifest last. If the result fails the check, the load raises
:exc:`RuntimeError`: :errmsg:`The … label files could not be generated from verified
inputs.`

Two birdnet releases that generate labels differently and share one app data folder
generate them again at every load that follows a load by the other.

.. _cache-label-check:

Label check at every load
^^^^^^^^^^^^^^^^^^^^^^^^^

Every load of an official model, 2.4 and Perch v2 included, reads its label file (of
``lang`` for 2.4 and 3.0) and checks it. The Perch v2 file, ``assets/labels.csv``, must
start with the header line ``inat2024_fsd50k``, which is not a label, or the load
raises :exc:`RuntimeError`: :errmsg:`The label file '…' of the … does not start with
the header '…'.` A file without one line per class of the model, the header not
counted, raises :exc:`RuntimeError` as well: :errmsg:`The label file '…' of the … has …
lines, but the model outputs … classes.` A file that repeats a line is repaired from
``en_us.txt`` beside it where the English file names another species at that line,
with a warning for each line replaced; a repeat that cannot be repaired also raises
:exc:`RuntimeError`.

.. _cache-clean-up:

What is safe to delete
----------------------

With no birdnet process running, everything in the app data folder can be deleted; the
table says what each deletion costs. Delete nothing while a birdnet process runs: a
loaded model opens its files only when an analysis starts, and a download or a label
generation writes into the folders.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - What
     - What happens next
   * - The model file or folder that
       :attr:`~birdnet.AcousticModelV3_0.model_path` names, or its ``.birdnet_source``
     - The next load of that model downloads it again, or raises ``DownloadError``
       while ``BIRDNET_OFFLINE`` is set.
   * - A file or folder of another release: a name with another tag, an untagged
       3.0 name of an earlier release (``model-<precision>.<suffix>``,
       ``labels_raw.csv``, ``labels_raw.txt``, ``taxonomy_v3_0.csv``, the acoustic
       ``pb/model-fp32/``), or a folder that is not in the tree under `Layout`_, such
       as ``models/``
     - Nothing for this release once it has loaded that model. An installed birdnet
       release that still uses the file downloads it again.
   * - ``labels/`` of a 3.0 model, or its ``.birdnet_labels.json``
     - The next load generates the labels again, without a download while the label
       file and the taxonomy are cached.
   * - ``labels_raw-<tag>.csv``, ``labels_raw-<tag>.txt`` or ``taxonomy-v3/``
     - The next load of a 3.0 model that uses it downloads it again and generates its
       labels again.
   * - ``labels/`` of a 2.4 model
     - The next load downloads the model's zip again.
   * - ``acoustic-benchmarks/``
     - The files of earlier benchmark runs are gone; the next run creates the folder
       again.
   * - ``coreml-v1/``
     - The next session on a Mac's GPU prepares the model again
       (:ref:`mac-gpu-disk`).
   * - A lock folder
     - Nothing.
   * - ``*.tmp``, ``*.unverified`` and ``birdnet_download*`` folders
     - Nothing. They are left over from a process that ended in the middle of a
       download or a label generation.

birdnet does not delete model files of other releases: when a release changes a model's
files, the old ones stay in the app data folder until you delete them. Where two
releases use the same path, a download replaces the other release's copy. Otherwise
birdnet deletes only its own temporary files, lock folders whose holder is gone, label
files that it generates again or no longer generates and, on a Mac, CoreML folders it
no longer uses. :ref:`Model cache and offline use <model-cache-clean-up>` shows how to
find and remove the files of other releases.
