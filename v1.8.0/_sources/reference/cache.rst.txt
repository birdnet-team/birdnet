Model cache
===========

birdnet keeps the official models, their labels and a few working files in its app
data folder. :doc:`/deployment/model-cache` shows how to fill, share and clean it.

.. _cache-location:

Location
--------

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

``BIRDNET_APP_DATA`` replaces the default with the folder itself, without a ``birdnet``
folder; an empty value means the working directory. birdnet reads it whenever it needs a
path, so a value set in :data:`os.environ` applies to the next :func:`~birdnet.load`. A
relative path is resolved when the process first uses it. Importing birdnet creates no
folder. A loaded official model names its file in
:attr:`~birdnet.AcousticModelV3_0.model_path`.

.. versionchanged:: 1.4.0
   birdnet reads ``BIRDNET_APP_DATA`` whenever it needs a path, and importing birdnet
   no longer creates the folder.

.. _cache-layout:

Layout
------

With every official model of this release downloaded:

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
   │   ├── v3.0/
   │   │   ├── labels_raw-<tag>.txt          the model's label file
   │   │   ├── tf/                           model-<precision>-<tag>.tflite, labels/
   │   │   ├── onnx/                         model-<precision>-<tag>.onnx, labels/
   │   │   ├── pt/                           model-fp32-<tag>.pt, labels/
   │   │   └── pb/                           model-fp32/, labels/, .download.lock/
   │   └── v4.0/                             as v3.0/, with pb/model-fp32-<tag>/
   ├── taxonomy-v3/<tag>/                    the taxonomy of the geo 3.0 labels
   ├── taxonomy-v4/<tag>/                    the taxonomy of the geo 4.0 labels
   ├── .geo_model_v3_0_setup.lock/
   ├── .geo_model_v4_0_setup.lock/
   ├── .taxonomy_v3_0.lock/
   ├── .taxonomy_v4_0.lock/
   ├── coreml-v1/                            models prepared for a Mac's GPU
   └── acoustic-benchmarks/                  files of benchmark runs

A lock folder exists while it is held, or after its holder was killed. A folder not in
this tree, such as ``models/`` from a release before 1.0, is neither read nor removed.
``<tag>`` is the first 12 hexadecimal digits of the SHA-256 digest of the downloaded
file (of the zip for acoustic 3.0 and geo 4.0 ``pb``, of the CSV taken from the zip for
``taxonomy-v4``), so the files of two releases lie side by side. See :ref:`mac-gpu-disk` for ``coreml-v1`` and :ref:`cli-files` for
``acoustic-benchmarks``, which holds a folder ``lib-v<version>`` per birdnet release.

.. _cache-identity:

Identity of cached files
^^^^^^^^^^^^^^^^^^^^^^^^

Each load checks its files before it takes a lock or opens a connection and replaces a
file that fails.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 35 65

   * - Files
     - Current when
   * - 2.4 ``tf`` model files
     - The unpacked file has the declared byte size, and ``labels/`` holds every
       language.
   * - SavedModel folders (``pb``, Perch v2)
     - ``saved_model.pb`` and the two files in ``variables/`` exist, and
       ``.birdnet_source`` holds this release's URL; for 2.4 ``pb`` also every language
       in ``labels/``, for Perch v2 ``assets/labels.csv``.
   * - 3.0 and geo 4.0 ``tf``, ``onnx`` and ``pt`` model files
     - The file with this release's tag has the declared byte size.
   * - 3.0 and geo 4.0 ``labels_raw-<tag>`` files and taxonomies, their ``labels``
       folders
     - The label manifest matches (`The label manifest`_).

* A load that finds every file current uses no network and takes no lock, so a
  read-only cache works if every file can be read (`File modes`_).
* A 3.0 or geo 4.0 model file is hashed once, after the download; later loads compare
  its size.
* Where a name carries no tag (2.4, geo 3.0 ``pb``, Perch v2), two birdnet releases that
  download different files replace each other's copy at every load.
* A 3.0 file that an earlier release cached under an untagged name is renamed to the
  tagged name when its digest matches.

.. versionchanged:: 1.1.1
   The 3.0 ``tf``, ``onnx`` and ``pt`` files are checked against their SHA-256 digest
   and cached under names that carry it.

.. versionchanged:: 1.5.0
   The acoustic 3.0 ``pb`` folder is cached under a name that carries its zip's digest.

.. _cache-file-modes:

File modes
^^^^^^^^^^

On Linux and macOS, files that birdnet writes through a temporary file get mode
``0600``: the 3.0 and geo 4.0 ``tf``, ``onnx`` and ``pt`` model files, the
``labels_raw-<tag>`` files, the geo 3.0 taxonomy and the generated labels. Unpacked
zips, the geo 4.0 taxonomy, which is taken from a zip, and all folders follow the umask. A 3.0 model in a cache that one user filled therefore fails for another user with
:exc:`PermissionError` until the files are made readable (:ref:`model-cache-share`).

.. _cache-inventory:

Download inventory
------------------

The bytes this release declares for each download; a transfer of another size fails.

.. _cache-inventory-3-0:

BirdNET 3.0
^^^^^^^^^^^

The acoustic model comes from ``zenodo.org`` into ``acoustic-models/v3.0/``, every file
checked against its digest.

.. list-table::
   :header-rows: 1

   * - File
     - Bytes
   * - ``labels_raw-<tag>.csv``
     - :bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | int`
   * - ``tf/model-fp32-<tag>.tflite``
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp32"].dl_size | int`
   * - ``tf/model-fp16-<tag>.tflite``
     - :bn-const:`birdnet.acoustic.models.v3_0.tf.models["fp16"].dl_size | int`
   * - ``onnx/model-fp32-<tag>.onnx``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].dl_size | int`
   * - ``onnx/model-fp16-<tag>.onnx``
     - :bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp16"].dl_size | int`
   * - ``pt/model-fp32-<tag>.pt``
     - :bn-const:`birdnet.acoustic.models.v3_0.pt.models["fp32"].dl_size | int`
   * - ``pb/model-fp32-<tag>/``, a zip
     - :bn-const:`birdnet.acoustic.models.v3_0.pb._PB_DL_SIZE | int`

The geo model and the taxonomy come from the geomodel repository on ``github.com`` into
``geo-models/v3.0/``, every file but the ``pb`` zip checked against its digest.

.. list-table::
   :header-rows: 1

   * - File
     - Bytes
   * - ``labels_raw-<tag>.txt``
     - :bn-const:`birdnet.geo.models.v3_0.model._LABELS_DL_SIZE | int`
   * - ``taxonomy-v3/<tag>/`` in the app data folder
     - :bn-const:`birdnet.utils.taxonomy_v3._TAXONOMY_V3_DL_SIZE | int`
   * - ``tf/model-fp32-<tag>.tflite``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["fp32"].dl_size | int`
   * - ``tf/model-fp16-<tag>.tflite``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["fp16"].dl_size | int`
   * - ``tf/model-int8-<tag>.tflite``
     - :bn-const:`birdnet.geo.models.v3_0.tf.models["int8"].dl_size | int`
   * - ``onnx/model-fp32-<tag>.onnx``
     - :bn-const:`birdnet.geo.models.v3_0.onnx.models["fp32"].dl_size | int`
   * - ``onnx/model-fp16-<tag>.onnx``
     - :bn-const:`birdnet.geo.models.v3_0.onnx.models["fp16"].dl_size | int`
   * - ``pt/model-fp32-<tag>.pt``
     - :bn-const:`birdnet.geo.models.v3_0.pt.models["fp32"].dl_size | int`
   * - ``pb/model-fp32/``, a zip
     - :bn-const:`birdnet.geo.models.v3_0.pb._PB_DL_SIZE | int`

.. _cache-inventory-geo-4-0:

Geo 4.0
^^^^^^^

The model comes from the geomodel repository on ``github.com`` into
``geo-models/v4.0/``, every file checked against its digest. The taxonomy comes from the
birdnet-taxonomy repository as a zip, of which birdnet keeps the CSV, checked against
its digest; the zip is not kept, so its size is not pinned.

.. list-table::
   :header-rows: 1

   * - File
     - Bytes
   * - ``labels_raw-<tag>.txt``
     - :bn-const:`birdnet.geo.models.v4_0.model._LABELS_DL_SIZE | int`
   * - ``taxonomy-v4/<tag>/`` in the app data folder, the CSV
     - :bn-const:`birdnet.utils.taxonomy_v4._TAXONOMY_V4_CSV_SIZE | int`
   * - ``tf/model-fp32-<tag>.tflite``
     - :bn-const:`birdnet.geo.models.v4_0.tf.models["fp32"].dl_size | int`
   * - ``tf/model-fp16-<tag>.tflite``
     - :bn-const:`birdnet.geo.models.v4_0.tf.models["fp16"].dl_size | int`
   * - ``onnx/model-fp32-<tag>.onnx``
     - :bn-const:`birdnet.geo.models.v4_0.onnx.models["fp32"].dl_size | int`
   * - ``onnx/model-fp16-<tag>.onnx``
     - :bn-const:`birdnet.geo.models.v4_0.onnx.models["fp16"].dl_size | int`
   * - ``onnx/model-int8-<tag>.onnx``
     - :bn-const:`birdnet.geo.models.v4_0.onnx.models["int8"].dl_size | int`
   * - ``pt/model-fp32-<tag>.pt``
     - :bn-const:`birdnet.geo.models.v4_0.pt.models["fp32"].dl_size | int`
   * - ``pb/model-fp32-<tag>/``, a zip
     - :bn-const:`birdnet.geo.models.v4_0.pb._PB_DL_SIZE | int`

.. versionadded:: 1.7.0
   The geo 4.0 model.

.. _cache-inventory-2-4:

BirdNET 2.4
^^^^^^^^^^^

Zips from ``zenodo.org`` with the model and its labels, into ``acoustic-models/v2.4/``
and ``geo-models/v2.4/``, not checked against a digest. The sizes are those of the zips.

.. list-table::
   :header-rows: 1

   * - File
     - Bytes
   * - Acoustic ``tf/model-fp32.tflite``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp32"].dl_size | int`
   * - Acoustic ``tf/model-fp16.tflite``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["fp16"].dl_size | int`
   * - Acoustic ``tf/model-int8.tflite``
     - :bn-const:`birdnet.acoustic.models.v2_4.tf.models["int8"].dl_size | int`
   * - Acoustic ``pb/model-fp32/``
     - :bn-const:`birdnet.acoustic.models.v2_4.pb._PB_DL_SIZE | int`
   * - Geo ``tf/model-fp32.tflite``, from the acoustic ``int8`` zip
     - :bn-const:`birdnet.geo.models.v2_4.tf.GeoTFDownloaderV2_4._model_info.dl_size | int`
   * - Geo ``pb/model-fp32/``, from the acoustic ``pb`` zip
     - :bn-const:`birdnet.geo.models.v2_4.pb._PB_DL_SIZE | int`

.. _cache-inventory-perch-v2:

Perch v2
^^^^^^^^

Zips from ``tuc.cloud`` into ``acoustic-models/perch-v2/``, picked by the ``device`` of
:func:`~birdnet.load_perch_v2`, not checked against a digest.

.. list-table::
   :header-rows: 1

   * - File
     - Bytes
   * - ``perch-v2-cpu/``
     - :bn-const:`birdnet.acoustic.models.perch_v2.pb.AcousticPBDownloaderPerchV2.MODEL_DOWNLOAD_SIZE_CPU | int`
   * - ``perch-v2-gpu/``
     - :bn-const:`birdnet.acoustic.models.perch_v2.pb.AcousticPBDownloaderPerchV2.MODEL_DOWNLOAD_SIZE_GPU | int`

.. _cache-inventory-order:

Order and hosts
^^^^^^^^^^^^^^^

A load downloads only what is missing or fails its check, in this order:

* acoustic 3.0 ``tf``, ``onnx`` and ``pt``: the label file, then the model file;
* acoustic 3.0 ``pb``: the zip, then the label file;
* geo 3.0 and 4.0: the label file, the taxonomy, then the model file or zip;
* 2.4 and Perch v2: one zip.

Another backend of a 3.0 or geo 4.0 model reuses the label file and the taxonomy. The hosts,
from which redirects can lead to others:

.. bn-download-hosts::

.. _cache-downloads:

Download behavior
-----------------

:func:`~birdnet.load` and :func:`~birdnet.load_perch_v2` download what is missing in the
calling thread; :func:`~birdnet.load_custom` never downloads.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 18 82

   * - Step
     - Rule
   * - Transport
     - An HTTPS ``GET`` of ``requests``, which reads ``HTTPS_PROXY``, ``NO_PROXY`` and
       ``REQUESTS_CA_BUNDLE``, with a timeout of 120 s to connect and for each wait for
       data, and none on the whole transfer.
   * - Attempt
     - Succeeds on status 200 with exactly the declared bytes, else raises
       ``DownloadError``, a :exc:`ValueError` in ``birdnet.utils.downloads``. Each
       attempt starts at the first byte.
   * - Retries
     - Up to :bn-const:`birdnet.utils.downloads._DOWNLOAD_ATTEMPTS | int` attempts,
       after waits of
       :bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[0] | int`,
       :bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[1] | int`,
       :bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[2] | int` and
       :bn-const:`birdnet.utils.downloads._DOWNLOAD_RETRY_WAITS_S[3] | int` s, each
       logged as a warning, after an error of ``requests``, a wrong byte count or a
       status other than 200 outside 400 to 499. Any other error ends the download at
       once. The last error propagates: ``DownloadError`` or an :exc:`OSError` of
       ``requests``.
   * - Checksum
     - A file whose SHA-256 digest differs from the pinned one is deleted, and the load
       raises :exc:`RuntimeError` without a retry.
   * - Temporary files
     - ``<name>.<random>.tmp`` and ``<name>.<random>.unverified`` beside the file, a
       folder ``birdnet_download<random>`` for a zip; the final name comes only after
       the checks. birdnet removes them when a download ends with any exception; a
       killed process leaves them behind.

:ref:`loading-download-errors` lists the exceptions of a failed download.

.. _cache-offline:

Offline mode
^^^^^^^^^^^^

``BIRDNET_OFFLINE`` set to any value but ``0`` or an empty string refuses every
download, read before each attempt. A load that needs a missing file then raises
``DownloadError``, or :exc:`PermissionError` in a cache it cannot write to. Current
files load, and labels are generated from cached inputs.

.. versionadded:: 1.5.0
   ``BIRDNET_OFFLINE``.

A load with ``BIRDNET_OFFLINE`` set tells whether a model is cached, and raises for the
first file it misses (`Order and hosts`_):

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

.. _cache-locks:

Locks
-----

A process takes a lock folder before it downloads a zip or generates labels, writes its
process ID to the file ``owner`` inside, and removes the folder when done.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - Lock folder
     - Held while
   * - ``.download.lock`` in a backend's folder and in ``perch-v2/``
     - a zip is downloaded; one lock covers the three acoustic 2.4 ``tf`` precisions,
       one both Perch v2 zips
   * - ``.labels_setup.lock``, ``.geo_model_v3_0_setup.lock``,
       ``.geo_model_v4_0_setup.lock``
     - the label file and, for a geo model, the taxonomy are downloaded and labels are
       generated
   * - ``.taxonomy_v3_0.lock``, ``.taxonomy_v4_0.lock``
     - the taxonomy is downloaded
   * - ``coreml-v1/.prepare.lock``
     - a model is prepared for a Mac's GPU (:ref:`mac-gpu-session-start`)

The 3.0 and geo 4.0 ``tf``, ``onnx`` and ``pt`` model files take no lock: processes that
start together on an empty cache download a copy each.

A waiter gives up with :exc:`TimeoutError` when the ``heartbeat`` file that the holder
of a zip, label setup or ``.taxonomy_v4_0.lock`` lock touches every 30 s has not
changed for 300 s, and 300 s after it began to wait on ``.taxonomy_v3_0.lock``, which
has no heartbeat. It takes a lock over at once
when no process with the ID in ``owner`` runs on its machine, once the folder is
:bn-const:`birdnet.utils.filesystem._LOCK_ADOPTION_GRACE_S | int` s old when ``owner``
holds no readable ID, and the CoreML lock once its heartbeat, touched every
:bn-const:`birdnet.core.coreml._LOCK_HEARTBEAT_S | int` s, has not changed for
:bn-const:`birdnet.core.coreml._LOCK_STALE_AFTER_S | int` s.

Process IDs are compared on the local machine only: on a folder that several machines
share, two machines can download the same zip at once (:ref:`model-cache-share`).

.. _cache-labels:

Label files
-----------

The 2.4 models and Perch v2 bring their labels in their zip. For each backend of a 3.0
model and of the geo 4.0 model, birdnet generates one ``<lang>.txt`` per language in
:data:`~birdnet.VALID_MODEL_LANGUAGES_V3_0`: the acoustic model's from its label file,
the geo 3.0 model's by joining its label file with its taxonomy on the species code, the
geo 4.0 model's by joining it with its taxonomy on the BirdNET id. A file
has one line per class in output order, UTF-8, with a line feed after every line but the
last. :ref:`species-lists-fallbacks` says which name a language falls back to.

The label manifest
^^^^^^^^^^^^^^^^^^

The manifest ``.birdnet_labels.json`` records the generator, the languages, and the URL,
digest, size and modification time of every input and label file. A load generates the
labels again when it is missing or differs from this release's generator, languages or
pinned inputs, when the folder does not hold exactly one ``.txt`` per language, or when
a file matches its record neither by size and modification time nor by SHA-256 digest.
On a digest match birdnet records the new time, so a cache copied without timestamps
stays valid.

A generation that fails its own check raises :exc:`RuntimeError`. Two birdnet releases
that generate labels differently and share a folder regenerate them whenever the other
loaded last.

.. _cache-label-check:

Label check at every load
^^^^^^^^^^^^^^^^^^^^^^^^^

Every load of an official model checks its label file (of ``lang`` for 2.4, 3.0 and
4.0)
and raises :exc:`RuntimeError` when it has not one line per class, or when the Perch v2
file, ``assets/labels.csv``, does not start with the header ``inat2024_fsd50k``. A
repeated line is replaced from ``en_us.txt`` where the English file names another
species there, with a warning; a repeat that cannot be repaired raises
:exc:`RuntimeError`.

.. _cache-clean-up:

What is safe to delete
----------------------

Anything can be deleted while no birdnet process runs. While one runs, delete nothing:
a loaded model opens its files only when an analysis starts.

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 40 60

   * - What
     - What happens next
   * - The file or folder that :attr:`~birdnet.AcousticModelV3_0.model_path` names
     - The next load downloads it again.
   * - Files of another release: another tag, an untagged 3.0 name
       (``model-<precision>.<suffix>``, ``labels_raw.csv``, ``labels_raw.txt``,
       ``taxonomy_v3_0.csv``, the acoustic ``pb/model-fp32/``), or a folder not in
       `Layout`_, such as ``models/``
     - Nothing for this release. An installed release that still uses them downloads
       them again.
   * - ``labels/`` of a 3.0 or geo 4.0 model
     - Generated again, without a download while its inputs are cached.
   * - ``labels_raw-<tag>.*``, ``taxonomy-v3/`` or ``taxonomy-v4/``
     - Downloaded again, and the labels generated again.
   * - ``labels/`` of a 2.4 model
     - The model's zip is downloaded again.
   * - ``acoustic-benchmarks/``, ``coreml-v1/``
     - Earlier benchmark files are gone; a Mac GPU session prepares its model again.
   * - Lock folders, ``*.tmp``, ``*.unverified``, ``birdnet_download*``
     - Nothing: leftovers of a process that ended during a download.

birdnet never deletes the files of another release (:ref:`model-cache-clean-up`).
