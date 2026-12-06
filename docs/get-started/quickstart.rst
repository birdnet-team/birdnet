Quickstart
==========

This page takes you from ``pip install birdnet`` to a CSV file of the detections in a
recording and a list of the species expected at a location. Each script has the
structure that the rest of this documentation uses. The base install runs them all,
except on the newest Python versions, which `Install birdnet`_ covers.

Install birdnet
---------------

Create a virtual environment and install birdnet into it:

.. tab-set::
   :sync-group: os

   .. tab-item:: Linux and macOS
      :sync: unix

      .. code-block:: bash

         python3 -m venv .venv
         source .venv/bin/activate
         pip install birdnet

   .. tab-item:: Windows
      :sync: windows

      .. code-block:: powershell

         python -m venv .venv
         .venv\Scripts\Activate.ps1
         pip install birdnet

The base install brings ONNX Runtime, which runs every model on this page, on Python
3.11 to 3.14, or 3.11 to 3.13 on an Intel Mac. ONNX Runtime had no wheels for newer
versions when this release came out, so on those:

* On Python 3.15 on Linux, Windows or a Mac with Apple silicon, install
  ``birdnet[pt]`` and pass ``"pt"`` instead of ``"onnx"`` to :func:`birdnet.load`.
* On an Intel Mac, use Python 3.13 or older: PyTorch had no wheels for newer versions
  there either.

The installation page lists the runtimes for each platform and Python version
(:ref:`installation-runtimes`) and the extras for the other backends
(:ref:`installation-extras`).

.. _quickstart-example-recording:

Get an example recording
------------------------

Download :repo-raw:`soundscape.wav <example/soundscape.wav>` from the birdnet
repository into the folder you run the scripts from; the package does not contain it.
The recording is 120 s long, 48 kHz, mono and 11.5 MB. Any other recording works too,
in WAV, FLAC, MP3, OGG or one of the other formats that
:ref:`Analyze recordings <analyze-recordings-formats>` lists.

Analyze a recording
-------------------

Save this script as ``analyze.py`` and run it with ``python analyze.py``:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     detections = result.to_dataframe()
     print(detections[["start_time", "species_name", "confidence"]].head(10))

It prints the first ten detections:

.. code-block:: text

      start_time                                 species_name  confidence
   0         0.0  Poecile atricapillus_Black-capped Chickadee    0.888569
   1         0.0             Haemorhous mexicanus_House Finch    0.423118
   2         3.0  Poecile atricapillus_Black-capped Chickadee    0.765182
   3         3.0             Haemorhous mexicanus_House Finch    0.241388
   4         6.0             Haemorhous mexicanus_House Finch    0.638558
   5         6.0               Junco hyemalis_Dark-eyed Junco    0.215964
   6         9.0             Haemorhous mexicanus_House Finch    0.814783
   7        12.0             Haemorhous mexicanus_House Finch    0.578168
   8        12.0               Junco hyemalis_Dark-eyed Junco    0.157026
   9        15.0                 Cyanocitta cristata_Blue Jay    0.722240

The last digits of a score depend on the backend and on the runtime that computes it,
so yours can differ.

:func:`birdnet.load` returns the acoustic model BirdNET 3.0 on the ``onnx`` backend.
The first load downloads the model file
(:bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].dl_size | MB`) and the
label file (:bn-const:`birdnet.acoustic.models.v3_0.model._LABELS_DL_SIZE | MB`) into
birdnet's model cache, and later loads read them from there.
:ref:`The model cache reference <cache-location>` says where the cache is.

:meth:`~birdnet.AcousticModelV3_0.predict` starts a producer process, which reads the
recording and cuts it into 3-second segments, and worker processes, which run the model
on the segments. It stops them all before it returns the result.

:meth:`~birdnet.AcousticPredictionResultBase.to_dataframe` returns the detections as a
:class:`pandas.DataFrame` with five columns:

* ``input``: the absolute path of the recording;
* ``start_time`` and ``end_time``: the segment, in seconds of the recording;
* ``species_name``: the label, scientific and common name joined by ``_``;
* ``confidence``: the model's score from 0 to 1, which is not the probability that the
  detection is correct.

By default each segment keeps up to five classes (``top_k=5``): the highest-scoring of
those with a score of at least 0.1 (``default_confidence_threshold=0.1``). The rows are
sorted by input, then by segment, then by descending score.
:ref:`Scores and thresholds <scores-thresholds>` explains the thresholds.

Use the main guard
------------------

Put the code that calls birdnet under ``if __name__ == "__main__":``, as the acoustic
scripts on this page do. birdnet starts its processes with the ``spawn`` method by
default, so every process that ``predict`` starts imports your script again. Without
the guard, that import calls ``predict`` once more in each new process:

* On macOS and Windows, and on Linux with Python 3.13 or newer, birdnet stops it. The
  new process exits with an error, and ``predict`` raises a :exc:`RuntimeError` that
  begins with :errmsg:`Pipeline process '…' exited unexpectedly with exit code 1
  before it finished its work.` and names the cause:
  :errmsg:`the code that calls birdnet has to be under \`if __name__ == "__main__":\`,
  because every process birdnet starts imports the main script again`.
* On Linux with Python 3.11 or 3.12, birdnet does not detect it, and each new process
  runs the whole analysis again.

Code in a Jupyter notebook or the interactive interpreter needs no guard: it has no
script file that a new process could import (:ref:`processes-notebooks`). The processes
page explains :ref:`the main guard <processes-main-guard>` in full and
lists :ref:`the calls that start processes <processes-calls>` and
:ref:`the start methods <processes-start-method>`.

Save the detections
-------------------

Create a folder named ``results`` in the folder you run the scripts from, then export
the result to files instead of printing it:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv")
     result.to_parquet("results/detections.parquet")

The CSV file starts with the header line
``input,start_time,end_time,species_name,confidence`` and has one line per detection, in
the order of ``to_dataframe()``. Times are quoted ``HH:MM:SS.ss`` strings, rounded to
hundredths of a second (``"00:00:03.00"``), and scores have six decimals. The Parquet
file keeps the full precision, and its metadata records the segment length, overlap and
speed of the run and the model it used.

Neither method creates a missing folder. Unless you pass ``silent=True``, both print
status lines, and ``to_csv`` also shows a progress bar.
:ref:`Work with results <results-exports>` compares the export formats.

Analyze a folder
----------------

Put your recordings into a folder named ``recordings`` and pass the folder:

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings")
     print(result.n_inputs, "files")
     result.to_csv("results/recordings.csv")

``predict`` searches the folder and its subfolders for files with a supported suffix and
analyzes them in one run, starting its processes once. A list of files and folders
works the same way. The result lists each path once, made absolute and sorted, whatever
the order of your inputs. :doc:`/guides/analyze-recordings` gives the exact rules, and
:doc:`/guides/large-datasets` shows how to analyze thousands of files and keep the
result of each finished file.

Ask the geo model
-----------------

The geo model, which predicts the species expected at a location and week, runs in your
own process, so this script needs no guard:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   print(result.to_dataframe(sort_by="confidences").head())
   species = result.to_set()
   print(len(species), "classes expected")

It prints the five classes with the highest scores and the size of the set:

.. code-block:: text

                                  species_name  confidence
   0         Spinus tristis_American Goldfinch    0.999944
   1             Cathartes aura_Turkey Vulture    0.999885
   2         Turdus migratorius_American Robin    0.999802
   3  Agelaius phoeniceus_Red-winged Blackbird    0.999681
   4              Cyanocitta cristata_Blue Jay    0.999680
   467 classes expected

Pass the latitude and longitude in decimal degrees and ``week`` from 1 to 48; without
``week`` the model predicts for the whole year (:ref:`geo-weeks`). Classes with a score
below 0.03 (``min_confidence``) are left out, and
:meth:`~birdnet.GeoPredictionResult.to_set` returns the labels of the others. Like the
acoustic model, the geo model downloads its files on the first load.

The set cannot restrict an acoustic analysis as it is. The 3.0 geo model has classes
that the 3.0 acoustic model lacks and names some others differently, so ``predict``
with ``custom_species_list=species`` raises a :exc:`ValueError`:
:errmsg:`species '…' is not available in the model`. Match the two lists first
(:ref:`location-filter-3-0`).

Next steps
----------

* :doc:`/get-started/concepts` explains models, backends, segments, scores and the
  processes of an analysis.
* :doc:`/guides/analyze-recordings` covers files, folders and lists, and what happens to
  short, long and unreadable recordings.
* :doc:`/guides/results` shows how to read a result, export it and save it for later.
* :repo:`The example folder <example>` of the repository holds the acoustic and the geo
  analysis as scripts that write CSV files, and the files they wrote. Run the scripts
  from the root of the repository.
