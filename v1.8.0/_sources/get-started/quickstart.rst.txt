Quickstart
==========

This page analyzes a recording, saves the detections and lists the species expected at
a location.

Install birdnet
---------------

.. code-block:: bash

   pip install birdnet

:doc:`/get-started/installation` lists the extras for the other backends.

.. _quickstart-example-recording:

Analyze a recording
-------------------

Download :repo-raw:`soundscape.wav <example/soundscape.wav>`, a recording of 120 s, or
use one of your own (:ref:`supported formats <analyze-recordings-formats>`).

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     detections = result.to_dataframe()
     print(detections[["start_time", "species_name", "confidence"]].head(10))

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

* The first :func:`birdnet.load` downloads the model
  (:bn-const:`birdnet.acoustic.models.v3_0.onnx.models["fp32"].dl_size | MB`) into
  :ref:`the model cache <cache-location>`.
* :meth:`~birdnet.AcousticModelV3_0.predict` cuts the recording into 3-second segments
  and runs the model on them in worker processes. Each worker imports your script, so
  the calls have to be under ``if __name__ == "__main__":``
  (:ref:`processes-main-guard`).
* ``confidence`` is the model's score from 0 to 1, not a probability. Each segment
  keeps up to five classes with a score of at least 0.1
  (:ref:`scores-thresholds`).

Save the detections
-------------------

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("soundscape.wav")
     result.to_csv("results/detections.csv")
     result.to_parquet("results/detections.parquet")

The folder ``results`` has to exist. :ref:`Work with results <results-exports>`
compares the export formats.

Analyze a folder
----------------

.. code-block:: python

   import birdnet

   if __name__ == "__main__":
     model = birdnet.load("acoustic", "3.0", "onnx")
     result = model.predict("recordings")
     print(result.n_inputs, "files")
     result.to_csv("results/recordings.csv")

``predict`` takes a file, a folder, which it searches with its subfolders, or a list of
both, and analyzes everything in one run (:doc:`/guides/analyze-recordings`).
:doc:`/guides/large-datasets` shows how to keep the result of each finished file.

Ask the geo model
-----------------

The geo model predicts the species expected at a location and week:

.. code-block:: python

   import birdnet

   model = birdnet.load("geo", "3.0", "onnx")
   result = model.predict(42.5, -76.45, week=20)
   print(result.to_dataframe(sort_by="confidences").head())
   species = result.to_set()
   print(len(species), "classes expected")

.. code-block:: text

                                  species_name  confidence
   0         Spinus tristis_American Goldfinch    0.999944
   1             Cathartes aura_Turkey Vulture    0.999885
   2         Turdus migratorius_American Robin    0.999802
   3  Agelaius phoeniceus_Red-winged Blackbird    0.999681
   4              Cyanocitta cristata_Blue Jay    0.999680
   467 classes expected

``week`` runs from 1 to 48; without it the model predicts for the whole year
(:ref:`geo-weeks`). :ref:`location-filter-3-0` shows how to limit an acoustic analysis
to these species.

Next steps
----------

* :doc:`/get-started/concepts`: models, backends, segments, scores and processes.
* :doc:`/get-started/choose-a-model`: which model and backend to load.
* :doc:`/guides`: one page per task.
