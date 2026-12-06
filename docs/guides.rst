Guides
======

.. toctree::
   :hidden:

   guides/analyze-recordings
   guides/results
   guides/scores
   guides/species-lists
   guides/segments
   guides/audio-arrays
   guides/embeddings
   guides/geo
   guides/location-filter
   guides/custom-classifiers
   guides/perch
   guides/large-datasets

The tasks of an analysis, for everyone who runs birdnet on their recordings: from the
files it reads to scores, species lists, segments, embeddings, locations, custom
classifiers, Perch v2 and one script for a large dataset. Each guide shows complete
scripts that you can run. For runs that take hours, the section :doc:`/apps` shows how
to :doc:`keep a session open </apps/sessions>`, :doc:`report progress </apps/progress>`,
:doc:`receive each file's result </apps/per-file-results>` and
:doc:`handle errors </apps/errors>`.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/guides/analyze-recordings`

      Which files a call reads, in which order the result lists them, and what happens
      to short, long, multichannel and unreadable files.

   .. container:: bn-card

      :doc:`/guides/results`

      Read the result arrays correctly, export them to tables and files, save and
      reload a result, and find the inputs that could not be read.

   .. container:: bn-card

      :doc:`/guides/scores`

      What the scores of each model mean, and how thresholds, ``top_k`` and species
      lists decide which classes a result keeps.

   .. container:: bn-card

      :doc:`/guides/species-lists`

      The labels and languages of each model, and how to build a species list that
      matches the labels exactly.

   .. container:: bn-card

      :doc:`/guides/segments`

      How a recording is cut into segments, what segment length, overlap, speed and
      band-pass change, and how the times of a result map back to it.

   .. container:: bn-card

      :doc:`/guides/audio-arrays`

      Analyze NumPy arrays from a recorder, a stream or another library, in the layout
      that birdnet reads.

   .. container:: bn-card

      :doc:`/guides/embeddings`

      Compute one embedding per segment for clustering, search and training
      classifiers, and store the embeddings of large runs.

   .. container:: bn-card

      :doc:`/guides/geo`

      Predict the species expected at a location and week, for one location or many,
      set the threshold and export the species.

   .. container:: bn-card

      :doc:`/guides/location-filter`

      Keep only the species expected at the place and week of a recording, in a
      BirdNET 3.0 or BirdNET 2.4 analysis.

   .. container:: bn-card

      :doc:`/guides/custom-classifiers`

      Load custom classifier exports, PyTorch and ONNX models and copies of official
      model files, and check them before a run.

   .. container:: bn-card

      :doc:`/guides/perch`

      Load Google's Perch v2, choose logits, scores or softmax values, read its labels
      and compute its embeddings.

   .. container:: bn-card

      :doc:`/guides/large-datasets`

      One script for thousands of recordings that shows progress, saves each file's
      detections, resumes after a stop and sets aside unreadable files.
