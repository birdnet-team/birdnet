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

One page per task of an analysis, each with complete scripts. For runs that take hours,
:doc:`/apps` shows sessions, progress, per-file results and error handling.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/guides/analyze-recordings`

      Which files a call reads, and what happens to short, long and unreadable ones.

   .. container:: bn-card

      :doc:`/guides/results`

      Read the result arrays, export them, and save and reload a result.

   .. container:: bn-card

      :doc:`/guides/scores`

      What the scores mean, and how thresholds and ``top_k`` decide what a result
      keeps.

   .. container:: bn-card

      :doc:`/guides/species-lists`

      The labels and languages of each model, and species lists that match them.

   .. container:: bn-card

      :doc:`/guides/segments`

      Segment length, overlap, speed and band-pass, and how result times map back.

   .. container:: bn-card

      :doc:`/guides/audio-arrays`

      Analyze NumPy arrays from a recorder, a stream or another library.

   .. container:: bn-card

      :doc:`/guides/embeddings`

      Compute one embedding per segment for clustering, search and training, and
      store them.

   .. container:: bn-card

      :doc:`/guides/geo`

      Predict the species expected at a location and week, and export them.

   .. container:: bn-card

      :doc:`/guides/location-filter`

      Keep only the species expected at the place and week of a recording.

   .. container:: bn-card

      :doc:`/guides/custom-classifiers`

      Load custom classifier exports, PyTorch and ONNX models and copies of official
      model files.

   .. container:: bn-card

      :doc:`/guides/perch`

      Load Google's Perch v2, choose logits or scores, and read its labels.

   .. container:: bn-card

      :doc:`/guides/large-datasets`

      One script for thousands of recordings that saves each file's detections and
      resumes after a stop.
