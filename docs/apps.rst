Build apps
==========

.. toctree::
   :hidden:

   apps/processes
   apps/sessions
   apps/progress
   apps/per-file-results
   apps/downloads
   apps/errors
   apps/logging
   apps/typing

For everyone who writes a program around birdnet, from a long batch script to a tool,
a service or a graphical interface.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/apps/processes`

      Which calls start processes, the main guard and start methods, GUIs and frozen
      applications, and what a run does on :kbd:`Ctrl+C` and ``SIGTERM``.

   .. container:: bn-card

      :doc:`/apps/sessions`

      Keep the workers and loaded models for many runs, and recover from a failed run.

   .. container:: bn-card

      :doc:`/apps/progress`

      Drive a progress bar with progress updates, and stop a running analysis from any
      thread.

   .. container:: bn-card

      :doc:`/apps/per-file-results`

      Receive the result of each file as soon as it is analyzed.

   .. container:: bn-card

      :doc:`/apps/downloads`

      Show the model downloads of a first load, cancel one, and catch a failed
      download.

   .. container:: bn-card

      :doc:`/apps/errors`

      Which exception each phase raises, and how to read a failed analysis.

   .. container:: bn-card

      :doc:`/apps/logging`

      See birdnet's log records, open the session log of a failed run, and show the
      native start-up output of TensorFlow and LiteRT.

   .. container:: bn-card

      :doc:`/apps/typing`

      Check settings, fill menus and type-check your code with the value lists and
      ``Literal`` types that birdnet exports.
