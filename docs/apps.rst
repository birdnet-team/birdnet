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

For everyone who writes a program around birdnet, from a batch script that runs for
hours to a tool, a service or a graphical interface: how to structure the processes
birdnet starts, keep sessions open, report progress, cancel and interrupt runs, receive
each file's result, show downloads, handle errors, read logs and type-check settings.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/apps/processes`

      Which calls start processes, the main guard and start methods, how to run
      birdnet from notebooks, GUIs, services and frozen applications, and what a run
      does on :kbd:`Ctrl+C` and ``SIGTERM``.

   .. container:: bn-card

      :doc:`/apps/sessions`

      Keep the workers and loaded models for many runs, know what each state of a
      session allows, and recover from a failed run.

   .. container:: bn-card

      :doc:`/apps/progress`

      Drive a progress bar or job monitor with progress updates, and stop a running
      analysis cleanly from any thread.

   .. container:: bn-card

      :doc:`/apps/per-file-results`

      Receive the result of each file as soon as it is analyzed, and know when and
      where the callback runs and what happens when it raises.

   .. container:: bn-card

      :doc:`/apps/downloads`

      Show the model downloads of a first load in a GUI or log, cancel one, and catch a
      failed download.

   .. container:: bn-card

      :doc:`/apps/errors`

      Which exception each phase raises, the three shapes of a failed analysis, and
      how to reach the root cause.

   .. container:: bn-card

      :doc:`/apps/logging`

      See birdnet's log records, find the session log that a failed run names, and
      show the native start-up output of TensorFlow and LiteRT.

   .. container:: bn-card

      :doc:`/apps/typing`

      Check settings, fill menus and type-check your code with the value lists and
      ``Literal`` types that birdnet exports and its type stub.
