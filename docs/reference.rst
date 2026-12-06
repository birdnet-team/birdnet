Reference
=========

.. toctree::
   :hidden:

   reference/api
   reference/models
   reference/support-matrix
   reference/backends
   reference/result-formats
   reference/pipeline
   reference/cache
   reference/environment
   reference/cli
   reference/changelog

The exact contracts to look up while you write code or read an error: the public API,
the facts of each model, the supported combinations, backends and devices, result
formats, the pipeline of an analysis, the model cache, environment variables, the
benchmark command and the changelog.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/reference/api`

      Every public function, class, type and constant of birdnet, with signatures,
      defaults and the exceptions that each call raises.

   .. container:: bn-card

      :doc:`/reference/models`

      The classes, input, embeddings, labels, file releases, licenses and citation of
      each model that birdnet runs.

   .. container:: bn-card

      :doc:`/reference/support-matrix`

      Every combination of model, version, backend and precision that the loaders
      accept, with the runtime it needs and its limits.

   .. container:: bn-card

      :doc:`/reference/backends`

      What each backend runs on, the full grammar of the ``device`` argument, and how a
      worker uses threads and batches.

   .. container:: bn-card

      :doc:`/reference/result-formats`

      Every export of a result, field by field, the time and dtype rules, and what a
      result does not record.

   .. container:: bn-card

      :doc:`/reference/pipeline`

      The processes, threads and shared memory of an acoustic session, its time limits
      and ordering guarantees, and the files it writes.

   .. container:: bn-card

      :doc:`/reference/cache`

      Where the model cache is, what it holds, how birdnet checks and downloads its
      files, and what is safe to delete.

   .. container:: bn-card

      :doc:`/reference/environment`

      The environment variables that birdnet reads, depends on and sets, with their
      values, when each is read and what it does.

   .. container:: bn-card

      :doc:`/reference/cli`

      The options, exit codes, status line, summaries and files of the
      ``birdnet-benchmark`` command.

   .. container:: bn-card

      :doc:`/reference/changelog`

      The notable changes of each release, newest first, as ``CHANGELOG.md`` records
      them.
