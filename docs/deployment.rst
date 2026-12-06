Deployment
==========

.. toctree::
   :hidden:

   deployment/performance
   deployment/benchmarking
   deployment/gpus
   deployment/mac-gpu
   deployment/model-cache
   deployment/clusters
   deployment/edge

For running birdnet on large datasets and on machines other than your own: size workers
and memory, measure throughput, use GPUs, prepare the model cache for offline machines,
and run on clusters, in containers and on small devices. The script that analyzes a
large dataset is in the guides: :doc:`/guides/large-datasets`.

.. container:: bn-cards

   .. container:: bn-card

      :doc:`/deployment/performance`

      How birdnet picks the worker count, how to size workers, batches and producers
      for a machine, and how much memory a result takes.

   .. container:: bn-card

      :doc:`/deployment/benchmarking`

      Measure throughput and memory on your own hardware, find what limits a run, and
      get numbers that you can compare.

   .. container:: bn-card

      :doc:`/deployment/gpus`

      Install a GPU runtime, run analyses on one or several NVIDIA GPUs or through
      DirectML, and recognize a GPU that cannot be used.

   .. container:: bn-card

      :doc:`/deployment/mac-gpu`

      :bdg-warning:`experimental` Run the acoustic BirdNET 3.0 model on the GPU of a
      Mac with Apple silicon through CoreML, plan for what each session costs, and fall
      back to the CPU.

   .. container:: bn-card

      :doc:`/deployment/model-cache`

      Place the model cache, fill it ahead of time, work offline, share it between
      machines and keep it in CI.

   .. container:: bn-card

      :doc:`/deployment/clusters`

      Find out why a job stopped, size batch jobs for what the scheduler gave them, and
      set up shared memory, the model cache and the logs.

   .. container:: bn-card

      :doc:`/deployment/edge`

      Install birdnet without TensorFlow on a Raspberry Pi or another small Linux
      device, keep memory low and analyze audio as it is recorded.
