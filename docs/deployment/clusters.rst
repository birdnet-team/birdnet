Clusters and containers
=======================

On a node shared with other jobs, or in a container, birdnet sizes an acoustic analysis
for the machine it sees: every physical core of the node and, unless a cgroup limits
the job, the memory available on the node. This page matches what a stopped job shows
to its cause, sizes a batch job for what the scheduler gave it, splits a dataset across
jobs that can restart, and sets up shared memory, the model cache and the logs. The
examples use SLURM; birdnet itself reads no variable of a scheduler.

.. _clusters-stopped-job:

Find out why a job stopped
--------------------------

.. list-table::
   :class: bn-stack
   :header-rows: 1
   :widths: 34 33 33

   * - What the job shows
     - Cause
     - What to do
   * - A :exc:`RuntimeError` from birdnet with a negative exit code, such as ``-9``:
       :errmsg:`Pipeline process '…' exited unexpectedly with exit code … before it
       finished its work.`
     - A process of the session, such as a worker, was killed from outside, for
       example by the out-of-memory killer at the job's memory limit, or crashed in
       native code.
     - Lower ``n_workers`` or ``batch_size``, or request more memory (`Size the
       job`_).
   * - No error from birdnet, and the scheduler reports a memory kill, such as the
       SLURM job state :extmsg:`OUT_OF_MEMORY`
     - Your own process, which holds the result, was killed, or the whole job was.
       The producers and workers exit within a few seconds of your process
       (:ref:`processes-exit`).
     - Save the results chunk by chunk (`Split a dataset across jobs`_), and size the
       job as for a killed worker.
   * - No error from birdnet, and the job reached its time limit or was preempted
       (SLURM: :extmsg:`TIMEOUT`, :extmsg:`PREEMPTED`)
     - The scheduler stopped the processes of the job.
     - Start the job again: ``analyze.py`` (`Write a batch job`_) skips the chunks it
       saved. Split the data into more tasks, which each finish sooner.

A negative exit code is the signal that ended the process, ``-9`` for ``SIGKILL``
(:ref:`errors-process-died`); :ref:`Troubleshooting <troubleshooting-failed-run>` lists
the other messages of a failed run.

birdnet installs no signal handler, so ``SIGTERM`` ends your process at once, without
an error and without the result, as a kill does; in a test on macOS the producers and
workers exited within 2.6 s of it (:ref:`processes-interrupt`).

Your process notices a process that died once the workers' output pauses for
:bn-const:`birdnet.acoustic.inference.process_manager._LIVENESS_POLL_INTERVAL_S | int`
s, so at the latest when the other workers have finished the run, and one that died
after it signalled the end of its work within
:bn-const:`birdnet.acoustic.inference.core.sync.PROMISED_MESSAGE_DEADLINE_S | int` s.
Leaving the session then takes at most about
:bn-const:`birdnet.acoustic.inference.process_manager.TEARDOWN_BUDGET_S | int` s. A
process that hangs is not noticed: a run has no time limit of its own, so the job's
time limit ends it (:ref:`pipeline-limits`).

.. _clusters-job:

Write a batch job
-----------------

This script analyzes its share of a folder of recordings in chunks, with one worker
for each core of its job, and saves each chunk into the folder ``results``; the job
script below creates the folder. Save it as ``analyze.py``:

.. code-block:: python

   import os
   from pathlib import Path

   import birdnet

   SUFFIXES = {".flac", ".mp3", ".wav"}
   CHUNK_SIZE = 100


   def job_cores() -> int:
     # The cores of this job; birdnet's default counts every core of the node.
     if "SLURM_CPUS_PER_TASK" in os.environ:
       return int(os.environ["SLURM_CPUS_PER_TASK"])
     if hasattr(os, "sched_getaffinity"):
       return len(os.sched_getaffinity(0))
     return os.cpu_count() or 1


   if __name__ == "__main__":
     task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
     n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
     files = sorted(
       path
       for path in Path("recordings").rglob("*")
       if path.is_file() and path.suffix.lower() in SUFFIXES
     )
     mine = files[task::n_tasks]

     todo = {}
     for number, start in enumerate(range(0, len(mine), CHUNK_SIZE)):
       out = Path(f"results/task-{task:03d}-chunk-{number:05d}.csv")
       if not out.exists():  # Saved by an earlier run of this task.
         todo[out] = mine[start : start + CHUNK_SIZE]

     model = birdnet.load("acoustic", "3.0", "onnx")
     with model.predict_session(n_workers=job_cores()) as session:
       for out, chunk in todo.items():
         result = session.run(chunk)
         # A task killed while it writes leaves only the .part.csv file.
         part = out.with_suffix(".part.csv")
         result.to_csv(part, silent=True)
         part.replace(out)
         print(out, "holds", result.n_inputs, "files")
         del result  # Frees this chunk's result before the next run.

This job script runs it as an array of eight tasks. Take the cores and the memory of a
task from `Size the job`_; the models come from a cache filled beforehand (`Share the
model cache`_):

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=birdnet
   #SBATCH --array=0-7
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=16G
   #SBATCH --time=12:00:00

   # The Python environment that birdnet is installed in.
   source .venv/bin/activate

   export BIRDNET_APP_DATA=/data/birdnet-models
   export BIRDNET_OFFLINE=1
   export BIRDNET_START_METHOD=spawn
   export TMPDIR="$PWD/tmp/$SLURM_JOB_ID"
   mkdir -p "$TMPDIR" results

   python analyze.py

The variables are set before Python starts, so every process birdnet starts inherits
them (:ref:`environment-timing`):

* ``BIRDNET_APP_DATA`` and ``BIRDNET_OFFLINE`` point at the filled cache and refuse
  downloads (`Share the model cache`_).
* ``BIRDNET_START_METHOD=spawn`` keeps every session of the program on ``spawn``: on
  Linux with Python 3.11 and 3.12, the first process that birdnet starts would switch
  the later sessions to ``fork`` (:ref:`processes-start-method`).
* ``TMPDIR`` keeps the session logs after the job ends (`Keep the session logs`_).

.. _clusters-size:

Size the job
------------

**Cores.** With ``n_workers=None`` and a single ``device``, birdnet starts at most one
worker per physical core of the node, whatever CPU affinity or CPU quota the job has
(:ref:`performance-default-workers`). Pass the job's cores instead, as ``analyze.py``
does: SLURM sets ``SLURM_CPUS_PER_TASK`` when a job asks for ``--cpus-per-task``, and on
Linux :func:`os.sched_getaffinity` returns the logical CPUs a process may run on. A CPU
quota, such as ``docker run --cpus``, shows in neither: pass that number yourself.

**Threads.** On the ``onnx``, ``pt`` and ``pb`` backends a CPU worker runs
``max(1, cores // n)`` threads, where ``cores`` counts the physical cores of the node,
not of the job, and ``n`` the CPU workers (:ref:`backends-threads`). On a 64-core node,
8 workers run 8 threads each: 64 threads on the 8 cores of a job that the scheduler
binds to its cores. ``analyze.py`` does the same there, because it uses ``onnx``.

Such oversubscription is slow: :ref:`birdnet 1.3.1 <changelog-v1-3-1>` reports 8
workers of 8 threads each on an 8-core Linux machine about 8 times slower than workers
of one thread, with BirdNET 3.0 on ``onnx``. Two ways avoid it:

* request whole nodes, such as with SLURM's ``--exclusive``, so that the cores of the
  node are the cores of the job;
* use the ``tf`` backend, whose workers run one thread each, on the CPU only
  (:ref:`backends-tf`).

**Memory.** A number in ``n_workers`` skips the memory estimate: birdnet starts that
many workers whatever they need (:ref:`performance-n-workers`). Request memory for the
workers, the producers, your process and the result: :ref:`the throughput guide
<performance-default-workers>` shows how to print birdnet's estimate of the first three
for your model, backend and batch size, and :ref:`how to estimate the result
<performance-result>`.

With ``n_workers=None``, on a whole node for example, birdnet fits the workers into the
memory available on the node, or under the job's cgroup memory limit where that leaves
less. It sees a limit that a cgroup enforces, such as a memory request that the
scheduler enforces through a cgroup or the limit Docker sets for
``docker run --memory``, but not a limit enforced another way. The line it logs for its
choice names the source after the memory available: ``(cgroup limit)`` or ``(host)``.

.. _clusters-split:

Split a dataset across jobs
---------------------------

``analyze.py`` gives each task of the array every ``n_tasks``-th file of a sorted list,
so a task finds the same files each time it starts, as long as the folder does not
change. SLURM sets ``SLURM_ARRAY_TASK_ID`` and ``SLURM_ARRAY_TASK_COUNT`` in each task.
The script expects task IDs from 0 without gaps, as ``--array=0-7`` numbers them; with
gaps, some files belong to no task.

Each task runs its files through one session, chunk by chunk: the workers load the
model once for all chunks (:doc:`/apps/sessions`), and only one chunk's result is in
memory at a time. The task saves each chunk before the next run and skips the chunks it
finds on disk, so a task that was stopped goes on where it stopped. Keep the file list,
the number of tasks and ``CHUNK_SIZE`` the same between restarts, or the saved chunks
no longer match their files.

The pattern has two limits:

* A task stopped in the middle of a chunk analyzes the whole chunk again.
  :ref:`The script of the large-dataset guide <large-datasets-script>` saves each file
  as soon as it is done.
* A file whose header can be read but whose audio cannot be decoded fails its whole
  run, so the task fails on the same chunk at every restart. Check the files before
  the jobs start (:ref:`known-limitations-undecodable`).

.. _clusters-shared-memory:

Give the session enough shared memory
-------------------------------------

The producers hand the audio to the workers through a ring in shared memory, on Linux a
set of files in ``/dev/shm`` (:ref:`pipeline-shared-memory`). The ring grows with the
workers and the batch size: with BirdNET 3.0, eight workers and the default
``prefetch_ratio``, it takes 5.9 MiB at ``batch_size=1`` and 375 MiB at
``batch_size=64`` (:ref:`performance-shared-memory`).

A container can have a smaller ``/dev/shm`` than its host. Check its size inside the
container:

.. code-block:: bash

   df -h /dev/shm

Where the rings of the sessions that run at the same time need more, enlarge
``/dev/shm``, in Docker with ``--shm-size``. birdnet does not compare the ring with the
room left in ``/dev/shm``, and what a run does when the ring does not fit was not
checked.

When a scheduler kills every process of a job, Python's resource tracker, which removes
the shared memory of a killed session, can be among them. On Linux the segments then
stay in ``/dev/shm`` until they are deleted (:ref:`pipeline-shared-memory-cleanup`).

.. _clusters-cache:

Share the model cache
---------------------

Fill the cache once, from a machine with network access, before the jobs start. On an
empty cache, tasks that start together each download their own copy of a 3.0 model
file of ``tf``, ``onnx`` or ``pt``, and tasks on two nodes can download the same zip at
once, because the locks compare process IDs on one machine only (:ref:`cache-locks`).

Set ``BIRDNET_OFFLINE=1`` in the jobs, so that a model missing from the cache fails a
job at once instead of being downloaded by the tasks. :ref:`The model cache guide
<model-cache-share>` gives the steps, read access for other accounts included: the jobs
need no write access to a filled cache unless they use ``show_stats="benchmark"`` or
``birdnet-benchmark``.

In a container, mount the cache and point ``BIRDNET_APP_DATA`` at it, or each new
container downloads the models again into its home folder
(:ref:`model-cache-location`).

.. _clusters-logs:

Keep the session logs
---------------------

Each acoustic session writes two log files into the folder that
:func:`tempfile.gettempdir` names, and birdnet deletes neither
(:ref:`pipeline-session-logs`). The error of a failed run ends with the path of the
first, which ``show_stats="benchmark"`` moves into its benchmark folder. On a cluster:

* A site may set ``TMPDIR`` to a folder that it deletes when the job ends, and the log
  that an error names goes with it. The job script points ``TMPDIR`` at a folder next
  to the results instead.
* Create that folder before Python starts: Python skips a ``TMPDIR`` it cannot write
  to and takes the next candidate, such as ``/tmp`` (:ref:`environment-libraries`).
* Remove old logs when no session of yours is open (:ref:`logging-clean-up`).
* On the ``tf`` and ``pb`` backends, ``BIRDNET_TF_VERBOSE=1`` in the job script keeps
  in the job's standard error what TensorFlow and LiteRT write as they start, which
  birdnet otherwise shows only when that step fails (:ref:`environment-tf-verbose`).

.. _clusters-gpus:

Use the GPUs of a job
---------------------

:doc:`The GPU guide </deployment/gpus>` shows how to install the runtimes and run
analyses on one or several GPUs. Under a scheduler, three more things matter:

* Pass ``n_workers`` with a GPU ``device``, or for several GPUs a list with one device
  per worker (:ref:`gpus-several`). On Linux and Windows, ``n_workers=None`` plans with
  the cores and memory of the node, not of the GPU, and every worker loads its own copy
  of the model onto the GPU (:ref:`gpus-workers`).
* A scheduler can assign GPUs through ``CUDA_VISIBLE_DEVICES``. The ``onnx`` and ``pt``
  backends hand the ``N`` of ``"GPU:N"`` to their runtime, which counts only the GPUs
  the variable leaves visible, so ``"GPU:0"`` is the first GPU of the job. The ``pb``
  backend replaces the variable with ``N`` in its worker, so the scheduler's value no
  longer applies there (:ref:`backends-device-index`).
* The geo model, which predicts the species expected at a location and week, runs in
  your process. On ``pb`` it sets ``CUDA_VISIBLE_DEVICES`` there, also on the CPU, and
  every worker that your process starts later with ``spawn`` or ``fork`` inherits that
  value (:ref:`environment-set`, :ref:`gpus-geo-perch`).
