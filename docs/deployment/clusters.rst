Clusters and containers
=======================

On a node shared with other jobs, or in a container, birdnet sizes an acoustic analysis
for the machine it sees: every physical core of the node and, unless a cgroup limits
the job, the memory of the node. Pass the job's cores yourself, fill the model cache
before the jobs start and keep the session logs. The examples use SLURM; birdnet reads
no variable of a scheduler.

.. _clusters-job:

Write a batch job
-----------------

This script, ``analyze.py``, analyzes its share of a folder of recordings in chunks,
with one worker for each core of its job, and saves each chunk:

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

This job script runs it as an array of eight tasks:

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

``BIRDNET_APP_DATA`` and ``BIRDNET_OFFLINE`` use a cache filled beforehand
(`Share the model cache`_), ``TMPDIR`` keeps the session logs
(`Keep the session logs`_), and ``BIRDNET_START_METHOD=spawn`` keeps later sessions
from switching to ``fork`` on Linux with Python 3.11 and 3.12
(:ref:`processes-start-method`).

A restarted task skips the chunks it saved and analyzes a chunk it was stopped in
again; :ref:`the large-dataset guide <large-datasets-script>` saves each file instead.
Keep the file list, the number of tasks and ``CHUNK_SIZE`` the same between restarts,
and number the tasks from 0 without gaps. A file whose audio cannot be decoded fails
its chunk at every restart: check the files first
(:ref:`known-limitations-undecodable`).

.. _clusters-size:

Size the job
------------

**Cores.** ``n_workers=None`` counts every physical core of the node, whatever CPU
affinity or quota the job has (:ref:`performance-default-workers`). Pass the job's
cores, as ``analyze.py`` does. A CPU quota, such as ``docker run --cpus``, shows in
neither ``SLURM_CPUS_PER_TASK`` nor :func:`os.sched_getaffinity`: pass it yourself.

**Threads.** An ``onnx``, ``pt`` or ``pb`` worker on the CPU sizes its threads by the
physical cores of the node (:ref:`backends-threads`): on a 64-core node, 8 workers run
64 threads on the 8 cores of the job, about 8 times slower than one thread each. Request
whole nodes, such as with SLURM's ``--exclusive``, or use the ``tf`` backend, whose
workers run one thread each.

**Memory.** Request memory for the workers, the producers, your process
(:ref:`performance-default-workers`) and the result (:ref:`performance-result`). With
``n_workers=None`` birdnet fits the workers under a cgroup memory limit, such as one the
scheduler or ``docker run --memory`` sets.

.. _clusters-stopped-job:

Find out why a job stopped
--------------------------

* **A** :exc:`RuntimeError` **with a negative exit code**, such as ``-9``: a process
  of the session was killed, as by the out-of-memory killer, or crashed
  (:ref:`errors-process-died`). Lower ``n_workers`` or ``batch_size``, or request more
  memory.
* **No error, and a memory kill**, such as SLURM's :extmsg:`OUT_OF_MEMORY`: your own
  process, which holds the result, was killed. Save the results chunk by chunk, and
  size the job as for a killed worker.
* **No error, and a time limit or preemption**: start the job again; ``analyze.py``
  skips the chunks it saved. More tasks finish sooner.

``SIGTERM`` ends your process at once, without an error or the result, and the other
processes exit soon after (:ref:`processes-interrupt`). A process that hangs is not
noticed, so the job's time limit ends it (:ref:`pipeline-limits`).

.. _clusters-shared-memory:

Give the session enough shared memory
-------------------------------------

The producers hand the audio to the workers through ``/dev/shm``, which takes more
with more workers and larger batches (:ref:`performance-shared-memory`). A container
can have a smaller ``/dev/shm`` than its host:

.. code-block:: bash

   df -h /dev/shm

Enlarge it where needed, in Docker with ``--shm-size``; birdnet does not check it. When
a scheduler kills every process of a job, the segments can stay in ``/dev/shm``
(:ref:`pipeline-shared-memory-cleanup`).

.. _clusters-cache:

Share the model cache
---------------------

Fill the cache once before the jobs start (:ref:`model-cache-share`): on an empty
cache, tasks that start together each download their own copy. The jobs need no write
access to a filled cache unless they use ``show_stats="benchmark"`` or
``birdnet-benchmark``. In a container, mount the cache and point ``BIRDNET_APP_DATA``
at it (:ref:`model-cache-location`).

.. _clusters-logs:

Keep the session logs
---------------------

Each session writes its logs into the folder that :func:`tempfile.gettempdir` names,
and the error of a failed run ends with the path of one (:ref:`pipeline-session-logs`).
A site may delete ``TMPDIR`` when the job ends, so the job script points it next to the
results. It creates the folder before Python starts, because Python skips a ``TMPDIR``
it cannot write to. birdnet deletes no logs (:ref:`logging-clean-up`).

.. _clusters-gpus:

Use the GPUs of a job
---------------------

Pass ``n_workers`` with a GPU ``device``, or a list with one device per worker
(:ref:`gpus-workers`, :ref:`gpus-several`). Where the scheduler assigns GPUs through
``CUDA_VISIBLE_DEVICES``, ``"GPU:0"`` is the job's first GPU on ``onnx`` and ``pt``,
while ``pb`` replaces the variable in its worker (:ref:`backends-device-index`). A geo
model on ``pb`` sets it in your process, and later workers inherit it
(:ref:`gpus-geo-perch`).
