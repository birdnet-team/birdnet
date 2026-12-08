Analyze a large dataset
=======================

A single ``predict`` call over thousands of recordings shows no progress and loses every
result when the run stops. This script runs them through one session in chunks, saves
each recording's detections at once, resumes where it stopped and sets aside the files
that cannot be read.

.. _large-datasets-script:

Write the script
----------------

``analyze.py`` analyzes ``recordings/`` with its subfolders and writes one Parquet file
per recording into ``results/detections/``:

.. code-block:: python

   from pathlib import Path

   import pyarrow  # first imported here, on the main thread (see the warning)

   import birdnet

   RECORDINGS = Path("recordings").absolute()
   OUTPUT = Path("results/detections")
   FAILED = Path("results/failed.txt")
   SUFFIXES = {".flac", ".mp3", ".wav"}
   CHUNK_SIZE = 200
   N_WORKERS = 4


   def output_path(recording: Path) -> Path:
     return OUTPUT / f"{recording.relative_to(RECORDINGS)}.parquet"


   def failed_files() -> set[Path]:
     if not FAILED.exists():
       return set()
     lines = FAILED.read_text(encoding="utf-8").splitlines()
     return {Path(line.split("\t")[0]) for line in lines}


   def record_failure(recording: Path, reason: str) -> None:
     with FAILED.open("a", encoding="utf-8") as file:
       file.write(f"{recording}\t{reason}\n")


   def save(result: birdnet.AcousticFilePredictionResult) -> None:
     recording = Path(result.inputs[0])
     if len(result.unprocessable_inputs) > 0:
       record_failure(recording, "header could not be read")
       return
     out = output_path(recording)
     out.parent.mkdir(parents=True, exist_ok=True)
     # A hidden name until the file is complete, so a stop leaves no partial file.
     part = out.with_name(f".{out.name}")
     result.to_parquet(part, silent=True)
     part.replace(out)


   def show_progress(stats: birdnet.AcousticProgressStats) -> None:
     if stats.est_remaining_time_hhmmss is not None:
       print(f"{stats.progress_pct:5.1f} %, {stats.est_remaining_time_hhmmss} left")


   def audio_not_decoded(error: RuntimeError) -> bool:
     # A producer raised, as it does for audio that cannot be decoded.
     return error.__cause__ is None and "-Producer-" in str(error).split("\n")[0]


   if __name__ == "__main__":
     OUTPUT.mkdir(parents=True, exist_ok=True)
     skip = failed_files()
     todo = [
       path
       for path in sorted(RECORDINGS.rglob("*"))
       if path.is_file()
       and path.suffix.lower() in SUFFIXES
       and path not in skip
       and not output_path(path).exists()
     ]
     chunks = [todo[i : i + CHUNK_SIZE] for i in range(0, len(todo), CHUNK_SIZE)]

     model = birdnet.load("acoustic", "3.0", "onnx")
     session = model.predict_session(
       n_workers=N_WORKERS,
       show_stats="progress",
       progress_callback=show_progress,
       on_file_complete=save,
     )
     while chunks:
       failed_run = None
       with session:
         while chunks and failed_run is None:
           chunk = chunks.pop(0)
           print(f"Chunks left after this one: {len(chunks)}")
           try:
             session.run(chunk)
           except RuntimeError as error:
             if not audio_not_decoded(error):
               raise
             failed_run = chunk, error
       # After a failed run the session must be left; the loop enters it again.
       if failed_run is not None:
         chunk, error = failed_run
         if len(chunk) == 1:
           record_failure(chunk[0], str(error).split("\n")[0])
         else:
           # Run the files of the chunk that were not saved one at a time.
           skip = failed_files()
           unsaved = [p for p in chunk if p not in skip and not output_path(p).exists()]
           chunks[:0] = [[path] for path in unsaved]

* **One session, chunked runs.** The workers load the model once per ``with`` block,
  and each :meth:`~birdnet.AcousticPredictionSession.run` takes one chunk. The chunk
  size bounds the combined result that a run builds in your process; with
  ``keep_result=False`` a run builds none (:ref:`per-file-results-only`).
* **One file per recording.** ``on_file_complete`` passes ``save`` the result of each
  recording as soon as it is analyzed (:ref:`per-file-results-contents`). ``save``
  writes under a hidden name and renames the file once it is complete.
* **The worker count.** Under a scheduler, set ``N_WORKERS`` to the cores of your job
  (:ref:`clusters-size`); ``None`` lets birdnet choose
  (:ref:`performance-default-workers`).

.. warning::

   Import pyarrow on the main thread, as the script does. Otherwise ``save`` imports
   it on the thread of ``on_file_complete``, and after a failed run an export on a new
   such thread can crash the process.

.. _large-datasets-progress:

Follow the progress
-------------------

``show_progress`` prints the share of the chunk that is done and the time left about
once a second; ``show_stats="progress"`` adds a summary after each run
(:doc:`/apps/progress`). To estimate the full run, try the script on about 50
typical recordings with ``CHUNK_SIZE = 10``: a later chunk's ``Wall time`` divided by
its ``Total duration``, times the duration of the dataset, estimates it.

.. _large-datasets-resume:

Resume after a stop
-------------------

Start the script again: it skips every recording that has an output file or a line in
``results/failed.txt``. What ``save`` wrote stays on disk after a failed run
(:ref:`per-file-results-errors`) and after a killed process, such as at the time limit
of a job (:ref:`clusters-stopped-job`). ``CHUNK_SIZE`` and ``N_WORKERS`` may change
between starts. An error that a producer did not raise stops the script, such as a
worker killed for lack of memory or an exception in ``save`` (:ref:`errors-failed-run`).

.. _large-datasets-unreadable:

Set aside files that cannot be read
-----------------------------------

The script writes two kinds of damaged files to ``results/failed.txt``, with the path, a
tab and the reason:

* **A header that cannot be read** does not stop the run: ``save`` receives a result
  whose :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs` lists the
  file.
* **Audio that cannot be decoded** fails the whole run with a :exc:`RuntimeError` that
  names a producer but not the file (:ref:`errors-unreadable-files`). The script leaves
  the session (:ref:`sessions-recover`) and runs the unsaved files of the chunk one at
  a time: the file whose own run fails is the damaged one.

To retry a file, delete its line.

.. _large-datasets-merge:

Merge the results
-----------------

.. code-block:: python

   import pyarrow.dataset as ds
   import pyarrow.parquet as pq

   # The default would also skip files and folders whose names start with "_".
   dataset = ds.dataset("results/detections", format="parquet", ignore_prefixes=["."])
   table = dataset.to_table()
   pq.write_table(table, "results/detections.parquet")

   recordings = len(table.column("input").unique())
   print(f"{table.num_rows} detections in {recordings} recordings")

.. code-block:: text

   258 detections in 3 recordings

A recording without detections has no rows.

.. _large-datasets-embeddings:

Extract embeddings instead
--------------------------

An :meth:`~birdnet.AcousticModelV3_0.encode_session` takes ``on_file_complete`` too;
on its results ``unprocessable_inputs()`` is a method. Keep its chunks smaller, or pass
``keep_result=False`` (:ref:`per-file-results-only`): an embedding of BirdNET 3.0
takes 6,400 bytes per segment in the combined result, against 35 for a prediction
with ``top_k=5`` (:ref:`performance-result`).
