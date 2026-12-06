Analyze a large dataset
=======================

A single ``predict`` call with its defaults over thousands of recordings shows no
progress, keeps every recording's result in your process until the end and loses them
all when the run stops. This page builds a script that runs the recordings through one
session in chunks, prints progress, saves each recording's detections as soon as it is
analyzed, resumes where it stopped and sets aside the files that cannot be read.

.. _large-datasets-script:

Write the script
----------------

The script analyzes the folder ``recordings/`` and its subfolders with BirdNET 3.0 and
writes one Parquet file per recording into ``results/detections/``, in the same
subfolders. It creates the folders it needs. Save it as ``analyze.py``:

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

What its parts do:

* **One session, chunked runs.** The workers load the model once per ``with`` block,
  and each :meth:`~birdnet.AcousticPredictionSession.run` takes one chunk. A run also
  builds a combined result of its chunk in your process, which the chunk size bounds.
  The script discards it: by the time ``run`` returns, ``save`` has returned for every
  file of the chunk.
* **One file per recording.** ``on_file_complete`` passes ``save`` the result of each
  recording as soon as it is analyzed (:ref:`per-file-results-contents`). ``save``
  writes under a hidden name and renames the file once it is complete.
* **The worker count.** With ``N_WORKERS = None``, birdnet fits the workers to the
  available memory, at most one per physical core of the whole machine
  (:ref:`performance-default-workers`). On a shared machine or under a scheduler, set
  it to the cores of your job (:ref:`performance-n-workers`, :ref:`clusters-size`).

.. warning::

   Import pyarrow on the main thread, as the script does. Without the import at the
   top, the first ``save`` would import it on the thread of ``on_file_complete``, and
   after a failed run the session, entered again, calls ``save`` on a new thread. With
   pyarrow 25.0.0 on Python 3.13 on macOS, such a later export crashed the process with
   a segmentation fault (:ref:`known limitation <known-limitations-pyarrow-callback>`).

.. _large-datasets-progress:

Follow the progress
-------------------

``show_stats="progress"`` prints only a summary after each run that completes. The
updates during a run go to ``show_progress`` about once a second. It prints the share
of the chunk that is done and the time left, extrapolated from the speed of the chunk
so far. With ``CHUNK_SIZE = 1``, one worker and two copies of the example recording,
the second chunk printed:

.. code-block:: text

   Chunks left after this one: 0
    27.5 %, 0:00:03 left
    55.0 %, 0:00:02 left
    92.5 %, 0:00:01 left
   100.0 %, 0:00:00 left
   100.0 %, 0:00:00 left
   -------------------------------
   ----------- Summary -----------
   -------------------------------
   Start time: 12/05/2026 01:42 AM
   End time:   12/05/2026 01:42 AM
   Wall time:  0:00:03.272409
   Input: 1 file(s) (WAV)
     Total duration: 0:02:00
     Average duration: 0:02:00
     Minimum duration (single file): 0:02:00
     Maximum duration (single file): 0:02:00
   Memory usage:
     Buffer: 0.73 M (shared memory)
     Result: 2.86 M (NumPy)
   Performance:
     37 x real-time (RTF: 0.02727008)
     12 segments/s (0:00:36.670228 audio/s)

The progress page shows :ref:`a progress bar with tqdm <progress-turn-on>`,
:ref:`the thread the updates arrive on <progress-threads>` and
:ref:`the fields that serve a display <progress-fields>`;
:class:`~birdnet.AcousticProgressStats` lists them all.

.. _large-datasets-estimate:

Estimate time and memory
------------------------

Before the full run, try the script on about 50 recordings that are like the rest in
format, length and site, with ``CHUNK_SIZE = 10``. Skip the summary of the first chunk,
whose time includes the start of the workers. For a later chunk, its ``Wall time``
divided by its ``Total duration``, times the duration of the whole dataset, estimates
the full run with the same settings.

This script sums the duration of the dataset from the file headers and finds the
longest file:

.. code-block:: python

   from pathlib import Path

   import soundfile

   SUFFIXES = {".flac", ".mp3", ".wav"}


   def duration_s(path: Path) -> float:
     try:
       return soundfile.info(path).duration
     except soundfile.SoundFileError:
       return 0.0  # birdnet cannot read this header either


   files = [p for p in Path("recordings").rglob("*") if p.suffix.lower() in SUFFIXES]
   durations = [duration_s(path) for path in files if path.is_file()]
   print(f"{len(durations)} files, {sum(durations) / 3600:.2f} h of audio")
   print(f"longest: {max(durations):.0f} s")

For the two example recordings it printed:

.. code-block:: text

   2 files, 0.07 h of audio
   longest: 120 s

The combined result of a chunk takes ``CHUNK_SIZE`` × the segments of its longest
recording × ``top_k`` × 7 bytes in your process, plus the copies that wait for ``save``
(:ref:`performance-result`). For 200 recordings of one hour, with the default 3 s
segments and ``top_k=5``, that is 8,400,000 bytes.
:ref:`Throughput and memory <performance-default-workers>` estimates the memory of the
workers.

.. _large-datasets-resume:

Resume after a stop
-------------------

Start the script again with the same ``RECORDINGS``: it skips every recording that has
an output file or a line in ``results/failed.txt``. What ``save`` wrote stays on disk
after a failed run (:ref:`per-file-results-errors`), and after a killed process, such
as at the time limit of a job or by preemption (:ref:`clusters-stopped-job`).
``CHUNK_SIZE`` and ``N_WORKERS`` may change between starts.

An error that a producer raised is handled (`Set aside files that cannot be read`_).
Any other error stops the script, such as a worker killed for lack of memory or an
exception in ``save``. The message of a failed run usually ends with the path of the
session log (:ref:`errors-failed-run`).

.. _large-datasets-unreadable:

Set aside files that cannot be read
-----------------------------------

The script writes two kinds of damaged files to ``results/failed.txt``, one line each:
the path, a tab and the reason.

* **A header that cannot be read**, such as in an empty file, does not stop the run.
  ``save`` receives a result without segments whose
  :attr:`~birdnet.AcousticPredictionResultBase.unprocessable_inputs` lists the file.
* **Audio that cannot be decoded** after a readable header fails the whole run with a
  :exc:`RuntimeError` that has no ``__cause__``. Its first line,
  :errmsg:`Pipeline process '…' failed: …`, names a producer and quotes the decoder's
  error. Neither the message nor the session log at its default level names the file
  (:ref:`errors-unreadable-files`, :ref:`known-limitations-undecodable`).

The damaged file never reaches ``save``, so it is among the unsaved files of its chunk.
After such a failed run, the script leaves the session (:ref:`sessions-recover`) and
runs the unsaved files of the chunk one at a time: the file whose own run fails is the
damaged one, and the error's first line is its reason. It treats every error that a
producer raises this way. A damaged file fails at most two runs, its chunk's and its
own, and each failed run costs a new start of the workers when the script goes on.

To retry a file as it is, delete its line. A converted copy next to it, with another
suffix such as ``.wav``, gets an output name of its own, so the next start analyzes the
copy while the line keeps skipping the original.

.. _large-datasets-merge:

Merge the results
-----------------

pyarrow reads the folder of Parquet files as one dataset:

.. code-block:: python

   import pyarrow.dataset as ds
   import pyarrow.parquet as pq

   # The default would also skip files and folders whose names start with "_".
   dataset = ds.dataset("results/detections", format="parquet", ignore_prefixes=["."])
   table = dataset.to_table()
   pq.write_table(table, "results/detections.parquet")

   recordings = len(table.column("input").unique())
   print(f"{table.num_rows} detections in {recordings} recordings")

For three copies of the example recording it printed:

.. code-block:: text

   258 detections in 3 recordings

The table has the columns and types of
:meth:`~birdnet.AcousticPredictionResultBase.to_arrow_table`
(:ref:`result-formats-arrow`), and its ``confidence`` column holds scores, not
probabilities. In the merged table:

* ``input`` holds the absolute path of each recording on the machine that analyzed it;
* a recording without detections has no rows, only its output file;
* the schema metadata is that of one of the files, so ``n_inputs`` reads ``1``;
* files whose names start with a dot are left out, such as the hidden file of an
  interrupted ``save``.

.. _large-datasets-embeddings:

Extract embeddings instead
--------------------------

This script, ``encode.py``, writes the embeddings of each recording into a Parquet file
of its own in ``results/embeddings/``, through an
:meth:`~birdnet.AcousticModelV3_0.encode_session`, and resumes as ``analyze.py`` does:

.. code-block:: python

   from pathlib import Path

   import pyarrow  # first imported here, on the main thread (see the warning)

   import birdnet

   RECORDINGS = Path("recordings").absolute()
   OUTPUT = Path("results/embeddings")
   SUFFIXES = {".flac", ".mp3", ".wav"}
   CHUNK_SIZE = 20
   N_WORKERS = 4


   def output_path(recording: Path) -> Path:
     return OUTPUT / f"{recording.relative_to(RECORDINGS)}.parquet"


   def save(result: birdnet.AcousticFileEncodingResult) -> None:
     # A method here; on a prediction result it is a property.
     if len(result.unprocessable_inputs()) > 0:
       return
     out = output_path(Path(result.inputs[0]))
     out.parent.mkdir(parents=True, exist_ok=True)
     part = out.with_name(f".{out.name}")
     result.to_parquet(part, silent=True)
     part.replace(out)


   if __name__ == "__main__":
     todo = [
       path
       for path in sorted(RECORDINGS.rglob("*"))
       if path.is_file()
       and path.suffix.lower() in SUFFIXES
       and not output_path(path).exists()
     ]
     model = birdnet.load("acoustic", "3.0", "onnx")
     with model.encode_session(n_workers=N_WORKERS, on_file_complete=save) as session:
       for i in range(0, len(todo), CHUNK_SIZE):
         session.run(todo[i : i + CHUNK_SIZE])

With the two example recordings and ``N_WORKERS = 1``, it wrote
``site-a.wav.parquet`` and ``site-b.wav.parquet``, 40 embeddings each.

* **Smaller chunks.** ``CHUNK_SIZE`` is 20, since an embedding takes ``emb_dim`` × 5
  bytes per segment in the combined result, 6,400 for BirdNET 3.0, against 35 for a
  prediction with ``top_k=5``: 200 recordings of one hour take 1,536,000,000 bytes,
  1.4 GiB (:ref:`performance-result`).
* **No list of damaged files.** A file whose header cannot be read is tried again at
  every start, and one whose audio cannot be decoded stops the script at every start
  until you move it away; ``analyze.py`` sets both aside
  (`Set aside files that cannot be read`_).

The embeddings guide shows how to :ref:`read such a file back <embeddings-store>`.
