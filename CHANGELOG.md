# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.8.0] - 2026-12-20

### Added

- `AcousticModelV3_0.species_list_for(prediction)` turns a geo 4.0 prediction into the BirdNET 3.0 labels to pass as `custom_species_list`, matched by scientific name in any language. It also keeps the 24 classes trained on a species that the geo model divides into several, where the geo model expects only one that BirdNET 3.0 has no class for: the label intersection that the location filter guide used dropped them, such as the Marsh Wren in Utah and the Willet in North Dakota ([#222](https://github.com/birdnet-team/birdnet/issues/222), [#223](https://github.com/birdnet-team/birdnet/pull/223)).

### Changed

- With `on_file_complete`, the results that wait for a slow callback are bounded at about 256 MiB: the session then reads no further audio until the callback has brought them down to half of that, where they piled up for as long as the callback was the slower one. With a stand-in model at 1,000 segments per second and a callback at 330, the calling process of an embeddings run over 150 one-hour recordings grew by 268 MiB in place of 591, and the run took the same 542 s ([#221](https://github.com/birdnet-team/birdnet/pull/221)).
- With `n_workers` not given, the `onnx` backend on a CPU starts half the number of cores, with two threads per worker, where the memory holds more workers than that but fewer than four fifths of the cores: such a count gave every worker one thread and left the other cores idle. Pinned to 6 cores, 3 workers with two threads each ran the 3.0 model 24 % faster than 4 with one ([#220](https://github.com/birdnet-team/birdnet/pull/220)).
- With `n_workers` not given and a `batch_size` of eight segments per physical core or more, the `onnx` backend on a CPU with up to 12 cores starts one worker, which runs a segment of the batch on each core on one copy of the model: on 12 cores the 3.0 model held 0.7 GiB where a worker per core held 6.1. It ran from 3 % slower (4 cores) to 6 % faster (12 cores) than a worker per core ([#220](https://github.com/birdnet-team/birdnet/pull/220)).

### Removed

- The `repro` extra, which pinned the versions of the dependencies: the pins covered every package on Linux with Python 3.11 and 3.12 only, most dated from November 2025, and no test compared results under them. `pip install "birdnet[repro]"` now prints a warning and installs birdnet without pins; birdnet 1.7.0 and older keep the extra ([#88](https://github.com/birdnet-team/birdnet/issues/88), [#216](https://github.com/birdnet-team/birdnet/pull/216)).

### Bugfixes

- With PyTorch 2.16 the `pt` backend loaded no model and raised `AttributeError: module 'torch.jit' has no attribute 'load'`: PyTorch 2.16 has no `torch.jit.load`, with which the backend loads its TorchScript models. `birdnet[pt]` now installs PyTorch older than 2.16 ([#223](https://github.com/birdnet-team/birdnet/pull/223)).
- An MP3 with a low bitrate, such as 32 kbit/s at 44.1 kHz or 16 kbit/s at 16 kHz, was decoded wrong for up to 290 ms after the start of every segment: python-soundfile seeks after each read, and the MP3 decoder then starts anew without the frames that small frames build on. A file is now decoded in one go, which moves the scores of such a recording by up to 0.19, with 2 s of overlap by up to 0.54 ([#219](https://github.com/birdnet-team/birdnet/pull/219)).
- An MP3 with less audio than its length says no longer fails the run: libsndfile takes the length of an MP3 without a Xing header from the file size, tags included, so a segment could start past the end of the audio, read no samples and stop the analysis of every file with `ValueError: invalid number of data points (0) specified`, and the segment across the end was stretched to the announced length. Such a file, or a copy that was cut short, is now analyzed up to where its audio ends, and `input_durations` and the end times of its segments give the length that was decoded ([#215](https://github.com/birdnet-team/birdnet/issues/215), [#217](https://github.com/birdnet-team/birdnet/pull/217)).

## [1.7.0] - 2026-12-09

### Added

- TensorFlow on Python 3.14: `birdnet[tf]` and `birdnet[and-cuda]` install it there, since TensorFlow publishes Python 3.14 wheels from 2.22.0 on (Linux, macOS ARM64, Windows x86_64), so the `pb` backends, the default TFLite interpreter, custom classifiers and Perch V2 run on 3.14 too. The geo 3.0 `tf` backend does not: it needs TensorFlow 2.18 or 2.19, which have wheels for Python 3.12 and older only ([#191](https://github.com/birdnet-team/birdnet/pull/191)).
- Experimental: on a Mac with Apple silicon `device="GPU"` runs the official acoustic 3.0 `onnx` `fp32` model on the GPU through CoreML, with nothing more to install; it is tested on one machine only, an M1 with macOS 15.1, where a 10-minute recording took 4.4 s against 7.5 to 9.9 s on the CPU. It takes 3.0 s segments only, every session first tries the model in a process of its own (2 to 3 s; about 10 s and 1 GB of disk the first time, and about 8 s again once macOS has cleared its copy of the model, which it does within minutes when the disk is nearly full), so a few minutes of audio are faster on the CPU, and a model that does not start raises an error that names `device="CPU"` ([#101](https://github.com/birdnet-team/birdnet/issues/101), [#193](https://github.com/birdnet-team/birdnet/pull/193), [#194](https://github.com/birdnet-team/birdnet/pull/194)).
- `keep_result=False` on the acoustic `predict(..)`, `encode(..)`, `predict_session(..)` and `encode_session(..)`, together with `on_file_complete`: the segments of a file then go to its callback only, and the run returns a result that names the files, their durations and the unprocessable ones but has no segments. A run holds the files in progress in memory, where it otherwise holds every file padded to the longest one: with 2,000 recordings of 6 s and one of an hour, the calling process of an embeddings run with 1,024 values per segment reserves 0.5 GiB where it reserves 12.2 GiB with the result kept ([#211](https://github.com/birdnet-team/birdnet/pull/211)).
- The geo model 4.0, `birdnet.load("geo", "4.0", backend)` with the `tf`, `pb`, `pt` and `onnx` backends: 17,612 species, scored by how often each is reported at a place, 11,655 of them under the labels of BirdNET 3.0, with names in the 29 languages of the 3.0 models from the BirdNET+ Taxonomy v0.6-Dec2026 ([#214](https://github.com/birdnet-team/birdnet/pull/214)).

### Changed

- On a Mac `device="GPU"` starts one worker by default, since a second one ran 12 % faster on an M1 for twice the memory, and the 3.0 methods run 8 segments per batch there when `batch_size` is not given; their `batch_size` now defaults to `None`, which is 1 anywhere else ([#101](https://github.com/birdnet-team/birdnet/issues/101), [#193](https://github.com/birdnet-team/birdnet/pull/193)).
- `predict(..)`, `predict_arrays(..)`, `encode(..)` and `encode_arrays(..)` of the acoustic models are annotated with the result class they return, such as `AcousticFilePredictionResult`, in place of its base class, so a type checker accepts the members only that class has, such as `get_unprocessed_files()` ([#204](https://github.com/birdnet-team/birdnet/pull/204)).
- The documentation is rewritten for developers who call birdnet from their own code, in six sections from Get started to Help, with the tables of supported combinations, model facts and defaults generated from the code. It is published for each release and, as the development version, for `main`, with a version switcher, and the addresses of the old pages forward to their new places ([#205](https://github.com/birdnet-team/birdnet/pull/205)).
- A worker of the `onnx` backend with several CPU threads runs the rows of a batch in parallel, one thread each, once a batch has a row for every thread, where it ran the whole batch through its operators at once: with 2 or 5 workers at `batch_size=64` the 3.0 model runs about 74 segments per second in 545 MiB per worker instead of 51 in 1693 MiB (12-core Linux desktop), memory that under a limit of 8 GiB had cost the default worker count a worker to the out-of-memory killer. `n_workers=1` with four segments per core or more in a batch thereby saves memory within 4 % of the speed of a worker per core (three machines), the default worker count is unchanged, and in a session that is reused an input of a single segment after such a batch runs on one thread, 84 ms instead of 26 ms on that desktop ([#182](https://github.com/birdnet-team/birdnet/pull/182)).
- A prediction run with `top_k=None` returns arrays as wide as its segment with the most detections needs, at least one slot, where they were as wide as the model's class list: 50,000 recordings of 15 minutes took 1,146 GiB with the 11,725 classes of the 3.0 model and take under 2 GiB with at most 8 detections in a segment. The detections and their order in `to_structured_array()` and the exports stay the same; `species_ids`, `species_probs` and `species_masked` get the shorter last axis, which `top_k` of the result gives and which differs from run to run, and no longer carry the scores below the thresholds, which `default_confidence_threshold=None` returns for every class as before. A result passed to `on_file_complete` is as wide as its own file needs ([#207](https://github.com/birdnet-team/birdnet/pull/207)).
- With `n_workers` not given and a `batch_size` above 1, the default worker count is planned with the rows of a batch a CPU worker has in the model at the same time, where it counted the whole batch into every worker: one row for the `tf` backends, at most one per thread for `onnx`, still the whole batch for `pb` and on a GPU, plus one ring slot per worker. At `batch_size=64` a 2.4 TFLite worker was planned at 1254 MiB and holds 317, so under a limit of 8 GiB on 12 cores a run started 5 workers and now starts 12 (241 segments per second instead of 193), and under 4.3 GiB the `fp16` model starts 7 instead of 2 (224 instead of 88). With `onnx` the limit of 8 GiB starts 11 workers instead of 5 at the same 74 segments per second, in about 6 GiB instead of 3. A producer is planned with two ring slots instead of one and a half, as measured on Linux, and an `onnx` worker with 15 MiB instead of 12 for every row it has in the model at once, on a GPU too ([#208](https://github.com/birdnet-team/birdnet/pull/208)).
- `to_structured_array(..)` of an acoustic file result holds one string per file and per species, where every row had its own copy of the path and of the species name: with 2 million detections the array takes 55 MiB where it took 479 MiB, and building it 196 MiB at most where it took 735 MiB. `to_dataframe(..)` is built from that array and needs less memory while it is built; the finished table is smaller with pandas 2 only, since pandas 3 stores the text of every row again ([#211](https://github.com/birdnet-team/birdnet/pull/211)).
- With `on_file_complete` the calling process built an array as long as the list of files for every batch of results it received, which took 1.4 ms a batch with 500,000 files and 0.04 to 0.08 ms with 65,536. It now counts the segments of a batch in place, in a few microseconds whatever the number of files ([#211](https://github.com/birdnet-team/birdnet/pull/211)).
- A `pt` worker on the CPU runs the rows of a batch one at a time, or with several threads one on each thread, as the `tf` and `onnx` backends do, and acoustic 3.0 models, custom ones included, are frozen when they load (0.2 s, scores move by up to 9e-6; one that cannot be frozen runs as exported): a call held the activations of every row of its batch, the exported model moved almost twice the memory per segment, and on a Mac with Apple silicon a call of 16 rows or more took a convolution path of PyTorch on which a session with `batch_size=16` did not finish within an hour. On a 12-core Linux desktop the default worker count now runs 43 to 44 segments per second at any `batch_size` instead of 31 to 35, with about 730 MiB per worker instead of up to 3.1 GiB, and is planned with these rows, so under a limit of 8 GiB at `batch_size=16` it starts 9 workers that finish where it started 7, one of which was killed; on an M1 the default worker count runs 14 to 29 % faster where a run finished before (one worker up to 57 %), and on a 12-core Windows laptop about as fast as before ([#210](https://github.com/birdnet-team/birdnet/pull/210)).

### Bugfixes

- On a Mac `device="GPU"` failed with advice for another system where nothing runs on its GPU: a CUDA-capable GPU for the `pt` backend, `birdnet[and-cuda]` for `pb`, an ONNX Runtime build with GPU support for `onnx`. These errors now say what does run on a Mac's GPU and name `device='CPU'` ([#101](https://github.com/birdnet-team/birdnet/issues/101), [#193](https://github.com/birdnet-team/birdnet/pull/193)).
- `birdnet-benchmark --show-stats no` and `--show-stats minimal` failed with a `ValueError` once the model had loaded, because the command always reads the run's statistics, which the library provides only for `progress` and `benchmark`. The two choices are removed, so the command refuses them before anything loads ([#203](https://github.com/birdnet-team/birdnet/pull/203)).
- `birdnet-benchmark --help` said that `-d/--devices` assigns devices to the producers and that `--half-precision` runs inference in float16, while the devices go to the workers and `--half-precision` stores the scores as float16 after inference. The help now says so, lists the accepted values of `-m`, `-b`, `--tf-library` and `--precision`, says that `-c` is a logit with `--use-perch` and that `-k` counts classes, not species, and says what `--prefetch-ratio` and `--speed` change ([#203](https://github.com/birdnet-team/birdnet/pull/203)).
- `birdnet-benchmark` wrote the median of the last memory samples where its statistics files promise the maximum (`memory_usage_max_MiB` in `benchmark_stats.json`, `Program: … (total max)` in `benchmark_stats.txt`), and recorded the global start method of its own process as `software.start_method`, which can differ from the session's: on Linux it reads `fork` (`forkserver` from Python 3.14) for a session that used `spawn`. Both now hold what they name; the JSON file also gets an `output` section with the result's size in memory and the number of inputs that could not be read, and the text file the line breaks it lacked before `Worker performance:` and at its end ([#203](https://github.com/birdnet-team/birdnet/pull/203)).
- A `birdnet-benchmark` run in which no input could be read printed `W: loading model...` in its last status line, although no model was loading, and ended with an `AssertionError` without a message after birdnet's summary. The status line now says `W: no batch analyzed`, and the command ends with exit code 1 and one line on standard error that names the likely cause and says that no statistics were written ([#203](https://github.com/birdnet-team/birdnet/pull/203)).
- An AIFF recording with the suffix `.aif` was refused with `is not a supported audio format` and left out when a folder was given, although libsndfile reads it like `.aiff`: the suffix was missing from the list of formats ([#187](https://github.com/birdnet-team/birdnet/pull/187)).
- A `segment_size_s` of 0 or less passed to an acoustic 3.0 model failed with an `AssertionError` without a message. It now raises a `ValueError`, and a value that is not a number a `TypeError` that names the parameter ([#201](https://github.com/birdnet-team/birdnet/pull/201)).
- The README's swap to `onnxruntime-gpu` broke an install that already had it: both builds share one folder, so `pip uninstall onnxruntime` deleted files of the GPU build too. The docs now remove both first, and the `onnx` backend prints the repair command for such an install ([#188](https://github.com/birdnet-team/birdnet/issues/188), [#189](https://github.com/birdnet-team/birdnet/pull/189)).
- The progress bar of `to_csv(..)` and the last line `to_parquet(..)` prints on an acoustic result gave sizes in MiB (1,048,576 bytes) labeled `MB`; they are now labeled `MiB` ([#202](https://github.com/birdnet-team/birdnet/pull/202)).
- The `ValueError` raised when `bandpass_fmin` or `bandpass_fmax` is `None` misspelled "frequency" as "frequence" ([#202](https://github.com/birdnet-team/birdnet/pull/202)).
- `birdnet.load("geo", "3.0", "tf")` on a TensorFlow other than 2.18 or 2.19 named that requirement and the `pb` backend only, although those two versions have no wheels for Python 3.13 and newer or for Intel Macs; without TensorFlow the error advised `pip install birdnet[tf]`, which installs a version the backend then refuses. Both errors now say where the required TensorFlow cannot be installed and name the `pb`, `onnx` and `pt` backends ([#191](https://github.com/birdnet-team/birdnet/pull/191)).
- A geo model on the `tf` backend with a `device` other than `"CPU"` failed with an `AssertionError` without a message when the model loaded; `predict(..)` and `predict_session(..)` now reject it at once with the `ValueError` the acoustic sessions raise, which names the device and the backend ([#199](https://github.com/birdnet-team/birdnet/pull/199)).
- On an Intel Mac with Python 3.13 `pip install birdnet[tf]` could not be resolved: the extra required TensorFlow 2.16 there, which has no wheels for Python 3.13. The extra now installs no TensorFlow there, as on Python 3.15, and the TensorFlow backends raise the error that names the Python versions with wheels ([#191](https://github.com/birdnet-team/birdnet/pull/191)).
- `GeoPredictionResult.to_csv(..)` wrote every label as it is, so a label with a comma split its row into more fields than the header names: 25 labels of the 2.4 `pl`, `ru` and `th` files and 20 of the 3.0 files contain one. Such a label is now enclosed in double quotes, as Python's `csv` module writes it, and every other row is written byte for byte as before ([#200](https://github.com/birdnet-team/birdnet/pull/200)).
- A slowed-down run stopped with `ValueError: zip() argument 2 is longer than argument 1` for some speeds and sample rates, 1/7 at 48 kHz among them: the cuts in the file were stepped by a hop rounded to whole samples, which could add up to one segment more than the run reports. Each cut is now placed at its segment's reported start time ([#192](https://github.com/birdnet-team/birdnet/issues/192), [#195](https://github.com/birdnet-team/birdnet/pull/195)).
- File lengths up to 2048 s were stored as float16, which rounds them to 0.5 s from 512 s on and to 1 s from 1024 s on, so `input_durations` was off and the last segment's end time clipped, down to a segment of length zero (`(600., 600.)` for a 600.2 s file). They are now stored as float32 at least ([#192](https://github.com/birdnet-team/birdnet/issues/192), [#195](https://github.com/birdnet-team/birdnet/pull/195)).
- An overlap that is no whole number of samples at a file's sample rate, such as 1.5 s or 2.9 s at 11025 Hz, was stepped in whole samples, so the cuts ran away from their reported times (109 ms and 1.63 s after an hour) and a file ended with more or fewer segments than the run announced: a last row of length zero (`(60., 60.)` for a 60 s file), a cancelled run where `max_audio_duration_min` left the extra segment no room, or 16 empty segments at the end of that hour at 2.9 s; with an overlap such as 2.7 s a file that is a whole number of hops long was announced a segment too many at any sample rate, which left an empty segment in the result and a progress that closed at 99.5 %. Each cut now starts at the sample nearest to its reported time, and the announced count is the number of cuts ([#209](https://github.com/birdnet-team/birdnet/pull/209)).
- Calling `run(..)` or `run_arrays(..)` of an acoustic or geo session outside its `with` block, or entering a session that is already open, failed with an `AssertionError` without a message; under `python -O` the first failed with an `AttributeError` and the second started a second set of processes over the first. Both now raise a `RuntimeError` that says how to use the session ([#198](https://github.com/birdnet-team/birdnet/pull/198)).
- A run could, rarely, return a result with segments missing and no error: a worker whose one-second wait for audio ran out just as the last producer published its final batch and finished left without reading that batch, and unless another worker was still waiting at that moment, nobody read it. The worker now reads that batch before it leaves, and a run whose results still come back short fails with an error that gives the number of segments sent and the number of results received ([#190](https://github.com/birdnet-team/birdnet/pull/190)).
- With `n_workers` not given, a half-precision (`fp16`) model was planned from the size of its file, half that of the `fp32` one, while its workers hold more than the `fp32` ones (2.4 on TFLite 396 MiB where 280 were planned, 3.0 on ONNX 573 where 344), so a run short of memory started more workers than fit and lost one to the out-of-memory killer, at the default `batch_size` already. On Windows the same held for TensorFlow's interpreter, which keeps the model file in memory a second time (900 MiB per 3.0 worker where 644 were planned). Both are planned as measured now ([#184](https://github.com/birdnet-team/birdnet/pull/184)).
- A species list file or a `load_custom(..)` labels file saved as UTF-8 with a byte order mark, as Excel and Windows PowerShell 5.1 write it, had the mark read into its first label: as a `custom_species_list` it failed with `species '…' is not available in the model`, the mark invisible in the message, and a custom classifier's first label carried it into every result. The mark is now skipped ([#212](https://github.com/birdnet-team/birdnet/pull/212)).

## [1.6.0] - 2026-11-24

### Changed

- The `tf` backend runs the acoustic `fp32` models, the 2.4 `fp16` model and custom classifiers on the interpreter's XNNPACK delegate wherever a session reads graph outputs only, which is every prediction and the 3.0 embeddings: with 12 workers on 12 cores the 3.0 model analyses 2.1 (TensorFlow) to 3.1 (LiteRT) times as much audio per second, a custom classifier trained on 3.0 1.8 to 3.7 times as much, the 2.4 model 7 % to 32 % more. Scores move by float noise (up to 0.00006 on a 2.4 logit, 0.00002 on a 3.0 score) and each worker holds XNNPACK's copy of the weights, about 60 MiB more for 2.4 and 300 MiB more for 3.0; 2.4 embeddings, the 2.4 `int8` model and the 3.0 `fp16` files keep the builtin kernels ([#181](https://github.com/birdnet-team/birdnet/pull/181)).
- On a CPU a `batch_size` above 1 no longer slows a run down: the acoustic `tf` backends, and the `onnx` backend with one thread per worker, run the rows of a batch one by one, because a batch gains nothing on one thread and its larger activations fall out of the caches the workers share. With 12 workers on 12 cores `batch_size=16` had taken the 3.0 ONNX model from 72 segments per second to 46 and the 2.4 TFLite model from 236 to 168 ([#181](https://github.com/birdnet-team/birdnet/pull/181)).
- `onnxruntime` 1.18.0 is the minimum, up from 1.16.0: the 3.0 models are ONNX files of IR version 10, which 1.16 and 1.17 refuse to load (`Unsupported model IR version: 10, max supported IR version: 9`), so the old minimum allowed installs on which the `onnx` backend could not run at all ([#176](https://github.com/birdnet-team/birdnet/pull/176)).

### Bugfixes

- With ai-edge-litert 2.0.3 every pipeline process wrote two lines of native start-up output to stderr as it imported the interpreter (`WARNING: All log messages before absl::InitializeLog() is called are written to STDERR` and `oneDNN custom operations are on. ..`), on a CPU where those optimizations are on by default (VNNI, AVX-512 BF16, AMX). They are hidden like TensorFlow's own; `BIRDNET_TF_VERBOSE=1` shows them ([#181](https://github.com/birdnet-team/birdnet/pull/181)).
- On a GPU the `onnx` backend lost about 1.25 s (acoustic 3.0, RTX 3080 Ti) at every batch shorter than the one before and again at the next full one, because the CUDA provider sets its convolutions up anew whenever the input shape changes; a run ends with one short batch per producer, so every run lost 2 to 2.5 s. A short batch is now filled up to the size of the largest one before it with copies of its last segment, and the padding rows are dropped ([#180](https://github.com/birdnet-team/birdnet/pull/180)).
- A session accepted any `device` and failed late: a name other than `CPU` or `GPU` (`"gpu"`, `"cuda"`) and a GPU for the `tf` backend each ended in a worker's `AssertionError` without a message, a device list shorter than `n_workers` in `IndexError: list index out of range`. All are now rejected with a `ValueError` when the session is created, as is a list longer than `n_workers`, whose extra entries were ignored; with `n_workers=None` a device list starts one worker for each entry ([#180](https://github.com/birdnet-team/birdnet/pull/180)).
- The `pb` backend on `device="GPU"` failed with an `AssertionError` without a message when TensorFlow lists no GPU, as it does when it cannot load its CUDA libraries; it now raises the `ValueError` that names the GPU install (`No GPU found! ..`), which that assertion had made unreachable ([#180](https://github.com/birdnet-team/birdnet/pull/180)).
- `birdnet-benchmark --use-perch` loaded the Perch model and exited without running it. The command now runs it, and takes `--model-version 3.0` with the `onnx` and `pt` backends, which it rejected with an `AssertionError` ([#180](https://github.com/birdnet-team/birdnet/pull/180)).
- The geo 3.0 `pb` model failed on a GPU with TensorFlow's `NotFoundError: No registered '_MklLayerNorm' OpKernel for 'GPU' devices` wherever TensorFlow's oneDNN optimizations are on, under Linux its default on CPUs with VNNI, AVX-512 BF16 or AMX: they rewrite the model's layer normalization into an operation that runs on the CPU only. The model still cannot run there, but the error is now a `RuntimeError` that names the two ways out, `device="CPU"` or `TF_ENABLE_ONEDNN_OPTS=0` set before TensorFlow is imported, and the README and the documentation say so ([#167](https://github.com/birdnet-team/birdnet/issues/167), [#174](https://github.com/birdnet-team/birdnet/pull/174)).
- The `onnx` backend ran `device="GPU"` on the CPU without an error wherever ONNX Runtime lists a GPU provider but cannot create it, such as an `onnxruntime-gpu` build that does not find the CUDA and cuDNN versions it was built for, or a GPU index that does not exist: ONNX Runtime then builds the session on the CPU. Such a request now raises a `ValueError` (inside the session's `RuntimeError` for the acoustic models) that names the ONNX Runtime version, both providers, what to check, and `device='CPU'` as the way out, and the README and the documentation say which CUDA version an `onnxruntime-gpu` release needs ([#175](https://github.com/birdnet-team/birdnet/pull/175)).
- On Windows a TFLite file below a folder whose name is not ASCII failed with `Failed to load model '..'. Ensure it is a valid TFLite model.`, because the interpreters of TensorFlow and LiteRT cannot open such a path: that hit the `tf` backends and a custom TFLite classifier of a user whose profile folder carries an umlaut, an accent or a non-Latin name, since the app data directory lies below it. Such a file is now read by birdnet and passed to the interpreter as bytes ([#178](https://github.com/birdnet-team/birdnet/pull/178)).
- A pipeline process killed in the middle of checking or setting the cancel, end or a finish signal could hang the session for good, without naming the dead process: the signals were `multiprocessing.Event`s, whose every operation runs under a lock that no process owns, and a child whose parent had died waiting on its finish signal blocked in setting it. The signals are now flags in shared memory, with a semaphore beside each finish signal for the parent's wait, so a killed process leaves nothing held and the parent reports the dead child as for any other kill ([#179](https://github.com/birdnet-team/birdnet/pull/179)).

## [1.5.1] - 2026-11-19

### Changed

- The acoustic 3.0 model files are those of its release 3.0.1, which replaces the first release with the same weights, classes and labels: every file was exported again, and the `onnx` and `pb` files no longer return NaN for a segment of digital silence. On the example recording scores move by about 0.0001 at most, and by up to 0.02 for the `fp16` `onnx` file, now mixed precision; the new files are downloaded on first use while those of the first release stay in the app data directory until deleted by hand ([#171](https://github.com/birdnet-team/birdnet/pull/171)).

### Bugfixes

- The acoustic 3.0 labels of `pt_pt`, `es_ec`, `es_es`, `es_mx` and `zh` showed the English name wherever the model's label file leaves the regional column empty, although it names the class in the base language: 6,401 of the 11,725 classes for `pt_pt`. These languages now read the base language's column (`pt`, `es`, the file's second Chinese column) before the English name; the label files are regenerated on first use, and species lists or per-species thresholds written with the old labels of these languages no longer match ([#165](https://github.com/birdnet-team/birdnet/issues/165), [#172](https://github.com/birdnet-team/birdnet/pull/172)).
- A script that calls birdnet outside of `if __name__ == "__main__":` runs birdnet again in every pipeline process, which imports the script; on macOS and on Linux with Python 3.13 that ended in `Pipeline process '..-Producer-0' exited unexpectedly with exit code 1` and the advice to lower the memory use, and the README examples had no such guard. The error now names the guard, a process that cannot start others says so before it sets anything up, and the examples carry the guard ([#109](https://github.com/birdnet-team/birdnet/issues/109), [#172](https://github.com/birdnet-team/birdnet/pull/172)).
- The acoustic 3.0 `tf` backend failed on ai-edge-litert 2.2.0 and later, which a fresh install gets, with `MirrorPad paddings must be no greater than the input dimension size` from a pipeline process: the interpreter was allocated at load, at the one sample the file stores in place of its open input length. A file with an open input length is now allocated with its first batch, after the resize, and `inspect_custom_tflite(..)` and the validity check of `load_custom(..)` resize it before they allocate it ([#110](https://github.com/birdnet-team/birdnet/issues/110), [#172](https://github.com/birdnet-team/birdnet/pull/172)).

## [1.5.0] - 2026-11-19

### Added

- `BIRDNET_OFFLINE=1` makes `birdnet` refuse every download: a model, label file or taxonomy that is not cached raises a `ValueError` naming its URL instead of being fetched, without retrying, for machines without internet access and for test or CI runs that must fail fast on a missing model ([#156](https://github.com/birdnet-team/birdnet/pull/156)).

### Changed

- **Breaking:** the acoustic 3.0 model is the final release and no longer `preview3.1`. It has 11,725 classes (11,709 species and 16 sound classes such as engine, siren and music) where the preview had 11,560, in another order and with updated names, so class indices, labels, scores and embeddings all differ: results, species lists and stored embeddings made with the preview do not carry over. The new files are downloaded on first use (0.35 GB per `fp32` backend, 0.17 GB for `fp16`) while the preview's files stay in the app data directory until deleted by hand, and the model is now licensed under Apache 2.0. Every file of the release is cached under a name carrying its checksum, the `pb` SavedModel now included, so installs of different birdnet versions can share one app data directory without replacing each other's model. Its label names in every language come from the model's own label file instead of the taxonomy shared with the geo model, so the two 3.0 models can name the same species differently: 124 of the 10,874 species they share by scientific name differ in their English name, and 42 more birds differ in their scientific name (the Eurasian Wren is `Nannus troglodytes` in the acoustic and `Troglodytes troglodytes` in the geo model). Match their labels by scientific name first and by English name for the rest ([#162](https://github.com/birdnet-team/birdnet/pull/162), [#169](https://github.com/birdnet-team/birdnet/pull/169), [#170](https://github.com/birdnet-team/birdnet/pull/170)).

### Bugfixes

- A session's worker, producer and performance tracker processes outlived a calling process that was killed or crashed (`kill -9`, the OOM killer, a segmentation fault, `os._exit`, a test runner's hang timeout) and waited forever for a signal it would never send, each keeping its loaded model, a GPU worker its device memory, and the session's shared memory with them; a pipeline process now exits within about a second of its parent's death, also when the caller has forked other processes that live on (with `spawn` and `fork`; `forkserver` children then still wait). A producer caught in the middle of receiving a large array from `run_arrays(..)` is the other case that still waits ([#157](https://github.com/birdnet-team/birdnet/pull/157)).
- `predict_arrays(..)`, `encode_arrays(..)` and `run_arrays(..)` accepted an empty list or iterable of arrays and failed later with an internal error (`max_n_files must be >= 1` from the model methods, `max() iterable argument is empty` from a session that had already started its processes); the input validation now rejects empty input with `No audio arrays were found in the provided input data.`, as file input already does ([#153](https://github.com/birdnet-team/birdnet/pull/153)).
- Two sessions alive at the same time could be given the same shared memory names: any two on one machine about once in a million pairs, because the names carried only 20 bits of the session ID, and on Windows before Python 3.13 always when one thread created both within a step of the wall clock (up to 15.6 ms). On Windows the second session failed to start with a `FileExistsError` (`bn_file_idx_...`); on Linux and macOS it took over the first one's shared memory, and either session could fail or return the other's results. The names now carry 64 bits, session IDs a per-process counter, and a session no longer removes shared memory it did not create ([#163](https://github.com/birdnet-team/birdnet/pull/163)).
- Two sessions created with `show_stats="benchmark"` within the same second could be given the same output folder, about once in a million pairs, because its name carried only 20 bits of the session ID; the second session's log and run outputs then replaced the first's. The folder name now carries 64 bits ([#166](https://github.com/birdnet-team/birdnet/pull/166)).

## [1.4.0] - 2026-10-30

### Added

- `AcousticModelV3_0`, `GeoModelV3_0`, `AcousticSessionBase` and the vocabulary of `load(..)` are importable from `birdnet`: the `Literal` types (`ACOUSTIC_MODEL_VERSIONS`, `MODEL_LANGUAGES`, `MODEL_PRECISIONS`, ...), the `VALID_*` lists (typed, and `VALID_MODEL_LANGUAGES` without its duplicates) and the defaults `MODEL_PRECISION_FP32`, `MODEL_LANGUAGE_EN_US` and `LIBRARY_TF_DEFAULT`, so typed callers no longer need `birdnet.globals` ([#123](https://github.com/birdnet-team/birdnet/pull/123)).
- `CustomTFLiteInfo`, which `inspect_custom_tflite(..)` returns, reports `input_samples`: the input length a classifier file fixes (96,000 samples for a 3.0 export, 144,000 for 2.4), or `None` when it takes any length, as the official 3.0 TFLite release does. An inspection result no longer compares equal to a `CustomTFLiteInfo` built without it ([#129](https://github.com/birdnet-team/birdnet/pull/129)).
- `get_n_classes()` on `AcousticModelV2_4`, `AcousticModelV3_0`, `AcousticModelPerchV2`, `GeoModelV2_4` and `GeoModelV3_0` returns the number of classes the official model outputs (6,522, 11,560, 14,795, 6,522 and 14,082; species and non-species classes alike) without downloading or loading it, so a caller can describe the models before choosing one. The append/replace detection of `inspect_custom_tflite(..)` reads the same values, and the models page lists what is known about a model before its download ([#143](https://github.com/birdnet-team/birdnet/pull/143)).
- Python 3.15 support, limited to the `pt` backend (`birdnet[pt]`, the acoustic 3.0 and geo 3.0 models) because ONNX Runtime, LiteRT and TensorFlow publish no wheels for it. The base install no longer requires ONNX Runtime there, so `pip install birdnet` on 3.15 installs the current release instead of falling back to 1.0.0 ([#144](https://github.com/birdnet-team/birdnet/pull/144)).

### Changed

- `n_workers=None` no longer always starts one worker per physical CPU core: every worker holds its own copy of the runtime and the model, so on a machine or container whose memory would not hold that many (a 32-core container under an 8 GB cgroup limit, say) the workers were killed mid-run. The default is now the largest count whose estimated peak fits the memory available to the process, cgroup limit included, after a reserve for the calling process and each producer, never more than the core count; the choice and its estimate are logged at INFO, and an explicit `n_workers` is taken as given ([#146](https://github.com/birdnet-team/birdnet/pull/146), [#148](https://github.com/birdnet-team/birdnet/pull/148)).
- `birdnet.utils.helper` is split into topic modules under `birdnet.utils`: `audio_files`, `csv_format`, `downloads`, `dsp`, `dtypes`, `filesystem`, `segments` and `species_lists`; its public names stay importable from `birdnet.utils.helper`, except the internal pipeline helpers `assert_queue_is_empty` and `itertools_batched` ([#140](https://github.com/birdnet-team/birdnet/pull/140)).

### Bugfixes

- With a `progress_callback`, a run whose performance tracker process died just after it had finished (killed by the OOM killer on its way out, say) waited forever for the tracker's last progress update instead of returning; such a run now fails with the usual "exited unexpectedly" error naming the tracker once that update is 30 s overdue. A progress callback that raised a `BaseException` other than an `Exception` (such as `SystemExit`) hung the run the same way; such a run now fails at once, with an error naming that exception ([#149](https://github.com/birdnet-team/birdnet/pull/149)).
- With a `progress_callback`, updates reached it late and irregularly: each arrived about a second after the performance tracker sent it, some were merged away, and their figures were about a second older still, which made the speed look too low and the remaining time too long. Each update now carries the counts collected as it is sent and reaches the callback as it arrives, about once a second, and `run(..)` returns about a second sooner ([#149](https://github.com/birdnet-team/birdnet/pull/149)).
- On Windows, a pipeline process that failed because the page file was too small for the run (`WinError 1455`, which a numpy, scipy or runtime import reports as a failed DLL load with the same text) ended the run without saying what to do about it; the error now suggests enlarging the page file, letting Windows manage its size or lowering `n_workers` ([#148](https://github.com/birdnet-team/birdnet/pull/148)).
- With `show_stats="progress"` or `"benchmark"`, a performance tracker process killed from the outside during a run (by the OOM killer, say) hung the calling process at the end of that run instead of failing it; such a run now ends with the usual error naming the dead process ([#146](https://github.com/birdnet-team/birdnet/pull/146)).
- An exception raised by the model inside a worker process was printed to stdout and logged at DEBUG only, and the caller got a bare "Analysis was cancelled"; the `RuntimeError` now names the worker and carries the exception's type and message, and the traceback is in the session log at the default logging level. A producer's or performance tracker's own exception reaches the caller the same way ([#146](https://github.com/birdnet-team/birdnet/pull/146)).
- Leaving a session waited without limit for a worker that never finished loading its model, and a cancelled run's teardown was a chain of separate timeouts adding up to more than two minutes; teardown now completes within one 30 s budget, terminating a child that has not exited with 5 s of it left ([#146](https://github.com/birdnet-team/birdnet/pull/146)).
- A worker, producer or performance tracker leaving a cancelled run could lose the last log records it had written, at DEBUG its own error record among them, and could leave the session log's writer blocked for 30 s; a child now gives its records up to 2 s to leave before it exits ([#146](https://github.com/birdnet-team/birdnet/pull/146)).
- An official model whose label file did not match its output failed late and without a cause. The 2.4 Polish label file (`lang="pl"`) repeats one line where the English file names Lichmera limbata, so it served 6,521 names for 6,522 outputs: `predict(..)` ended with "Analysis was cancelled" and a geo prediction with a bare `AssertionError`, while `encode(..)` worked; a Perch V2 label file of another length only tripped an `assert`. Every official label file is now checked when it is read: a file with another number of lines is refused by `load(..)` and `load_perch_v2(..)` with a `RuntimeError` naming the file and both counts, and a repeated line is replaced by the English label at that position with a warning, so the Polish 2.4 labels now load and predict, with Lichmera limbata named in English ([#143](https://github.com/birdnet-team/birdnet/pull/143)).
- The README understated the geo 3.0 model (12,000+ classes; it has 14,082) and called the acoustic class counts species counts, although they include classes such as Dog and Noise ([#143](https://github.com/birdnet-team/birdnet/pull/143)).
- The type stub had no overload for the documented `load("acoustic", "3.0", "tf")` and `load("acoustic", "3.0", "pb")` calls and rejected `precision="fp16"` for the acoustic 3.0 `onnx` backend, so type checkers reported false errors and inferred `Any`; it is now in sync with the loader, which also means `library="litert"` for the geo 3.0 `tf` backend, always refused at runtime, is now a type error, and `load_custom(.., "auto", "tf", ..)` accepts every precision a detected 2.4 classifier takes ([#123](https://github.com/birdnet-team/birdnet/pull/123)).
- The quick-start example imported `AudioDataset`, a name that does not exist in the package, and raised `ImportError` when copied; the same page now lists `pt` among the geo 3.0 backends, and the setup page names the full 3.11-3.14 test matrix ([#123](https://github.com/birdnet-team/birdnet/pull/123), from [#108](https://github.com/birdnet-team/birdnet/pull/108)).
- Each acoustic session left its log handlers attached to loggers that live as long as the process, one of them holding the session's closed logging queue, so a long-running process accumulated them with every session, and entering the same session object a second time hit the stale handlers and lost its log; leaving a session now detaches them ([#125](https://github.com/birdnet-team/birdnet/pull/125)).
- The app data directory was resolved once, when `birdnet` was imported, so `BIRDNET_APP_DATA` set after the import was ignored and models, labels and the taxonomy still went to the old location; it is now resolved whenever a path is needed, and importing the package no longer creates the directory ([#125](https://github.com/birdnet-team/birdnet/pull/125)).
- The acoustic `to_csv(..)` wrote a start or end time whose seconds round up to a whole minute as `60.00` seconds of the previous minute (59.996 s became `00:00:60.00`), and left a double quote inside an input path or species name unescaped, which broke the row for CSV readers; such times now carry into the next minute (`00:01:00.00`) and quotes are doubled as RFC 4180 requires ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- The geo 3.0 `tf` backend's TensorFlow 2.18/2.19 check let versions such as 2.180 through and ran only when the model was first used, after the model download and label generation; `load(..)` and `load_custom(..)` now raise a `RuntimeError` for an unsupported TensorFlow before anything is downloaded, which for `load_custom(..)` with `check_validity=True` replaces the `ValueError` its model check raised ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- An acoustic encoding session accepted a non-numeric `speed`, which surfaced only at `run(..)` as "Analysis was cancelled", a `speed` outside [0.01, 100], which it used as given, and a `progress_callback` without `show_stats="progress"` or `"benchmark"`, which was then never called; all three are now rejected when the session is created, as prediction sessions already did. A prediction session likewise rejects a `default_confidence_threshold` that is not a number, including a numeric string such as `"0.5"` that used to be converted silently ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- When `load_custom(..)` could not open a model, the check subprocess also printed `Error loading model: ..` to stderr, the raised `ValueError` was not chained to the original error, and a crashed check reported only `Failed to load model.`; the error is now raised once, chained, with the underlying message (and its type when it is not a builtin exception), and `inspect_custom_tflite(..)` no longer prints its error before raising it ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- A run that failed in the calling process, for example because an `on_file_complete` or progress callback raised or an input had more segments than supported, ended with only "Analysis was cancelled. Please check the logs"; that error now starts with the original exception's type and message and chains it as the cause. Failures inside the pipeline's child processes still point to the log ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- Numeric parameters rejected NumPy scalars other than `np.float64` with a `TypeError`, for example an `np.float32` value in `custom_confidence_thresholds` or an `np.int64` week taken from `np.arange`; the acoustic `speed`, `overlap_duration_s`, `max_audio_duration_min`, `sigmoid_sensitivity` and custom confidence thresholds and the geo `latitude`, `longitude` and `week` now accept them ([#126](https://github.com/birdnet-team/birdnet/pull/126)).
- The acoustic 3.0 `pb` backend and the custom 3.0 classifier exports (TFLite and Raven) take only 3.0 s segments, but accepted any `segment_size_s` and then failed mid-run with only "Analysis was cancelled", pointing to a log without the cause; a session now raises a `ValueError` for another length when it is created. A custom TFLite export is recognized when `load_custom(..)` inspects it, which it does unless `check_validity=False` is passed with an explicit version ([#129](https://github.com/birdnet-team/birdnet/pull/129)).
- A `segment_size_s` that is not a whole number of seconds, such as 2.5, failed every acoustic 3.0 run with "Analysis was cancelled", because segments were padded to the whole seconds only; such lengths now run on the exports that take other lengths, and the model's input width is rounded instead of truncated, so 2.01 s at 32 kHz is 64,320 samples, not 64,319 ([#129](https://github.com/birdnet-team/birdnet/pull/129)).
- `sigmoid_sensitivity=None` raised a `TypeError` whenever `apply_sigmoid=True`, so Perch V2's `predict(.., apply_sigmoid=True)` failed unless a sensitivity was passed as well, its default being `None`; `None` now means the plain sigmoid (sensitivity 1.0) for every acoustic model ([#129](https://github.com/birdnet-team/birdnet/pull/129)).
- Two processes downloading the same zip-packaged model at once (a `pb` model, Perch V2, the 2.4 geo `tf` model, or two precisions of the 2.4 acoustic `tf` model, whose labels share one directory) each wiped the other's freshly extracted files, and one of them then failed its availability check; a download now holds a lock while it runs, a second process waits for it and reuses its result, and a 2.4 acoustic `tf` precision that is already usable keeps its labels while a sibling downloads. The wait fails only after five minutes without a sign of life from the downloading process. Extraction also no longer prints "Extracting..." and "Extracted." to stdout ([#130](https://github.com/birdnet-team/birdnet/pull/130)).
- `to_parquet(..)` on an acoustic prediction result without a single detection, for example a file with nothing above the confidence threshold, or on a file encoding result without a single embedding, raised `ArrowInvalid: NullType Arrow field must be nullable`, because the empty `species_name` and file `input` columns were left untyped, which also kept the `to_arrow_table()` of such a result from being concatenated with a non-empty one; they are now typed as strings, so the Parquet file and the Arrow table have the schema a non-empty result has ([#136](https://github.com/birdnet-team/birdnet/pull/136)).
- The errors for a missing ONNX Runtime, PyTorch, LiteRT or TensorFlow advised installing it even where it publishes no wheels for the interpreter or platform (LiteRT on macOS x86_64, ONNX Runtime and PyTorch there on newer Pythons), so the suggested `pip install` failed. They now say the runtime had no wheels there when the release was made and name what works instead: another backend or a supported Python version ([#144](https://github.com/birdnet-team/birdnet/pull/144)).
- A session reused after one of its idle worker, producer or performance tracker processes had been killed (for example by the OOM killer between two runs) hung forever when the next `run(..)` started it, because waking a process that died inside `multiprocessing.Event.wait()` never returns; the start signals are now semaphores, so the run starts and fails with the usual "exited unexpectedly" diagnosis ([#147](https://github.com/birdnet-team/birdnet/pull/147)).
- On Linux and macOS, a worker, producer or performance tracker process killed while it was writing to the session log left that log's write lock held, so the other processes could not finish their own exit and the parent's log writer blocked on the half-written record; leaving the session then took the whole 30 s teardown budget. The log writer read the log queue once a second, which at DEBUG kept the pipe behind it full and the processes blocked in log writes most of the time, so such a kill was likely rather than rare. The writer now reads continuously, each process bounds the wait for its last log records at exit, and a blocked writer is given up after 5 s ([#147](https://github.com/birdnet-team/birdnet/pull/147)).
- Every worker, producer and performance tracker process loaded numpy's OpenBLAS, and a producer that filters or resamples also scipy's, with one thread per logical core, and on Windows each such copy committed about 32 MiB per thread that the process never used, so on a machine with a fixed, small page file the default `n_workers` could start more processes than the commit limit holds and fail with `WinError 1455`. Processes birdnet starts with `spawn`, its default start method, now get `OPENBLAS_NUM_THREADS=1` unless it is already set, which cuts each one's commit by 420-840 MiB on 14 logical cores and leaves the calling process as it is ([#150](https://github.com/birdnet-team/birdnet/pull/150)).

### Performance

- `to_arrow_table()` and `to_parquet(..)` of encoding results built the embedding column from one Python float per value; it is now built from the NumPy buffer, so 20,000 embeddings of 1,024 values convert in about 0.1 s instead of 1.5 s ([#124](https://github.com/birdnet-team/birdnet/pull/124)).
- A geo session rebuilt the species-name and species-id arrays (14,082 entries for V3.0) on every `run(..)`, about half the time of a single-week call with the `onnx` backend; the session now builds them once and hands every result the same read-only arrays ([#124](https://github.com/birdnet-team/birdnet/pull/124)).
- `to_csv(..)` formatted every embedding value as a NumPy scalar and advanced the progress bar once per row; values are now formatted as Python floats and the bar advances once per written block, which makes the CSV export of encoding results about 1.7× faster with identical output ([#124](https://github.com/birdnet-team/birdnet/pull/124)).
- The producer stacked each batch of audio segments into a temporary array before copying it into shared memory; it now stacks straight into the ring slot, which cuts writing a batch of 32 segments from about 6.5 ms to 2.2 ms ([#124](https://github.com/birdnet-team/birdnet/pull/124)).
- Leaving an acoustic session waited up to a second for its idle worker and producer processes, which only looked for the end of the session when their one-second poll expired; they are now released at once, which takes about one second off every `predict(..)`, `encode(..)` and session exit ([#147](https://github.com/birdnet-team/birdnet/pull/147)).

## [1.3.1] - 2026-10-18

### Bugfixes

- CPU inference with the `onnx`, `pt` and `pb` backends started one intra-op thread per physical core in every worker, and `n_workers` defaults to the number of physical cores, so an 8-core machine ran 64 busy threads. Each CPU worker now gets its share of the cores, which makes a default 3.0 `onnx` session about 8× faster on an 8-core Linux machine and 5–10× faster on a 10-core Windows laptop; detections are unchanged and scores move by at most 1.5e-6 ([#120](https://github.com/birdnet-team/birdnet/pull/120)).
- Loading a second result from `.npz` (`AcousticFilePredictionResult.load(..)` and the other result classes) silently replaced the arrays of every result loaded earlier in the same process, because the loader stored them on the class instead of the instance; each loaded result now owns its data ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- `GeoPredictionResult.latitude` and `.longitude` truncated the coordinates to integers, so `predict(42.5, -76.45, week=4)` reported 42 and -76; they are now floats ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- `encode_arrays(..)` with `show_stats` set raised a `TypeError` after inference had finished, while the summary tried to list the file formats of in-memory inputs that have none ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- `encode(..)` and `encode_arrays(..)` with `show_stats="benchmark"` raised a `TypeError` while writing the benchmark summary, which lacked the start method the prediction summary records ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- The geo models ignored `half_precision=True` and returned float32 scores as with `False`; the session now applies the cast as the acoustic workers do ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- An input with more segments than the pipeline's segment index can address (its capacity is `max_audio_duration_min`, when set, rounded up to the index dtype) was reported by the producer as valid with zero segments, which could reach `on_file_complete` as an empty result before the run was cancelled; the producer now marks the input unprocessable and cancels the run, as the input analyzer does ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- The `n_workers` docstrings of acoustic `predict(..)` no longer describe a worker killed mid-batch as deadlocking the run, which 1.1.0 fixed ([#116](https://github.com/birdnet-team/birdnet/pull/116)).
- An audio array with more than two dimensions passed to `predict_arrays(..)` or `encode_arrays(..)` failed in the producer with a bare `AssertionError`, because the reader's dimension check joined its conditions with `and` and could never fire; the producer now fails with a `ValueError` naming the number of dimensions ([#117](https://github.com/birdnet-team/birdnet/pull/117)).
- The benchmark statistics (`show_stats="benchmark"`) reported `speed_worker_xrt_max` as `0.0` on every run, because the value was hardcoded; it is now the highest worker xRT sampled during the run ([#117](https://github.com/birdnet-team/birdnet/pull/117)).
- Reading an MP3 file slowed down with the square of its length: the producer reopened the file and seeked to every 3 s window, and libsndfile seeks in an MP3 by decoding from its start. Each file is now read once, front to back, which makes a 60 min MP3 about 7× faster; WAV, FLAC and AIFF input is unchanged, Ogg Vorbis and Opus windows now equal a decode of the whole file, and MP3 windows move by at most 2e-8 ([#119](https://github.com/birdnet-team/birdnet/pull/119)).

## [1.3.0] - 2026-10-16

### Changed

- `sigmoid_sensitivity` now applies to the models that apply the sigmoid inside their graph: the 3.0 models on every backend, custom 3.0 classifiers and Raven exports on either base. Any value other than `1.0` used to raise a `ValueError` for them, with or without `apply_sigmoid`. The prediction worker recovers the logits from such a model's scores and runs the pipeline's sigmoid on them, so a sensitivity moves their scores and thresholds as it moves a 2.4 model's, to within float32 rounding (at most 1.3e-5 at sensitivity 0.5); the default leaves the scores unchanged, `apply_sigmoid=False` ignores the sensitivity as it does for the 2.4 models, and `apply_softmax=True` still raises ([#114](https://github.com/birdnet-team/birdnet/pull/114)).

## [1.2.0] - 2026-10-16

### Added

- Custom classifiers that BirdNET-Analyzer trains on the BirdNET 3.0 base now load and run: `birdnet.load_custom("acoustic", "3.0", "tf", model, labels)` reads the export's `predictions` and `embeddings` outputs by name, so both `predict(..)` and `encode(..)` work on replace and append exports, and `is_raven=True` loads the analyzer's 3.0 Raven SavedModel (`basic` signature, sigmoid in the model, no embeddings). Previously the 3.0 TFLite export passed the validity check and then crashed the worker process, and the 3.0 Raven export did not load at all ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- Added `birdnet.inspect_custom_tflite(model)`, which reports a custom TFLite classifier's base version (`"2.4"` or `"3.0"`, derived from the input length and the embeddings width), whether it replaces or appends to the official species, its number of species, whether it applies the sigmoid itself and whether it exposes embeddings. It runs in a subprocess, so the calling process never imports TensorFlow. `load_custom` accepts `version="auto"` for acoustic TFLite classifiers and uses it ([#111](https://github.com/birdnet-team/birdnet/pull/111)).

### Changed

- Raven exports (`load_custom(.., "pb", .., is_raven=True)`) apply the sigmoid inside their graph, and `predict(..)` now returns those scores unchanged. The 2.4 Raven path applied the pipeline's sigmoid on top, which squashed every score into 0.5–0.73; scores from a 2.4 Raven classifier therefore change with this release, to the values the same classifier gives as a TFLite export. As for the 3.0 models, `sigmoid_sensitivity` other than `1.0` and `apply_softmax=True` raise a `ValueError` for Raven exports ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- The acoustic 3.0 `tf` and `pb` backends, official and custom, reject `batch_size` above 1 with a `ValueError` when the session is created: their exports have a static batch dimension of 1, and a larger batch used to crash the worker (`pb`, and `tf` with the official file) or silently return a single row (`tf` with a custom export). `onnx` and `pt` take any batch size ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- A Raven export's own `labels/label_names.csv` is read as rows of `id,label`, so `load_custom(.., is_raven=True)` with that file now yields the species names alone; before, every name carried the id column (`Card1,Cardinalis cardinalis_Northern Cardinal`) ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- `classifier_type` is still accepted by `load_custom` but no longer selects anything: the layout of a custom TFLite classifier is read from the file ([#111](https://github.com/birdnet-team/birdnet/pull/111)).

### Bugfixes

- Custom 2.4 classifiers exported by current BirdNET-Analyzer releases (Keras 3, TensorFlow 2.16 or newer) failed to load with "Failed to detect custom classifier type", or an append classifier was misdetected and read the wrong tensor. The prediction tensor's index depends on the head and on the Keras version that exported it; it is now resolved from the file's `serving_default` signature, with the old index table kept as the fallback for exports without usable signature outputs, so every classifier that loaded before still loads with the same scores ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- `encode(..)` on an append-mode custom 2.4 classifier returned wrong embeddings: the TFLite interpreter reuses the memory of the backbone's pooling tensor for the head, so reading it after inference gave the head's intermediate values. The embeddings tensor is now read from an interpreter that preserves intermediate tensors, which an encoding session enables on its first batch (predictions pay nothing) ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- The validity check of `load_custom` and `inspect_custom_tflite` opened the model in a process pool whose shutdown waits for its worker, so a model that hung while opening held the caller past the 180 s timeout, and the interpreter at exit. They now run in a process of their own that is killed when the timeout passes, started the way the pipeline starts its workers (`spawn` unless `BIRDNET_START_METHOD` says otherwise), so a Linux script that calls them without a `__main__` guard needs one, as the acoustic models' `predict` already requires ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- On Windows, the lock directory that serializes one-time setup across processes (the V3.0 label generation, and the test suite's classifier exports) could be left behind by its holder: the release gave up when another process was reading the owner file at that moment, and since the recorded pid stayed alive, every waiter then timed out on a lock nobody held. The release now retries, and as a last resort blanks the pid so waiters adopt the lock after the grace period ([#111](https://github.com/birdnet-team/birdnet/pull/111)).
- `pip install birdnet[tf]` on Intel macOS could resolve to a set of packages that does not import: pyarrow 26.0.0 requires NumPy 2, while TensorFlow 2.16, the newest with wheels there, holds NumPy below 2; and a resolver that picks NumPy 2 first falls back to TensorFlow 2.14, whose binaries cannot load under it. The `tf` extra now pins TensorFlow 2.16 and pyarrow below 26 on that platform ([#111](https://github.com/birdnet-team/birdnet/pull/111)).

### Known limitations

- The official acoustic 3.0 SavedModel (`pb`) and ONNX exports return NaN scores and embeddings for a segment with no variance, such as digital silence or a constant offset; the `tf` and `pt` exports of the same model return finite values. Of the custom 3.0 exports, the Raven SavedModel inherits this from its base, while the TFLite export returns finite values. The export, not birdnet, is the place to fix it.

## [1.1.1] - 2026-09-02

### Bugfixes

- A worker killed while writing a large result no longer freezes the whole run. Above 16 KB a queue message crosses the pipe in more than one write, so a killed writer can leave a message whose remainder never arrives — and reading it blocks with nothing raised, before any of the pipeline's failure handling gets a chance to run. Reachable with `top_k=None`, with `encode` at `batch_size >= 4`, and for large-batch GPU work; library defaults were not affected. The parent now reads every child-to-parent queue through a sacrificial thread with real timeouts, so a half-written message costs a parked thread instead of the session, and the existing liveness check reports the dead worker ([#83](https://github.com/birdnet-team/birdnet/issues/83), [#104](https://github.com/birdnet-team/birdnet/pull/104)).
- A child killed on its way out — after signalling it had finished but before its last message was flushed — left the parent waiting on that message forever, invisible to the liveness check because the finish signal was already set. This covered a worker's end-of-work sentinel, a producer's unprocessable-input report and per-file completion markers, and the performance tracker's summary; all of those waits now carry a deadline and fail the run with a clear error naming what was lost ([#104](https://github.com/birdnet-team/birdnet/pull/104)).
- Oversized log records (exception dumps with stack traces, exactly what a dying child emits) are truncated before crossing the process boundary, narrowing the widest window for a killed child to leave the session log's reader a half-written record ([#104](https://github.com/birdnet-team/birdnet/pull/104)).
- The official v3.0 model downloads (acoustic and geo, `tf`/`onnx`/`pt`) could serve a stale file: the cache was judged current by byte size alone, which cannot tell two releases apart — a retrained model of the same architecture keeps its size — and let two installed versions sharing one app data directory overwrite each other's ~0.5 GB downloads on every load. Like the label and taxonomy downloads since 1.1.0, they are now checksum-verified and cached under content-addressed names, so replacing a model in a release forces exactly one re-download; a file cached before this release is renamed to its new name after a one-time hash check, which costs an older installed version sharing the directory one re-download ([#105](https://github.com/birdnet-team/birdnet/pull/105)).

## [1.1.0] - 2026-08-21

### Breaking changes

- TensorFlow is now an optional dependency (`pip install birdnet[tf]`; `and-cuda` implies it, `repro` still pins it, `onnx` stays a no-op alias). The base package ships ONNX Runtime and LiteRT instead, so `pip install birdnet` runs the 3.0 models via `onnx` and the 2.4 models via `birdnet.load(.., "tf", library="litert")`, and is ~1.5 GB smaller. `birdnet.load("acoustic", "2.4", "tf")`, the `pb` backend and Perch V2 now raise a `ValueError` pointing at `birdnet[tf]`; install that extra to keep the previous behavior. Where LiteRT has no wheels (macOS x86_64, Windows ARM64) the base install cannot run the 2.4 models at all; see the release notes for GPU inference with `onnxruntime-gpu` ([#94](https://github.com/birdnet-team/birdnet/pull/94)).

### Added

- Added `birdnet.set_download_progress_callback(cb)` and a scoped `birdnet.download_progress_callback(cb)` context manager, so an application can render its own progress for first-run downloads instead of a tqdm bar nobody sees. The callback receives `started`, throttled `progress`, `retrying` and one terminal `finished`/`failed`; raising from it cancels the download ([#89](https://github.com/birdnet-team/birdnet/pull/89), [#90](https://github.com/birdnet-team/birdnet/pull/90)).

### Bugfixes

- TensorFlow's startup banner is no longer printed by every worker process; it comes from native code, which the previous logging settings could not reach. Failed-import diagnostics are still shown, and `BIRDNET_TF_VERBOSE=1` restores the old output ([#98](https://github.com/birdnet-team/birdnet/pull/98)).
- V3.0 species names could be silently wrong when two installed versions shared one app data directory, because each judged the other's label and taxonomy downloads stale by byte size and overwrote them. Those downloads are now checksum-verified and cached per release, and the generated label files record what was actually read, so they regenerate once on upgrade ([#99](https://github.com/birdnet-team/birdnet/pull/99)).
- Label and taxonomy setup interrupted by a killed process left a lock directory behind, after which every later load waited out a 300 s timeout and failed until it was removed by hand; the lock now records its owner and is reclaimed when that process is gone. The acoustic V3.0 label setup is serialized across processes as well now, as the geo V3.0 one already was ([#99](https://github.com/birdnet-team/birdnet/pull/99)).
- A cached SavedModel from an older release was never recognised as stale, because the `pb` downloaders only checked that the files were present. Each download now records its source URL and re-downloads on a mismatch, so `pb` and Perch V2 models cached before this release are fetched once more ([#95](https://github.com/birdnet-team/birdnet/pull/95)).
- The `repro` extra's TensorFlow pin never applied on Windows, because its marker spelled the platform `windows`/`amd64` instead of `win32`/`AMD64` ([#94](https://github.com/birdnet-team/birdnet/pull/94)).
- `birdnet.load(.., "tf", library="litert")` no longer fails without TensorFlow: the loader rejected every `tf` load although the LiteRT interpreter never imports TensorFlow. It is now required only for the default `tflite` interpreter and for `pb`, so the 2.4 models and custom 2.4 classifiers run in a TensorFlow-free install ([#91](https://github.com/birdnet-team/birdnet/pull/91)).
- Acoustic V3.0 confidences were sigmoid-squashed twice — the exports already apply it in-graph — which compressed every score into 0.5–0.73. `predict(..)` now returns the model's probabilities unchanged, and `sigmoid_sensitivity` other than 1.0 or `apply_softmax=True` raise a `ValueError` for V3.0, which need logits the exports do not expose ([#86](https://github.com/birdnet-team/birdnet/pull/86)).
- The acoustic V3.0 `pb` backend requested v2.4's SavedModel signatures, so every `predict(..)`/`encode(..)` died with `KeyError: 'basic'`; it now reads the export's `serving_default` signature ([#86](https://github.com/birdnet-team/birdnet/pull/86)).
- A worker killed while processing a batch — the realistic out-of-memory case — no longer wedges the surviving workers: waiters on the ring-buffer lock it leaves held now notice the cancelled run and shut down, so the death is reported instead of hanging the call ([#73](https://github.com/birdnet-team/birdnet/issues/73), [#82](https://github.com/birdnet-team/birdnet/pull/82)).
- Teardown after a cancelled run no longer hangs on a message a killed child never finished writing: the parent drains the child-to-parent queues on background threads and joins its queue-reader threads with a bound ([#77](https://github.com/birdnet-team/birdnet/issues/77), [#82](https://github.com/birdnet-team/birdnet/pull/82)).
- A child killed while writing to the shared logging queue no longer keeps the surviving children from exiting, at the cost of the few records still buffered ([#82](https://github.com/birdnet-team/birdnet/pull/82)).
- The progress display's slot and busy-worker gauges are read without taking the counter's lock, so a killed process cannot block the stats interval; a reading may be one count behind ([#82](https://github.com/birdnet-team/birdnet/pull/82)).
- `birdnet.load_perch_v2()` required the `device` argument at runtime although the type stub declared it optional; it now defaults to `"CPU"` as documented ([#94](https://github.com/birdnet-team/birdnet/pull/94)).
- Still open: the consumer's own read of the results queue can block on a message truncated by a killed worker ([#83](https://github.com/birdnet-team/birdnet/issues/83)).

## [1.0.0] - 2026-08-14

### Added

- Added an `on_file_complete` callback to acoustic `predict(..)`/`encode(..)` and their session variants, fired once per file with a single-file result, for streaming per-file persistence and live output. File inputs only, and off the inference hot path, so throughput is unaffected ([#57](https://github.com/birdnet-team/birdnet/pull/57)).
- Added the BirdNET V3.0 (preview) acoustic model in the `tf`, `pb`, `pt` and `onnx` backends, all supporting `predict(..)` and `encode(..)`. Load via `birdnet.load("acoustic", "3.0", <backend>)`; `pt`/`onnx` need the new `birdnet[pt]`/`birdnet[onnx]` extras ([#41](https://github.com/birdnet-team/birdnet/pull/41)).
- Added the BirdNET-Geomodel V3.0 (v3.0.4, 14,082 classes covering birds, insects, amphibians and mammals) in the same four backends, via `birdnet.load("geo", "3.0", <backend>)`. The `pt` backend applies the sigmoid the TorchScript export omits, so all four return the same probabilities ([#41](https://github.com/birdnet-team/birdnet/pull/41)).
- Added an `apply_softmax` option to acoustic `predict(..)`, mirroring `apply_sigmoid`: scores become a softmax over the model logits, useful for confidence scores (e.g. Perch V2). Defaults to `False` ([#54](https://github.com/birdnet-team/birdnet/pull/54)).
- Added partial Python 3.14 support: TensorFlow has no 3.14 wheels, so `birdnet` installs without it there and runs acoustic 3.0 and geo 3.0 via `onnx`/`pt`, while TensorFlow-only paths raise a clear error instead of an `ImportError` ([#55](https://github.com/birdnet-team/birdnet/issues/55)).

### Changed

- The inference pipeline now creates its processes with `spawn` on all platforms instead of inheriting Linux's `fork`, which could deadlock workers after TensorFlow had started its multi-threaded runtime. A globally fixed start method is honored and `BIRDNET_START_METHOD` overrides both, so `fork`/`forkserver` stay available by opt-in ([#63](https://github.com/birdnet-team/birdnet/pull/63)).
- The V3.0 models now share the geomodel's versioned taxonomy (`taxonomy_v0.2-Jun2026.csv`), which resolves every geo label. Estonian (`et`) was dropped from the V3.0 languages, as the new taxonomy has no Estonian column ([#41](https://github.com/birdnet-team/birdnet/pull/41)).
- The progress callback now runs on a background thread with a copy of the caller's context (contextvars), matching the new `on_file_complete` callback ([#53](https://github.com/birdnet-team/birdnet/pull/53)).

### Bugfixes

- A pipeline process that dies mid-run — typically an operating-system kill when memory runs out — is now reported with its name and exit code instead of hanging the call forever. Not covered: a worker killed *while processing a batch* still deadlocks the survivors on Linux and macOS ([#73](https://github.com/birdnet-team/birdnet/issues/73)).
- Fixed the progress callback's closing update, which reported zero processed segments for completed runs and published nothing at all for a run without predictions, leaving the call waiting indefinitely ([#75](https://github.com/birdnet-team/birdnet/issues/75)).
- Model, label and taxonomy downloads now retry with a growing back-off instead of failing on the first transient network fault; permanent client errors still fail immediately.
- Removed a fixed ~1 s barrier from every `run_arrays(..)` call — on a warm session a 3 s clip went from 1069 ms to 39 ms. Cancelled runs still tear down on the poll interval.
- Fixed an assertion firing in the prediction and encoding workers when the ring-buffer scan finds no readable slot, which aborted the run instead of taking the clean exit already there.
- Producers and the performance tracker no longer attach the ring buffers from inside a `fork` child, where `SharedMemory(create=False)` could block forever on a lock CPython does not reinitialize after `fork`.
- Fixed corrupt rows in acoustic prediction/encoding output caused by growing the internal result buffer with `numpy.ndarray.resize`, plus an off-by-one in the initial segment count ([#50](https://github.com/birdnet-team/birdnet/pull/50)).
- Geo model v3.0 caches now self-heal across releases: a cached SavedModel or label files from an older release were not detected as stale, so a version bump could keep serving outdated labels ([#41](https://github.com/birdnet-team/birdnet/pull/41)).
- V3.0 label files now record which taxonomy they were generated from and regenerate when it changes; the taxonomy is shared, so the first model to fetch a new one made it look current for every other model ([#41](https://github.com/birdnet-team/birdnet/pull/41)).

## [0.2.16] - 2026-05-09

### Added

- Add support for overriding BirdNET’s application-data directory via an environment variable `BIRDNET_APP_DATA`, enabling users to place downloaded models/benchmarks in a custom location (useful for deployments with restricted home directories or shared storage).

### Bugfixes

- Fixed acoustic inference session being aborted on macOS when stats were enabled: hardened parent/child memory tracking against `psutil.AccessDenied`, and replaced the two tracked semaphores with a wrapper that mirrors the count into shared memory so `get_value()` works on macOS ([#39](https://github.com/birdnet-team/birdnet/issues/39))
- Fixed float16 quantization of segment timestamps in prediction results, which caused up to ±0.05 s drift in CSV/DataFrame/Parquet output ([#38](https://github.com/birdnet-team/birdnet/issues/38), [#42](https://github.com/birdnet-team/birdnet/issues/42)). Also closed an analogous hole in encoding results where a hop duration that is exactly representable in float16 (e.g. hop=1.5) could still produce drifting accumulated timestamps. Timestamps are now always materialized at >= float32 precision at the source.

## [0.2.15] - 2026-05-02

### Bugfixes

- Fix issue with float16 input durations and hop duration not being exactly representable, which caused rounding errors to accumulate across segments and thus wrong segment times in the output ([#32](https://github.com/birdnet-team/birdnet/issues/32))

## [0.2.14] - 2026-04-30

### Bugfixes

- Allow classifiers trained with hidden units and with append mode ([#33](https://github.com/birdnet-team/birdnet/pull/33), [#22](https://github.com/birdnet-team/birdnet/issues/22))

## [0.2.13] - 2026-04-06

### Changed

- Changed sigmoid function to match birdnet_analyzer by @Josef-Haupt

### Bugfixes

- Fixed issue [#29](https://github.com/birdnet-team/birdnet/issues/29)

## [0.2.12] - 2026-02-22

### Added

- Added convenience functions to export embeddings by @Josef-Haupt
- Added some code documentation

### Changed

- Updated flat sigmoid to match birdnet_analyzer by @Josef-Haupt

### Bugfixes

- Fixed issue with one test on Python 3.11 & 3.12
- Fixed issue with building package in tox environments

## [0.2.11] - 2025-12-09

### Added

- Added model metadata to output
- Added more classes to `__init__.py` for easier imports
- Added skipping of unprocessable inputs

### Fixed

- Loading multiple GPUs in parallel processes was not possible
- Fixed hanging problem after error in processing occurred

### Changed

- Renamed many of the classes and functions for better clarity

## [0.2.10] - 2025-11-28

### Added

- Added support for Perch model v2

### Fixed

- Removed support for LiteRT on macOS ARM64 due to incompatibility issues

## [0.2.9] - 2025-11-27

### Added

- Added option to supervise progress using callback function during inference

## [0.2.8] - 2025-11-26

### Added

- Added option to predict and encode raw audio numpy arrays

## [0.2.7] - 2025-11-25

### Added

- Added parameter `speed` to control playback speed of audio during inference

## [0.2.5] - 2025-11-17 & [0.2.6] - 2025-11-21

### Bugfix

- Fixed issue with using ProtoBuf CPU backend and TensorFlow GPU being available
- Fixed [#17](https://github.com/birdnet-team/birdnet/issues/17): Issue on macOS with too long ring buffer names
- Fixed [#19](https://github.com/birdnet-team/birdnet/issues/19): `queue.qsize()` is not used anymore
- Fixed issue with hanging session because of logging
- Fixed issue with downloading same model simultaneously

### Changed

- Removed `litert` install option, now litert is always installed if possible
- Rename `tf` library to `tflite` to better reflect the usage of TFLite/LiteRT
- Improved prediction speed, esp. for half-precision models (+10 seg/s)
- Lowered dependencies
- Update `ai-edge-litert` to version 2.0.3 on `repro`
- Better download progress indication of model files
- Model loading in tests is done before running other tests

### Added

- Added `repro` option to be able to get reproducible results
- Added support for Python 3.13
- Added CI on GitHub Actions for testing on multiple OS and Python versions

### Removed

- Remove unused dependencies `numba` and `resampy`

## [0.2.4] - 2025-11-05

### Bugfixes

- Fixed issue with loading supported files from a folder

### Changed

- Increased half-precision prediction speed
- Set "pyarrow==22.0.0"
- Set "numpy==2.0.2" because of compatibility with `perch-hoplite`
- Set default "half_precision" parameter to False because of lower speed

### Added

- Add half precision to CLI

## [0.2.3] - 2025-11-04

### Added

- Added support for Python 3.12

### Changed

- Changed tensorflow to newest version 2.20.0

## [0.2.2] - 2025-11-03

### Added

- Added support for running multiple sessions in a row or in parallel using threading or multiprocessing
- Each session has its own logger and log file

### Changed

- Changed naming of the benchmark output files

## [0.2.1] - 2025-10-29

### Added

- Added parameter `is_raven` to load function to specify whether a custom Protobuf model is a Raven model or not
- Fix int8 acoustic model wrong inference parameters
- Added tests

## [0.2.0] - 2025-10-27

### Changed

- Refactored the whole codebase to be able to load model and predict scores in two separate steps

## [0.2.0a0] - 2025-07-29

### Changed

- Refactored the whole codebase

## [0.1.7] - 2025-03-19

### Changed

- Switched model download links from TUCcloud to Zenodo [#10](https://github.com/birdnet-team/birdnet/issues/10)

### Fixed

- Added check for mono files [#9](https://github.com/birdnet-team/birdnet/issues/9)

## [0.1.6] - 2024-09-04

### Added

- Support for multiprocessing using `predict_species_within_audio_files_mp`

### Changed

- Separate `ModelV2M4TFLite` into `AudioModelV2M4TFLite` and `MetaModelV2M4TFLite`
- Separate `ModelV2M4Protobuf` into `AudioModelV2M4Protobuf` and `MetaModelV2M4Protobuf`
- Separate `ModelV2M4` into `AudioModelV2M4` and `MetaModelV2M4`
- Move v2.4 models to `birdnet.models.v2m4`
- Yield results of `predict_species_within_audio_file` instead of returning an OrderedDict
- Extracted method `predict_species_within_audio_file` and `predict_species_at_location_and_time` from their respective model
- set default value for `batch_size` to 100

## [0.1.5] - 2024-08-16

### Fixed

- Custom Raven audio model didn't return same results as custom TFLite model because of sigmoid layer
- TFLite meta model was not returning correct results

### Changed

- Rename `CustomModelV2M4TFLite` to `CustomAudioModelV2M4TFLite`
- Rename `CustomModelV2M4Raven` to `CustomAudioModelV2M4Raven`

## [0.1.4] - 2024-08-13

### Added

- Support to load custom TFLite models using `CustomModelV2M4TFLite`
- Support to load custom Raven (Protobuf) models using `CustomModelV2M4Raven`

## [0.1.3] - 2024-08-13

### Changed

- Make CUDA dependency optional, install with `birdnet[and-cuda]`

### Fixed

- Bugfix 'ERROR: Could not find a version that satisfies the requirement nvidia-cuda-nvcc-cu12 (Mac/Ubuntu/Windows)' ([#4](https://github.com/birdnet-team/birdnet/issues/4))

## [0.1.2] - 2024-08-07

### Added

- Add GPU support by introducing the Protobuf model (v2.4)

### Changed

- Rename class 'ModelV2M4' to 'ModelV2M4TFLite'
- 'ModelV2M4' defaults to Protobuf model now
- Sorting of prediction scores is now: score (desc) & name (asc)

### Fixed

- Bugfix output interval durations are now always of type 'float'

## [0.1.1] - 2024-08-02

### Added

- Add parameter 'chunk_overlap_s' to define overlapping between chunks ([#3](https://github.com/birdnet-team/birdnet/issues/3))

### Removed

- Remove parameter 'file_splitting_duration_s' instead load files in 3s chunks ([#2](https://github.com/birdnet-team/birdnet/issues/2))
- Remove 'librosa' dependency

## [0.1.0] - 2024-07-23

- Initial release

[Unreleased]: https://github.com/birdnet-team/birdnet/compare/v1.8.0...HEAD
[1.8.0]: https://github.com/birdnet-team/birdnet/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/birdnet-team/birdnet/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/birdnet-team/birdnet/compare/v1.5.1...v1.6.0
[1.5.1]: https://github.com/birdnet-team/birdnet/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/birdnet-team/birdnet/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/birdnet-team/birdnet/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/birdnet-team/birdnet/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/birdnet-team/birdnet/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/birdnet-team/birdnet/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/birdnet-team/birdnet/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/birdnet-team/birdnet/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/birdnet-team/birdnet/compare/v0.2.16...v1.0.0
[0.2.16]: https://github.com/birdnet-team/birdnet/compare/v0.2.15...v0.2.16
[0.2.15]: https://github.com/birdnet-team/birdnet/compare/v0.2.14...v0.2.15
[0.2.14]: https://github.com/birdnet-team/birdnet/compare/v0.2.13...v0.2.14
[0.2.13]: https://github.com/birdnet-team/birdnet/compare/v0.2.12...v0.2.13
[0.2.12]: https://github.com/birdnet-team/birdnet/compare/v0.2.11...v0.2.12
[0.2.11]: https://github.com/birdnet-team/birdnet/compare/v0.2.10...v0.2.11
[0.2.10]: https://github.com/birdnet-team/birdnet/compare/v0.2.9...v0.2.10
[0.2.9]: https://github.com/birdnet-team/birdnet/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/birdnet-team/birdnet/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/birdnet-team/birdnet/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/birdnet-team/birdnet/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/birdnet-team/birdnet/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/birdnet-team/birdnet/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/birdnet-team/birdnet/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/birdnet-team/birdnet/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/birdnet-team/birdnet/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/birdnet-team/birdnet/compare/v0.2.0a0...v0.2.0
[0.2.0a0]: https://github.com/birdnet-team/birdnet/compare/v0.1.7...v0.2.0a0
[0.1.7]: https://github.com/birdnet-team/birdnet/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/birdnet-team/birdnet/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/birdnet-team/birdnet/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/birdnet-team/birdnet/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/birdnet-team/birdnet/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/birdnet-team/birdnet/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/birdnet-team/birdnet/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/birdnet-team/birdnet/releases/tag/v0.1.0
