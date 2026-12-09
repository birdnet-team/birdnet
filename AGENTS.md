# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

Python library (`src` layout) for identifying bird species by their sounds (BirdNET). Python 3.11–3.15 (TensorFlow has wheels up to 3.14, there from 2.22 on, and on macOS x86_64 up to 3.12; 3.15 has no TensorFlow, onnxruntime or ai-edge-litert wheels, so only the `pt` backend runs there, with friendly errors on the other paths).

- `src/birdnet` — the library
- `src/birdnet_tests` — pytest suite (not shipped)
- `src/birdnet_benchmark` — benchmark CLI (`birdnet-benchmark` entry point)
- `benchmarks/` — self-contained cross-version benchmark harness (not shipped); run it per version in that version's venv to compare releases, see `benchmarks/README.md`

## Environment setup

- libsndfile: the wheels of soundfile 0.13.0 and newer contain it for macOS, Windows and glibc Linux on x86_64/aarch64; elsewhere (musl Linux, 32-bit ARM), or wherever `import birdnet` fails with soundfile's `OSError`, install it (`apt-get install libsndfile1` / `brew install libsndfile` / `choco install libsndfile`).
- Install: `uv pip install -e '.[tests,tf]'` (or plain pip). TensorFlow is optional (`tf` extra; `and-cuda` implies it) and most of the suite needs it — without it only the `no_tf`/`litert` tests run, the rest is skipped by `conftest.py`. Other extras: `pt` (torch); `onnx` is a no-op alias (onnxruntime is a base dependency); the `repro` extra pins exact versions and conflicts with normal dev. On Python 3.14 add `ai-edge-litert` by hand (tox does) or the litert tests skip.
- Official models auto-download on first load (~3 GB for the full set). The cache location is controlled by the `BIRDNET_APP_DATA` env var — set it to a persistent path in ephemeral environments. The test harness sets `BIRDNET_OFFLINE=1` for every test without `load_model`, so a test that needs a download carries that marker, and a test of the downloader itself takes the `allow_downloads` fixture. `pytest -m "load_model" -n auto` prefetches everything the tests need (in a TensorFlow-free env: `-m "load_model and (no_tf or litert)"`).
- The custom classifier tests (`model_loader_py/acoustic/custom_exports/`) build BirdNET-Analyzer exports from the official SavedModels on first use: ~3 min and ~0.7 GB, with TensorFlow 2.18 or newer (a TensorFlow-free env reuses what is cached and skips otherwise). They are cached under `BIRDNET_APP_DATA`; `BIRDNET_TEST_EXPORTS_DIR` moves them, which CI uses to keep them out of its model cache.

## Commands

```sh
# lint / format / type check (2-space indent, line length 88; ruff requires type annotations)
ruff check src/birdnet
ruff format src/birdnet
mypy   # configured via pyproject to check the birdnet package

# fast local test run (skips model downloads, litert, gpu, fork)
pytest -m "not load_model and not litert and not gpu and not fork" -n auto

# single test
pytest src/birdnet_tests/path/to/test_file.py::test_name

# full matrix (py311-315 + py312-repro + py313-notf + py314-notf), used by CI
tox
```

### Test markers (ordering matters)

- `load_model` — downloads all models, and is the only marker under which a test may download; run before the tests that need its downloads.
- `litert` — must run in a separate pytest process: `ai_edge_litert` cannot be imported after TensorFlow (`pytest -m litert -n auto`).
- `gpu` — run sequentially (`-n 1`); a gpu test that also forks runs in its own `-n 0` lane.
- `fork` — forces the fork start method; must run serially and in-process (`-n 0`), never in the parallel phase: forking after TensorFlow is loaded can wedge or segfault the child (see `conftest.py`). Fork support is best-effort — a hung fork test on macOS is likely the known TF limitation, not your change.
- `no_tf` — the TensorFlow-free surface; the only tests that run on Python 3.15, and (with `litert`) in the TF-free `py313-notf` and `py314-notf` lanes. Anything not marked `no_tf` or `litert` is skipped when TensorFlow is not installed.
- `tf` — a `litert`-marked test that needs TensorFlow after all (e.g. reaches the `pb` guard); skipped in the TF-free lanes.

The tox lanes partition the suite by marker, which `test_tox_lanes_partition_the_markers.py` pins; a `litert` test that also needs a GPU has no lane, and that file fails while one is collected.

`py312-repro` is a tox environment, not a marker: it runs the ordinary lanes under the exact versions the `repro` extra pins (Python 3.12, CPU only, not macOS Intel).

Per-test timeout is 600 s (thread method, kills the process on hang); worker restarts are disabled (`--max-worker-restart=0`).

## Conventions

- User-facing fixes and features get a `CHANGELOG.md` entry under `[Unreleased]` (Keep a Changelog format): one or two sentences covering cause and effect, not just "fixed X". Only breaking changes may run to a paragraph, and even those are covered more fully in the release notes; deep mechanics belong in the commit message. Match `[1.0.0]` for length. Cite the PR, and any issue it closes, as markdown links (`[#99](https://github.com/birdnet-team/birdnet/pull/99)`) — GitHub does not autolink a bare `#99` in a repository file.
- Code comments: short and current-state only — a constraint, a non-obvious why, or a measured value that justifies a bound. No history ("once was", "used to fail") and no narration; that belongs in commit messages and the changelog. A comment that adds nothing beyond the line it annotates is deleted, not kept — this applies to config files (workflow YAML, `pyproject.toml`, tox) as much as to Python.
- Tests mirror the source layout: `<module>_py/` directories, one file per method/behavior, optionally grouped in a `ClassName/` directory (e.g. `inference_pipeline/resources_py/RingBufferResources/test_reset.py`).
- Timing-sensitive tests assert invariants, not distributions — e.g. guard a latency floor with `min(durations)`, not a mean/median, so a loaded CI runner cannot flake it.
- Documentation: a Sphinx site in `docs/` that also includes `CHANGELOG.md`. Build it as CI does: `uv pip install -e '.[docs]'`, then `BIRDNET_OFFLINE=1 sphinx-build -W --keep-going -E -b html docs docs/_build/html` (every warning fails it; intersphinx needs the network or `BIRDNET_DOCS_INVENTORIES`). Tables of supported combinations, model facts, defaults, languages, audio formats, runtime wheels and download hosts are generated from the code by the `bn-*` directives and the `:bn-const:` role of `docs/_ext/bn_facts.py`; never write them by hand. Quote birdnet's own messages with `:errmsg:` (`…` for each variable part; checked against the strings of `src/birdnet` and `src/birdnet_benchmark`), other programs' text with `:extmsg:`. A change under `[Unreleased]` gets `versionadded:: next` or `versionchanged:: next`; once a release empties `[Unreleased]`, the build fails until each `next` names the release, and the "Development version" section of `docs/get-started/upgrading.rst` becomes that release's section. A renamed or removed page gets a `bn_redirects` entry in `docs/conf.py`; every name in `birdnet.__all__` is documented exactly once (checked). Details in `CONTRIBUTING.md`.

## Architecture

- Two model domains with parallel structure: `acoustic/` (species classification + embeddings from audio) and `geo/` (species presence from lat/lon/week). Each has `models/` (per version: `v2_4`, `v3_0`, plus acoustic-only `perch_v2` and geo-only `v4_0`) and `inference/`.
- Public API is exported from `birdnet/__init__.py`. Entry points are `birdnet.load(model_type, version, backend)`, `load_custom`, and `load_perch_v2` in `model_loader.py` — keep the `model_loader.pyi` stub in sync when changing signatures.
- `core/backends.py` holds the backend abstraction: `TFBackend` (TFLite/LiteRT), `PBBackend` (ProtoBuf SavedModel), `TorchBackend`, `OnnxBackend`, plus `BackendLoader` and TF/torch/onnx device + import helpers. Torch and ONNX are optional extras (`pt`, `onnx`); LiteRT availability is platform-dependent.
- On a Mac's GPU the official acoustic 3.0 `onnx` `fp32` model runs through CoreML (`core/coreml.py`). A session calls `coreml.prepare` before its workers start: it starts the model once in a process of its own and replaces a cache folder that no longer starts, because a damaged copy in macOS's own cache aborts the process. macOS marks that copy's files as purgeable and deletes them when the disk runs low, wherever the copy lies; the next start builds it again. The workers open their sessions with `coreml.open_session`, the call that trial start uses, so session settings change there and nowhere else. Tests fake a Mac by patching `backends.mac_machine`; `test_mac_gpu_v3_0.py` runs the real model, on Apple silicon only (gpu lane, about 2 GB of temporary disk).
- Acoustic inference runs through session objects (`AcousticPredictionSession`, `AcousticEncodingSession`) driven by prediction/encoding strategies and multiprocessing (`acoustic/inference/process_manager.py`). Result objects export to CSV/Parquet/Arrow/etc.
- Official models auto-download on first load (what `load_model` tests exercise).
- The model runtimes (onnxruntime, ai-edge-litert, tensorflow) have no sdist, so each requirement's marker stops at the last Python it has wheels for; an open-ended one makes pip on a newer Python fall back to an old birdnet release. When a runtime publishes new wheels, move its marker and its `_WHEEL_MINORS` row in `model_loader.py` (which drives the missing-runtime errors) together; `test_runtime_wheel_markers.py` fails until they agree.
- CI keys its ~4 GB model cache on the download set — every quoted `https://` URL and every `dl_size`/`*_DL_SIZE*`/`*_DOWNLOAD_SIZE*` and `sha256`/`*_SHA256*` literal under `src/birdnet` — so adding or updating a model busts the key while backend edits do not. Declare downloads as quoted literals under one of those names, or the `Compute model cache key` step in `ci.yml` stops tracking them and pins the key to a stale cache; it fails the job if it finds implausibly few.
- Official single-file model downloads (the v3.0 and geo v4.0 tf/onnx/pt backends) declare a `sha256` in their `ModelInfo`: the download is verified against it once, and the cached file's name carries its first 12 hex chars, so a release that swaps a model under an unchanged family version (`v3.0`) forces a re-download even at an identical byte size. When updating such a model, update URL, sizes and `sha256` together. The acoustic v3.0 and geo v4.0 SavedModel zips (`pb`) are verified and named the same way (`_PB_DL_SHA256`); the other SavedModel zips (v2.4, geo v3.0, Perch) are still told apart by their URL in `.birdnet_source` alone. A SavedModel zip is unpacked from the folder its downloader names (`_PB_ZIP_FOLDER` for acoustic v3.0), which has carried the release's file name so far; the tests fake that layout, so only a real download shows a mismatch.
- V3.0 species labels are generated, not shipped: one `<lang>.txt` per language (`utils/v3_labels.py`). The acoustic model builds them from its own label file, which carries every language's names; the geo model joins its label file to a taxonomy CSV on `species_code` (`utils/taxonomy_v3.py`). The geo v4.0 model takes the 3.0 languages and the same generator: it joins its label file to the BirdNET+ Taxonomy on `birdnet_id` (`utils/taxonomy_v4.py`) and keeps the label file's English names. That taxonomy is published as a zip only and has been replaced under an unchanged URL, so only the CSV inside is pinned (`ensure_verified_zip_member`). A name missing in a language silently falls back to the English one; the regional languages (`pt_pt`, `es_ec`, `es_es`, `es_mx`, `zh`) of the acoustic 3.0 and geo 4.0 models read their base language's column first. Read the docstrings of these modules before changing anything about labels, languages or a taxonomy.
- Runtime logs: an acoustic session writes `birdnet_session_<tag>.log` into `tempfile.gettempdir()` while it is open (with `show_stats="benchmark"`, `<hash>.log` into its benchmark folder) and copies it to `birdnet_session_<session ID>.log` in `tempfile.gettempdir()` when it is left (`LoggingResources.create` in `acoustic/inference/resources.py`). That folder is usually `/tmp` on Linux, a folder under `/var/folders` on macOS (not `/tmp`) and `%TEMP%` on Windows.
