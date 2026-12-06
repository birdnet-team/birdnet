# Contributing

To report a bug or propose a feature, open an issue with one of the templates. Pull
requests are welcome. The notes below set up a development environment and list what to
check before you push.

## Development setup

birdnet supports Python 3.11 to 3.15, and CI runs the tests on all five. You need only
the versions you test with: `tox` skips the interpreters it cannot find.

The wheels of soundfile 0.13.0 and newer for macOS, Windows and glibc-based Linux on
x86_64 and aarch64 contain the libsndfile library that reads the audio; where
`import birdnet` fails because soundfile finds none, such as on a musl-based Linux or on
32-bit ARM, install it with the system's package manager:

- Debian and Ubuntu: `sudo apt-get install libsndfile1`
- macOS: `brew install libsndfile`
- Windows: `choco install libsndfile`

Clone the repository and install it in editable mode into a virtual environment, with
the extras for the tests and the backends:

```bash
git clone https://github.com/birdnet-team/birdnet.git
cd birdnet
python3 -m venv .venv
source .venv/bin/activate
pip install uv
uv pip install -e '.[tests,dev,tf,pt]'
```

In PowerShell on Windows, create the environment with `python -m venv .venv` and
activate it with `.venv\Scripts\Activate.ps1`.

TensorFlow (`tf`) is optional, but most of the test suite needs it: without it only the
tests marked `no_tf` or `litert` run. On Linux with an NVIDIA GPU, use `and-cuda` in
place of `tf`. On Python 3.14, also install `ai-edge-litert`, or the `litert` tests are
skipped. ONNX Runtime is a base dependency.

## Checks

Run the formatter, the linter and the type checker before you push (2-space indent, line
length 88, type annotations required). CI does not run them; the pull request template
asks for them.

```bash
ruff format src/birdnet
ruff check src/birdnet
mypy
```

## Running the tests

Only the tests marked `load_model` download models; the test harness sets
`BIRDNET_OFFLINE=1` for the others. Run the `load_model` tests first: they fetch the
models the other tests need, about 3 GB for the full set of official models. Set
`BIRDNET_APP_DATA` to a persistent folder to keep this cache between runs.

```bash
pytest -m load_model -n auto
```

For day-to-day work, the fast lane skips the downloads and the lanes that must run in a
process of their own:

```bash
pytest -m "not load_model and not litert and not gpu and not fork" -n auto
```

`tox` runs the lanes of the CI matrix, `py311` to `py315`, `py312-repro`, `py313-notf`
and `py314-notf`, for the interpreters it finds. `AGENTS.md` documents the test markers
(`load_model`, `litert`, `gpu`, `fork`, `no_tf`, `tf`) and why their order matters.

```bash
tox
```

`tox -e py312-coverage` runs the test phases of `py312` under coverage and prints the
report, as CI does on Ubuntu with Python 3.12.

## Documentation

The documentation is a Sphinx site in `docs/`; this file and `CHANGELOG.md` are pages of
it. Build it as CI builds a pull request:

```bash
uv pip install -e '.[docs]'
BIRDNET_OFFLINE=1 sphinx-build -W --keep-going -E -b html docs docs/_build/html
```

With `-W` every warning fails the build. The build reads the intersphinx inventories of
Python, NumPy, pandas and PyArrow from their sites, so it needs network access, unless
`BIRDNET_DOCS_INVENTORIES` names a folder with copies (`python.inv`, `numpy.inv`,
`pandas.inv`, `pyarrow.inv`).

- **Short pages.** A page shows the main path: the call, one example and the few facts
  that change what the reader does. It teaches no general tooling (virtual
  environments, shells), repeats no table in prose, and states a rule that another page
  owns in one clause with a link.
- **Generated tables.** Facts the code holds are rendered from it, never written by
  hand. The directives in `docs/_ext/bn_facts.py`:
  - `bn-support-matrix`: every combination of model, version and backend that `load`,
    `load_custom` and `load_perch_v2` accept, with its precisions, runtime and limits;
  - `bn-model-facts`: classes, sample rate, segment length and embedding size of each
    model class;
  - `bn-parameter-defaults`: the defaults of the parameters of a method, per model
    class;
  - `bn-languages`: the label languages of each model version;
  - `bn-audio-formats`: the file suffixes birdnet reads;
  - `bn-runtime-wheels`: the Python versions for which each install asks for each
    runtime, per platform;
  - `bn-worker-costs`: the memory estimates the default number of workers is planned
    with;
  - `bn-download-hosts`: the hosts birdnet downloads from;
  - and the role `:bn-const:`, which renders one constant inline.

  A source that is gone or has changed shape is a build warning.
- **Messages.** Quote a message of birdnet with `` :errmsg:`text` ``, with `…` (one
  character) for each part the code fills in: the build checks the text against the
  strings in `src/birdnet` and `src/birdnet_benchmark`. Text from Python, a library or a
  shell goes in `` :extmsg:`text` ``, which is not checked.
- **Version notes.** A change listed under `[Unreleased]` in `CHANGELOG.md` gets
  `.. versionadded:: next` or `.. versionchanged:: next`, on a page or in a docstring,
  which reads "Added in the development version" while `[Unreleased]` has entries. Once
  a release empties `[Unreleased]`, the build warns, which fails it under `-W`, and
  names the files whose `next` must become the release number. In the same release, the
  section "Development version" of `docs/get-started/upgrading.rst` becomes a section
  like the ones below it: heading `birdnet 1.7.0`, label `upgrading-1-7-0` in place of
  `upgrading-next`, without its first line.
- **Moved pages.** A page that is renamed or removed gets an entry in `bn_redirects` in
  `docs/conf.py`, from its old docname to its new page, so that old links forward. An
  entry `"old#fragment"` in `docs/redirect_anchors.json` forwards one heading of a
  removed page. A heading that leaves a page that still exists cannot be forwarded: move
  its label with it, so that `:ref:` links follow.
- **API.** Every name in `birdnet.__all__` is documented exactly once, as
  `birdnet.<name>`; the build checks it.

## Pull requests and releases

User-facing fixes and features need a `CHANGELOG.md` entry under `[Unreleased]`. The
pull request template lists the rest of the checklist.

A release sets its version in `pyproject.toml` (`docs/conf.py` reads it from there),
turns `[Unreleased]` in `CHANGELOG.md` into a heading such as `[1.7.0] - YYYY-MM-DD`
under a new, empty `[Unreleased]`, updates the compare links at the end of that file,
and makes the changes to the documentation that "Version notes" above lists. Publishing
a GitHub release with the tag `v1.7.0` then starts two workflows: `publish.yml` builds
the sdist and the wheel, checks them with `twine check` and uploads them to PyPI through
trusted publishing, and `documentation.yml` builds the documentation of the tag and
deploys it as `v1.7.0` and, unless the release is marked as a pre-release, as `stable`.
