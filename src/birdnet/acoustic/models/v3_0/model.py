from __future__ import annotations

import csv
import io
from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import ClassVar, Literal, final

import numpy.typing as npt
from ordered_set import OrderedSet

from birdnet.acoustic.inference.configs import InferenceConfig
from birdnet.acoustic.inference.core.encoding.encoding_result import (
  AcousticDataEncodingResult,
  AcousticFileEncodingResult,
)
from birdnet.acoustic.inference.core.perf_tracker import AcousticProgressStats
from birdnet.acoustic.inference.core.prediction.prediction_result import (
  AcousticDataPredictionResult,
  AcousticFilePredictionResult,
)
from birdnet.acoustic.inference.session import (
  AcousticEncodingSession,
  AcousticPredictionSession,
)
from birdnet.acoustic.models.base import (
  AcousticModelBase,
  resolve_in_graph_sigmoid_options,
  validate_batch_size_for_backend,
  validate_segment_size_for_backend,
)
from birdnet.acoustic.models.v3_0.splits import SPLIT_FROM
from birdnet.geo.inference.prediction_result import GeoPredictionResult
from birdnet.globals import (
  ACOUSTIC_MODEL_VERSION_V3_0,
  ACOUSTIC_MODEL_VERSIONS,
  GEO_MODEL_VERSION_V4_0,
  MODEL_BACKENDS,
  MODEL_PRECISIONS,
)
from birdnet.utils.downloads import ModelInfo, ensure_single_file_model
from birdnet.utils.label_manifest import LabelInput
from birdnet.utils.local_data import (
  get_birdnet_app_data_folder,
  get_lang_dir,
  get_model_path,
)
from birdnet.utils.species_lists import read_official_labels
from birdnet.utils.v3_labels import V3LabelDownloaderBase

_LABELS_DL_URL = (
  "https://zenodo.org/records/24362980/files/BirdNET+_V3.0_Global_12K_Labels.csv"
)
_LABELS_DL_SIZE = 8007144
_LABELS_DL_SHA256 = "88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640"
_DEFAULT_SEGMENT_SIZE_S = 3.0
_DEFAULT_SEGMENT_SIZE_SAMPLES = 96_000

# Columns of the label file, for the languages the acoustic and the geo 3.0
# model share. The file has more: ar, et, he, hu, it and ko.
_LANGUAGE_TO_COLUMN: dict[str, str] = {
  "bg": "common_name_bg",
  "ca": "common_name_ca",
  "cs": "common_name_cs",
  "cy": "common_name_cy",
  "da": "common_name_da",
  "de": "common_name_de",
  "en_us": "common_name",
  "es": "common_name_es",
  "es_ec": "common_name_es_EC",
  "es_es": "common_name_es_ES",
  "es_mx": "common_name_es_MX",
  "fa": "common_name_fa",
  "fi": "common_name_fi",
  "fr": "common_name_fr",
  "hr": "common_name_hr",
  "ja": "common_name_ja",
  "lt": "common_name_lt",
  "nl": "common_name_nl",
  "no": "common_name_no",
  "pl": "common_name_pl",
  "pt": "common_name_pt",
  "pt_pt": "common_name_pt_PT",
  "ru": "common_name_ru",
  "sk": "common_name_sk",
  "sr": "common_name_sr",
  "sv": "common_name_sv",
  "tr": "common_name_tr",
  "uk": "common_name_uk",
  "zh": "common_name_zh-CN",
}

# The label file leaves a regional column empty where only the base language
# names the class (6,401 of the 11,725 classes for pt_PT), so the base column is
# read there before the English name.
_FALLBACK_COLUMN: dict[str, str] = {
  "es_ec": "common_name_es",
  "es_es": "common_name_es",
  "es_mx": "common_name_es",
  "pt_pt": "common_name_pt",
  "zh": "common_name_zh",
}


def _acoustic_v3_0_base_dir() -> Path:
  return get_birdnet_app_data_folder() / "acoustic-models" / "v3.0"


# Named after the content, so an install of another version cannot overwrite
# this release's copy with its own and leave both re-downloading forever.
def _labels_raw_path() -> Path:
  return _acoustic_v3_0_base_dir() / f"labels_raw-{_LABELS_DL_SHA256[:12]}.csv"


def _legacy_labels_raw_path() -> Path:
  return _acoustic_v3_0_base_dir() / "labels_raw.csv"


def _setup_lock_dir() -> Path:
  return _acoustic_v3_0_base_dir() / ".labels_setup.lock"


# Identifies this generator in the manifest, so a directory written by the geo
# model could never be read as an acoustic one.
_GENERATOR_NAME = "acoustic_v3_0"
# Bump whenever a change would produce different <lang>.txt bytes from the same
# inputs - the parsing or the fallback columns here, or the fallback or line
# format in birdnet/utils/v3_labels.py, which is shared and so changes both
# models. The golden-digest test fails when the bytes generated from its fixture
# move; nothing forces this bump when its digests are updated.
_GENERATION_VERSION = 5

_REQUIRED_LABEL_COLUMNS = ("scientific_name", "common_name")


def _label_name(name: str) -> str:
  # A label is "<scientific name>_<common name>" and is split at its first
  # underscore, which a scientific name containing one would move. The common
  # name is treated alike, so a class named the same in both columns stays so.
  return name.replace("_", " ")


def _label_rows(labels_raw: bytes) -> list[dict[str, str]]:
  with io.StringIO(labels_raw.decode("utf-8-sig"), newline="") as f:
    reader = csv.DictReader(f)
    missing = [c for c in _REQUIRED_LABEL_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
      raise ValueError(
        "The acoustic model v3.0 label file has no column "
        f"{' or '.join(repr(c) for c in missing)}; its columns are "
        f"{reader.fieldnames}."
      )
    return list(reader)


class AcousticDownloaderBaseV3_0(V3LabelDownloaderBase):
  AVAILABLE_LANGUAGES: OrderedSet[str] = OrderedSet(_LANGUAGE_TO_COLUMN.keys())
  _generator_name = _GENERATOR_NAME
  _generation_version = _GENERATION_VERSION

  @classmethod
  def _labels_input(cls) -> LabelInput:
    return LabelInput(
      path=_labels_raw_path(),
      url=_LABELS_DL_URL,
      size=_LABELS_DL_SIZE,
      sha256=_LABELS_DL_SHA256,
    )

  # The label file carries every language's names itself, so it is the only
  # input: no taxonomy is downloaded or joined.
  @classmethod
  def _manifest_inputs(cls) -> dict[str, LabelInput]:
    return {"labels": cls._labels_input()}

  @classmethod
  def _ensure_taxonomy(cls) -> None:
    return None

  @classmethod
  def _languages(cls) -> dict[str, str]:
    return _LANGUAGE_TO_COLUMN

  @classmethod
  def _fallback_columns(cls) -> dict[str, str]:
    return _FALLBACK_COLUMN

  @classmethod
  def _labels_lock_dir(cls) -> Path:
    return _setup_lock_dir()

  @classmethod
  def _legacy_labels_path(cls) -> Path:
    return _legacy_labels_raw_path()

  @classmethod
  def _display_name(cls) -> str:
    return "acoustic model v3.0"

  @classmethod
  def _parse_labels(cls, labels_raw: bytes) -> list[tuple[str, str, str]]:
    species_order: list[tuple[str, str, str]] = []
    # Keyed by the row's position: the names of a class are in its own row.
    for position, row in enumerate(_label_rows(labels_raw)):
      sci_name = (row.get("scientific_name") or "").strip()
      en_us_name = (row.get("common_name") or "").strip()
      if not sci_name and not en_us_name:
        continue
      # A class with one name only keeps its line under that name: dropping
      # it would shift every later class.
      sci_name = sci_name or en_us_name
      en_us_name = en_us_name or sci_name
      species_order.append(
        (str(position), _label_name(sci_name), _label_name(en_us_name))
      )
    return species_order

  @classmethod
  def _index_names(
    cls, read_bytes: dict[str, bytes], species: list[tuple[str, str, str]]
  ) -> dict[str, dict[str, str]]:
    # A row shorter or longer than the header holds a None or a list.
    return {
      str(position): {
        column: _label_name(name)
        for column, name in row.items()
        if isinstance(name, str)
      }
      for position, row in enumerate(_label_rows(read_bytes["labels"]))
    }


class _AcousticSingleFileDownloaderV3_0(AcousticDownloaderBaseV3_0):
  """Shared logic of the single-file acoustic 3.0 downloads (tf, onnx, pt).

  A subclass names its backend and its precision table; the paths, the
  availability check and the download follow from those two.
  """

  _backend: ClassVar[MODEL_BACKENDS]
  _models: ClassVar[dict[MODEL_PRECISIONS, ModelInfo]]

  @classmethod
  def _get_lang_dir(cls) -> Path:
    return get_lang_dir("acoustic", "3.0", cls._backend)

  @classmethod
  def _get_paths(cls, precision: MODEL_PRECISIONS) -> tuple[Path, Path]:
    model_path = get_model_path(
      "acoustic",
      "3.0",
      cls._backend,
      precision,
      content_tag=cls._models[precision].content_tag,
    )
    return model_path, cls._get_lang_dir()

  @classmethod
  def _check_acoustic_model_available(cls, precision: MODEL_PRECISIONS) -> bool:
    model_path, lang_dir = cls._get_paths(precision)
    if not model_path.is_file():
      return False
    if model_path.stat().st_size != cls._models[precision].file_size:
      return False
    if not lang_dir.is_dir():
      return False
    return all((lang_dir / f"{lang}.txt").is_file() for lang in cls.AVAILABLE_LANGUAGES)

  @classmethod
  def _download_model(cls, precision: MODEL_PRECISIONS) -> None:
    model_path, _lang_dir = cls._get_paths(precision)
    ensure_single_file_model(
      cls._models[precision],
      model_path,
      legacy_path=get_model_path("acoustic", "3.0", cls._backend, precision),
      description=f"Downloading acoustic model v3.0 ({cls._backend}, {precision})",
    )

  @classmethod
  def get_model_path_and_labels(
    cls, lang: str, precision: MODEL_PRECISIONS
  ) -> tuple[Path, OrderedSet[str]]:
    if precision not in cls._models:
      raise ValueError(
        f"Unsupported model precision for acoustic {cls._backend} model: "
        f"{precision}. Currently supported precisions are: {', '.join(cls._models)}."
      )
    assert lang in cls.AVAILABLE_LANGUAGES

    cls.ensure_labels_available()
    if not cls._check_acoustic_model_available(precision):
      cls._download_model(precision)
    assert cls._check_acoustic_model_available(precision)

    model_path, _ = cls._get_paths(precision)
    lang_file = cls.get_lang_file(lang)
    if not lang_file.is_file():
      raise ValueError(f"Language does not exist: {lang}")

    labels = read_official_labels(
      lang_file, AcousticModelV3_0.get_n_classes(), "acoustic model v3.0"
    )
    return model_path, labels


class AcousticModelV3_0(AcousticModelBase):
  """The BirdNET 3.0 acoustic model.

  It identifies 11,725 classes: 11,709 animal species and 16 sound classes that are not
  animals, such as engine, siren and music. It analyzes audio at 32 kHz, resampling
  every input to that rate, in segments of 3.0 s by default; the ``segment_size_s`` of
  the analysis methods selects another length on the ``tf``, ``onnx`` and ``pt``
  backends. Its embeddings are 1,280 values wide. The classmethods ``get_n_classes()``,
  ``get_segment_size_s()``, ``get_sample_rate()`` and ``get_embeddings_dim()`` return
  these values without loading the model.

  Get an instance from :func:`birdnet.load`, for example
  ``birdnet.load("acoustic", "3.0", "onnx")``, with the ``tf``, ``pb``, ``pt`` or
  ``onnx`` backend. A custom classifier trained on BirdNET 3.0 loads into this class
  with :func:`birdnet.load_custom`: it brings its own labels, and its class count is
  then ``n_species``, not ``get_n_classes()``.

  The official exports apply the sigmoid inside the model graph, so their outputs are
  scores between 0 and 1. birdnet assumes the same of a custom classifier trained on
  BirdNET 3.0 and does not check it.

  .. versionchanged:: 1.4.0
     Importable as ``birdnet.AcousticModelV3_0``.

  .. versionchanged:: 1.5.0
     The model is the final release of BirdNET 3.0. It replaces the preview, which had
     11,560 classes in another order, so class indices, labels, scores and embeddings
     differ.
  """

  @classmethod
  @final
  def get_version(cls) -> ACOUSTIC_MODEL_VERSIONS:
    """Return ``"3.0"``, the version of BirdNET 3.0.

    The results of the model record it as ``model_version``.
    """
    return ACOUSTIC_MODEL_VERSION_V3_0

  @classmethod
  @final
  def get_sig_fmin(cls) -> int:
    return 0

  @classmethod
  @final
  def get_sig_fmax(cls) -> int:
    return 15_000

  @classmethod
  @final
  def get_sample_rate(cls) -> int:
    return 32_000

  @classmethod
  @final
  def get_segment_size_s(cls) -> float:
    """Return the default length, in seconds, of the segments analyzed.

    The ``segment_size_s`` of the analysis methods selects another length.
    """
    return _DEFAULT_SEGMENT_SIZE_S

  @classmethod
  @final
  def get_segment_size_samples(cls) -> int:
    """Return the default length of a segment in samples at ``get_sample_rate()``.

    The ``segment_size_s`` of the analysis methods selects another length.
    """
    return _DEFAULT_SEGMENT_SIZE_SAMPLES

  @classmethod
  @final
  def get_embeddings_dim(cls) -> int:
    return 1280

  @classmethod
  @final
  def get_n_classes(cls) -> int:
    """Return the number of classes of the official 3.0 output, 11,725.

    11,709 animal species (birds, insects, amphibians, mammals, fish, reptiles and one
    spider), plus 16 sound classes that are not animals, such as engine, siren and
    music.

    .. versionadded:: 1.4.0
    """
    return 11_725

  def species_list_for(self, prediction: GeoPredictionResult, /) -> set[str]:
    """Return the labels of this model's classes that a geo 4.0 prediction keeps.

    The set to pass as ``custom_species_list``, to restrict an analysis to the species
    expected at the place and week of a recording. A class is kept when the prediction
    keeps its species, matched by the scientific name before the first ``_`` of a
    label, so the two models can be loaded in different languages. Some classes were
    trained on a species that the geo model divides into several, such as one split
    since; such a class is also kept when the prediction keeps one of those that the
    model has no class of its own for: in Utah the geo 4.0 model keeps
    ``Cistothorus paludicola_Western Marsh Wren``, which BirdNET 3.0 hears as
    ``Cistothorus palustris_Eastern Marsh Wren``, its only Marsh Wren class. A class
    that the geo model has no species for is never kept: the 16 sound classes and 54 of
    the 11,709 species of the official model.

    The set is empty when the prediction keeps none of the model's species, and an
    empty ``custom_species_list`` restricts nothing: the model then keeps every class,
    so check for it before you pass the set. A custom classifier's labels are matched
    the same way.

    Args:
      prediction: A result of the geo 4.0 model, from its ``predict`` or from
        :meth:`birdnet.GeoPredictionSession.run`.

    Returns:
      set[str]: Labels of this model, from its ``species_list``.

    Raises:
      TypeError: ``prediction`` is not a :class:`birdnet.GeoPredictionResult`.
      ValueError: ``prediction`` is not a result of the geo 4.0 model.

    .. versionadded:: 1.8.0
    """
    if not isinstance(prediction, GeoPredictionResult):
      raise TypeError(
        f"prediction must be a GeoPredictionResult, not {type(prediction).__name__}."
      )
    if prediction.model_version != GEO_MODEL_VERSION_V4_0:
      raise ValueError(
        "species_list_for takes a prediction of the geo 4.0 model, not of the geo "
        f"{prediction.model_version} model."
      )
    by_name: dict[str, list[str]] = {}
    for label in self.species_list:
      by_name.setdefault(label.split("_", 1)[0], []).append(label)
    kept: set[str] = set()
    for label in prediction.species_list[~prediction.species_masked].tolist():
      name = label.split("_", 1)[0]
      if name not in by_name:
        name = SPLIT_FROM.get(name, name)
      kept.update(by_name.get(name, ()))
    return kept

  def encode_session(
    self,
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    max_n_files: int = 65_536,
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticEncodingSession:
    """Create an encoding session that keeps its processes running across analyses.

    Creating the session checks every parameter and settles the worker count, but starts
    no process. Use it in a ``with`` block: entering it starts the producer and worker
    processes, each worker with its own copy of the model, and leaving it stops them.
    Inside the block, the session's ``run`` analyzes files and its ``run_arrays``
    arrays, as often as needed, with the settings given here. Under the default
    ``spawn`` start method every process imports the main script again, so a script that
    uses the session needs the ``if __name__ == "__main__":`` guard.

    Args:
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Any ``onnx`` worker with several threads runs rows this way from its first batch
        with a row for every thread until the session ends, and an input of a single
        segment then runs on one thread (84 ms against 26 ms on 12 cores).
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      max_n_files: Most files one call of the session's ``run`` takes; it sizes the
        input indices in shared memory, and ``run`` raises a :exc:`RuntimeError` for
        more. ``run_arrays`` does not check it, but more arrays than that are not
        supported and can make the run fail.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFileEncodingResult` (a
        file that cannot be opened as audio is reported too, marked unprocessable), for
        example to save the result of each file for an analysis that can resume. Calls
        come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; ``run`` returns only after the last call has returned, and a callback
        that raises an :exc:`Exception` cancels the run. File inputs only: with it set,
        ``run_arrays`` raises a :exc:`RuntimeError`.
      keep_result: Whether the result of ``run`` holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and ``run`` returns a result that names the
        files, their durations and the unprocessable ones but has no segments. The
        run then holds the files in progress in memory, where it otherwise holds
        every file, each padded to the longest.

    Returns:
      The session, not started yet.

    Raises:
      ValueError: A parameter is out of range, or conflicts with another parameter or
        with the backend, such as a ``device`` other than ``"CPU"`` on the ``tf``
        backend. Also when the model has no embeddings: a Raven export, or a custom
        classifier file that :func:`birdnet.load_custom` inspected and found without
        them.
      TypeError: A parameter has the wrong type.
    """
    validate_batch_size_for_backend(batch_size, self.backend_type)
    validate_segment_size_for_backend(
      segment_size_s, self.get_sample_rate(), self.backend_type
    )
    return AcousticEncodingSession(
      species_list=self.species_list,
      model_path=self.model_path,
      model_segment_size_s=segment_size_s,
      model_sample_rate=self.get_sample_rate(),
      model_is_custom=self.is_custom_model,
      model_sig_fmin=self.get_sig_fmin(),
      model_sig_fmax=self.get_sig_fmax(),
      model_version=self.get_version(),
      model_backend_type=self.backend_type,
      model_backend_custom_kwargs=self.backend_kwargs,
      model_emb_dim=self.get_embeddings_dim(),
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=max_n_files,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    )

  def predict_session(
    self,
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    apply_sigmoid: bool = True,
    apply_softmax: bool = False,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    max_n_files: int = 65_536,
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticPredictionSession:
    """Create a prediction session that keeps its processes running across analyses.

    Creating the session checks every parameter and settles the worker count, but starts
    no process. Use it in a ``with`` block: entering it starts the producer and worker
    processes, each worker with its own copy of the model, and leaving it stops them.
    Inside the block, the session's ``run`` analyzes files and its ``run_arrays``
    arrays, as often as needed, with the settings given here. Under the default
    ``spawn`` start method every process imports the main script again, so a script that
    uses the session needs the ``if __name__ == "__main__":`` guard.

    Scores: the BirdNET 3.0 exports apply the sigmoid inside the model graph, and
    birdnet expects the same of a custom classifier trained on BirdNET 3.0. The scores
    therefore leave the model between 0 and 1, and the thresholds are scores with every
    option. ``apply_sigmoid=True`` (the default) returns them unchanged, without a
    second sigmoid, and so does ``apply_sigmoid=False``. A ``sigmoid_sensitivity`` other
    than 1.0 recovers the logits from the scores and applies the pipeline's sigmoid to
    them, as for a BirdNET 2.4 model; ``apply_sigmoid=False`` ignores it.
    ``apply_softmax=True`` raises a :exc:`ValueError`.

    .. versionchanged:: 1.3.0
       A ``sigmoid_sensitivity`` other than 1.0 applies to this model.

    Args:
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Any ``onnx`` worker with several threads runs rows this way from its first batch
        with a row for every thread until the session ends, and an input of a single
        segment then runs on one thread (84 ms against 26 ms on 12 cores).
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      apply_sigmoid: The BirdNET 3.0 exports apply the sigmoid inside the model graph,
        so ``False`` returns the model's scores unchanged, as does ``True`` (the
        default) at the default ``sigmoid_sensitivity`` of 1.0. ``False`` ignores
        ``sigmoid_sensitivity``.
      apply_softmax: Must stay ``False``: ``True`` raises a :exc:`ValueError`, because
        the logits recovered from the model's scores are infinite wherever a score
        saturates, which a softmax would turn into NaN.
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit, recovered
        from the model's scores, by ``10 * (sigmoid_sensitivity - 1)`` before the
        sigmoid: values above 1.0 raise the scores, values below lower them, and
        ``None`` means 1.0. Ignored with ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. A score between 0
        and 1, as the outputs of the official exports are; for a custom classifier that
        outputs logits, it is compared with those logits by default.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      max_n_files: Most files one call of the session's ``run`` takes; it sizes the
        input indices in shared memory, and ``run`` raises a :exc:`RuntimeError` for
        more. ``run_arrays`` does not check it, but more arrays than that are not
        supported and can make the run fail.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFilePredictionResult`
        (a file that cannot be opened as audio is reported too, marked unprocessable),
        for example to save the result of each file for an analysis that can resume.
        Calls come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; ``run`` returns only after the last call has returned, and a callback
        that raises an :exc:`Exception` cancels the run. File inputs only: with it set,
        ``run_arrays`` raises a :exc:`RuntimeError`.
      keep_result: Whether the result of ``run`` holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and ``run`` returns a result that names the
        files, their durations and the unprocessable ones but has no segments. The
        run then holds the files in progress in memory, where it otherwise holds
        every file, each padded to the longest.

    Returns:
      The session, not started yet.

    Raises:
      ValueError: A parameter is out of range, or conflicts with another parameter or
        with the backend, such as a ``device`` other than ``"CPU"`` on the ``tf``
        backend.
      TypeError: A parameter has the wrong type.
    """
    validate_batch_size_for_backend(batch_size, self.backend_type)
    validate_segment_size_for_backend(
      segment_size_s, self.get_sample_rate(), self.backend_type
    )
    apply_sigmoid, sigmoid_sensitivity = resolve_in_graph_sigmoid_options(
      apply_sigmoid, apply_softmax, sigmoid_sensitivity, "acoustic V3.0 models"
    )
    return AcousticPredictionSession(
      species_list=self.species_list,
      model_path=self.model_path,
      model_segment_size_s=segment_size_s,
      model_sample_rate=self.get_sample_rate(),
      model_is_custom=self.is_custom_model,
      model_sig_fmin=self.get_sig_fmin(),
      model_sig_fmax=self.get_sig_fmax(),
      model_version=self.get_version(),
      model_backend_type=self.backend_type,
      model_backend_custom_kwargs=self.backend_kwargs,
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=max_n_files,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    )

  def encode(
    self,
    inp: Path | str | Iterable[Path | str],
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
    on_file_complete: Callable[[AcousticFileEncodingResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticFileEncodingResult:
    """Compute the embeddings of every segment of audio files.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``encode_session`` keeps the processes running for several analyses.

    Args:
      inp: An audio file, a folder, or an iterable of them, as ``str`` or ``Path``.
        Folders are searched recursively for files with a supported extension (WAV,
        FLAC, MP3, OGG and the other formats libsndfile reads; not AAC, M4A or WMA), and
        a file given directly must have one. The result lists each path once, made
        absolute and sorted, whatever the order of the inputs.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFileEncodingResult` (a
        file that cannot be opened as audio is reported too, marked unprocessable), for
        example to save the result of each file for an analysis that can resume. Calls
        come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; the method returns only after the last call has returned, and a
        callback that raises an :exc:`Exception` cancels the run.
      keep_result: Whether the returned result holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and the returned result names the files, their
        durations and the unprocessable ones but has no segments. The run then holds
        the files in progress in memory, where it otherwise holds every file, each
        padded to the longest.

    Returns:
      One embedding of ``get_embeddings_dim()`` values per segment of every file; the
      files in the order described under ``inp``. A file that cannot be opened as audio
      is marked unprocessable.

    Raises:
      ValueError: An input is not a ``str`` or ``Path``, does not exist or is not a
        supported audio file, no audio file is found, or a parameter is out of range, or
        conflicts with another parameter or with the backend, such as a ``device`` other
        than ``"CPU"`` on the ``tf`` backend. Also when the model has no embeddings: a
        Raven export, or a custom classifier file that :func:`birdnet.load_custom`
        inspected and found without them.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that the runtime cannot use. The message names
        the cause where it is known and points to the session log. On a Mac's GPU, also
        when the model does not start with CoreML, before any worker starts.
    """
    input_files = InferenceConfig.validate_input_files(inp)
    with self.encode_session(
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=len(input_files),
      segment_size_s=segment_size_s,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    ) as session:
      return session.run(input_files)

  def encode_arrays(
    self,
    inp: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]],
    /,
    *,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    speed: float = 1.0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    device: str | list[str] = "CPU",
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
  ) -> AcousticDataEncodingResult:
    """Compute the embeddings of every segment of audio arrays in memory.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``encode_session`` keeps the processes running for several analyses.

    Args:
      inp: One ``(audio, sample_rate)`` tuple, or a list or other iterable of them; a
        tuple is always read as a single input. The result keeps the order of the
        inputs. ``audio`` is a NumPy array of integers or floats with time on its first
        axis: 1-D, or 2-D as ``(samples, channels)`` with two or more channels, which
        are averaged. Integers are divided by the largest magnitude of their type
        (32,768 for ``int16``). ``sample_rate`` is a Python ``int`` in Hz, not a NumPy
        integer, and the audio is resampled to the model's sample rate.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.

    Returns:
      One embedding of ``get_embeddings_dim()`` values per segment of every array; the
      arrays in the order given.

    Raises:
      ValueError: An input is not an ``(audio, sample_rate)`` tuple, ``audio`` is not a
        NumPy array of integers or floats, ``sample_rate`` is not a positive ``int``, no
        input is given, or a parameter is out of range, or conflicts with another
        parameter or with the backend, such as a ``device`` other than ``"CPU"`` on the
        ``tf`` backend. Also when the model has no embeddings: a Raven export, or a
        custom classifier file that :func:`birdnet.load_custom` inspected and found
        without them.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that the runtime cannot use and for an array with
        more than two dimensions or with a single channel on its second axis. The
        message names the cause where it is known and points to the session log. On a
        Mac's GPU, also when the model does not start with CoreML, before any worker
        starts.
    """
    input_arrays = InferenceConfig.validate_input_audio(inp)
    with self.encode_session(
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      show_stats=show_stats,
      progress_callback=progress_callback,
      device=device,
      max_n_files=len(input_arrays),
      segment_size_s=segment_size_s,
    ) as session:
      return session.run_arrays(input_arrays)

  def predict(
    self,
    inp: Path | str | Iterable[Path | str],
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    speed: float = 1.0,
    apply_sigmoid: bool = True,
    apply_softmax: bool = False,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    device: str | list[str] = "CPU",
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
    on_file_complete: Callable[[AcousticFilePredictionResult], None] | None = None,
    keep_result: bool = True,
  ) -> AcousticFilePredictionResult:
    """Analyze audio files and return the best-scoring classes of each segment.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``predict_session`` keeps the processes running for several analyses.

    Scores: the BirdNET 3.0 exports apply the sigmoid inside the model graph, and
    birdnet expects the same of a custom classifier trained on BirdNET 3.0. The scores
    therefore leave the model between 0 and 1, and the thresholds are scores with every
    option. ``apply_sigmoid=True`` (the default) returns them unchanged, without a
    second sigmoid, and so does ``apply_sigmoid=False``. A ``sigmoid_sensitivity`` other
    than 1.0 recovers the logits from the scores and applies the pipeline's sigmoid to
    them, as for a BirdNET 2.4 model; ``apply_sigmoid=False`` ignores it.
    ``apply_softmax=True`` raises a :exc:`ValueError`.

    .. versionchanged:: 1.3.0
       A ``sigmoid_sensitivity`` other than 1.0 applies to this model.

    Args:
      inp: An audio file, a folder, or an iterable of them, as ``str`` or ``Path``.
        Folders are searched recursively for files with a supported extension (WAV,
        FLAC, MP3, OGG and the other formats libsndfile reads; not AAC, M4A or WMA), and
        a file given directly must have one. The result lists each path once, made
        absolute and sorted, whatever the order of the inputs.
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      apply_sigmoid: The BirdNET 3.0 exports apply the sigmoid inside the model graph,
        so ``False`` returns the model's scores unchanged, as does ``True`` (the
        default) at the default ``sigmoid_sensitivity`` of 1.0. ``False`` ignores
        ``sigmoid_sensitivity``.
      apply_softmax: Must stay ``False``: ``True`` raises a :exc:`ValueError`, because
        the logits recovered from the model's scores are infinite wherever a score
        saturates, which a softmax would turn into NaN.
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit, recovered
        from the model's scores, by ``10 * (sigmoid_sensitivity - 1)`` before the
        sigmoid: values above 1.0 raise the scores, values below lower them, and
        ``None`` means 1.0. Ignored with ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. A score between 0
        and 1, as the outputs of the official exports are; for a custom classifier that
        outputs logits, it is compared with those logits by default.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.
      on_file_complete: Function called once per input file, as soon as all its segments
        are processed, with a single-file :class:`birdnet.AcousticFilePredictionResult`
        (a file that cannot be opened as audio is reported too, marked unprocessable),
        for example to save the result of each file for an analysis that can resume.
        Calls come in the order the files finish, on a background thread of the calling
        process with a copy of the ``contextvars`` of the thread that starts the
        session; the method returns only after the last call has returned, and a
        callback that raises an :exc:`Exception` cancels the run.
      keep_result: Whether the returned result holds the segments of every file.
        ``False`` needs ``on_file_complete``: the segments of a file then exist only in
        the result its call receives, and the returned result names the files, their
        durations and the unprocessable ones but has no segments. The run then holds
        the files in progress in memory, where it otherwise holds every file, each
        padded to the longest.

    Returns:
      For every file and segment, up to ``top_k`` classes with their scores; the files
      in the order described under ``inp``. A file that cannot be opened as audio is
      marked unprocessable.

    Raises:
      ValueError: An input is not a ``str`` or ``Path``, does not exist or is not a
        supported audio file, no audio file is found, or a parameter is out of range, or
        conflicts with another parameter or with the backend, such as a ``device`` other
        than ``"CPU"`` on the ``tf`` backend.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that the runtime cannot use. The message names
        the cause where it is known and points to the session log. On a Mac's GPU, also
        when the model does not start with CoreML, before any worker starts.
    """
    input_files = InferenceConfig.validate_input_files(inp)
    with self.predict_session(
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      device=device,
      show_stats=show_stats,
      progress_callback=progress_callback,
      max_n_files=len(input_files),
      segment_size_s=segment_size_s,
      on_file_complete=on_file_complete,
      keep_result=keep_result,
    ) as session:
      return session.run(input_files)

  def predict_arrays(
    self,
    inp: tuple[npt.NDArray, int] | Iterable[tuple[npt.NDArray, int]],
    /,
    *,
    top_k: int | None = 5,
    n_producers: int = 1,
    n_workers: int | None = None,
    batch_size: int | None = None,
    prefetch_ratio: int = 1,
    overlap_duration_s: float = 0,
    bandpass_fmin: int = 0,
    bandpass_fmax: int = 15_000,
    speed: float = 1.0,
    apply_sigmoid: bool = True,
    apply_softmax: bool = False,
    sigmoid_sensitivity: float | None = 1.0,
    default_confidence_threshold: float | None = 0.1,
    custom_confidence_thresholds: dict[str, float] | None = None,
    custom_species_list: str | Path | Collection[str] | None = None,
    half_precision: bool = False,
    max_audio_duration_min: float | None = None,
    device: str | list[str] = "CPU",
    show_stats: Literal["minimal", "progress", "benchmark"] | None = None,
    progress_callback: Callable[[AcousticProgressStats], None] | None = None,
    segment_size_s: float = _DEFAULT_SEGMENT_SIZE_S,
  ) -> AcousticDataPredictionResult:
    """Analyze audio arrays and return the best-scoring classes of each segment.

    The call opens one session: it starts ``n_producers`` producer processes and
    ``n_workers`` worker processes, each worker with its own copy of the model, analyzes
    the inputs, and shuts down the processes before it returns, also when it raises.
    Under the default ``spawn`` start method every process imports the main script
    again, so a script that calls it needs the ``if __name__ == "__main__":`` guard.
    ``predict_session`` keeps the processes running for several analyses.

    Scores: the BirdNET 3.0 exports apply the sigmoid inside the model graph, and
    birdnet expects the same of a custom classifier trained on BirdNET 3.0. The scores
    therefore leave the model between 0 and 1, and the thresholds are scores with every
    option. ``apply_sigmoid=True`` (the default) returns them unchanged, without a
    second sigmoid, and so does ``apply_sigmoid=False``. A ``sigmoid_sensitivity`` other
    than 1.0 recovers the logits from the scores and applies the pipeline's sigmoid to
    them, as for a BirdNET 2.4 model; ``apply_sigmoid=False`` ignores it.
    ``apply_softmax=True`` raises a :exc:`ValueError`.

    .. versionchanged:: 1.3.0
       A ``sigmoid_sensitivity`` other than 1.0 applies to this model.

    Args:
      inp: One ``(audio, sample_rate)`` tuple, or a list or other iterable of them; a
        tuple is always read as a single input. The result keeps the order of the
        inputs. ``audio`` is a NumPy array of integers or floats with time on its first
        axis: 1-D, or 2-D as ``(samples, channels)`` with two or more channels, which
        are averaged. Integers are divided by the largest magnitude of their type
        (32,768 for ``int16``). ``sample_rate`` is a Python ``int`` in Hz, not a NumPy
        integer, and the audio is resampled to the model's sample rate.
      top_k: Number of classes kept per segment, those with the highest scores among the
        classes that pass the thresholds and ``custom_species_list``; ``None`` keeps
        all. A number must lie between 1 and the model's number of classes, so the
        default 5 raises a :exc:`ValueError` for a custom classifier with fewer. The
        slots along the last axis of the result are in no particular order, also with
        ``None``, and slots without a class that passes are masked.
      n_producers: Number of producer processes, which read the inputs, cut them into
        segments and resample each segment to the model's sample rate; at most the
        number of logical CPU cores. Each input goes to one producer, so more than one
        helps only with several inputs.
      n_workers: Number of worker processes, each with its own copy of the model; at
        most the number of logical CPU cores. ``None`` starts as many as there are
        physical CPU cores, or fewer when the memory available to this process (a cgroup
        limit included) would not hold them, one per entry of a ``device`` list, and one
        on a Mac's GPU; the decision is logged at INFO on the ``birdnet`` logger, which
        shows nothing until a handler is added to it
        (:func:`birdnet.get_package_logger`). Pass a number to meet a scheduler or
        container limit, or for a GPU: every worker loads the model into its memory,
        which the estimate does not know. With the ``onnx`` backend on a CPU, ``None``
        starts half the physical cores, with two threads per worker, where the memory
        holds only a few workers more than that: with one thread each they would leave
        cores idle. With a ``batch_size`` of 8 segments per physical core or more it
        starts one worker on a machine with up to 12 cores: that worker runs a row of
        the batch on every core, on one copy of the model, within 3 % of the speed of
        a worker per core where it was measured. Pass ``n_workers=1`` to choose it
        with a smaller batch, where it was up to 6 % slower, or on more cores, where
        it was not measured.
        Fewer workers or a smaller ``batch_size`` lower the peak memory and so the
        chance that the operating system kills a worker, which the pipeline then reports
        as an error naming it, in the cases it guards against.
      batch_size: Number of segments per batch, 1 or more: the producers group the
        segments into batches of this size, and a worker runs one batch at a time.
        ``None`` means 1, or 8 on a Mac's GPU. The ``tf`` and ``pb`` exports, official
        and custom, take 1 only and raise a :exc:`ValueError` for more, while ``onnx``
        and ``pt`` take any number. The shared memory between producers and workers and
        the memory of each worker grow with it.
      prefetch_ratio: Batches per worker that the producers may prepare ahead, 0 or
        more: the shared memory between producers and workers holds
        ``n_workers * (1 + prefetch_ratio)`` batches.
      overlap_duration_s: Overlap of consecutive segments in seconds, from 0 up to but
        not including the segment length. Consecutive segments start
        ``(segment length - overlap_duration_s) * speed`` seconds of the recording
        apart.
      bandpass_fmin: Lower edge in Hz of a fifth-order Butterworth filter applied to
        every segment after resampling: an integer from ``get_sig_fmin()``, below
        ``bandpass_fmax``. Above ``get_sig_fmin()`` it removes lower frequencies; with
        both edges at their defaults no filter runs.
      bandpass_fmax: Upper edge in Hz of that filter: an integer up to
        ``get_sig_fmax()``. Below ``get_sig_fmax()`` it removes higher frequencies.
      speed: Factor by which the recording is sped up before the analysis, from 0.01 to
        100. Each segment covers ``segment length * speed`` seconds of the recording,
        stretched or compressed to the segment length: values below 1 slow the audio
        down and lower its pitch by that factor, values above 1 speed it up and raise
        it. Times in the result stay in seconds of the recording.
      apply_sigmoid: The BirdNET 3.0 exports apply the sigmoid inside the model graph,
        so ``False`` returns the model's scores unchanged, as does ``True`` (the
        default) at the default ``sigmoid_sensitivity`` of 1.0. ``False`` ignores
        ``sigmoid_sensitivity``.
      apply_softmax: Must stay ``False``: ``True`` raises a :exc:`ValueError`, because
        the logits recovered from the model's scores are infinite wherever a score
        saturates, which a softmax would turn into NaN.
      sigmoid_sensitivity: A number from 0.5 to 1.5 that shifts each logit, recovered
        from the model's scores, by ``10 * (sigmoid_sensitivity - 1)`` before the
        sigmoid: values above 1.0 raise the scores, values below lower them, and
        ``None`` means 1.0. Ignored with ``apply_sigmoid=False``.
      default_confidence_threshold: Lowest score a class needs in a segment to be kept;
        a score equal to it is kept, and ``None`` keeps every score. A score between 0
        and 1, as the outputs of the official exports are; for a custom classifier that
        outputs logits, it is compared with those logits by default.
      custom_confidence_thresholds: Thresholds for single classes, which replace
        ``default_confidence_threshold`` for them: a dict from label, as in the model's
        ``species_list``, to threshold, in the units of the default threshold. They
        apply also when ``default_confidence_threshold`` is ``None``; a label the model
        does not have raises a :exc:`ValueError`.
      custom_species_list: Classes to keep in the result, the others masked: a ``str``
        or ``Path`` is always the path of a UTF-8 text file with one label per line (a
        file named ``label_names.csv`` is read as a Raven label file), any other
        collection holds the labels. Each label must match one in the model's
        ``species_list`` exactly, or a :exc:`ValueError` is raised. An empty collection
        keeps every class; an empty file raises a :exc:`ValueError`.
      half_precision: Cast the model's outputs to float16 after inference; inference
        itself runs at the model's precision.
      max_audio_duration_min: Longest single input, in minutes, the segment indices are
        sized for; a limit selects a smaller integer type for them, and ``None`` sizes
        them for any length. The run fails at an input with more segments than they can
        hold.
      device: Where each worker runs the model: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``), or a list with one such entry per
        worker, which sets the worker count when ``n_workers`` is ``None``. The ``tf``
        backend runs on the CPU only. Experimental: on a Mac with Apple silicon,
        ``"GPU"`` runs the official ``onnx`` ``fp32`` model through CoreML, with 3.0 s
        segments only (tested on an M1 with macOS 15). On a Mac, an ``onnx`` GPU request
        that CoreML cannot run raises a :exc:`ValueError`. On ``pb`` and ``pt``, and on
        ``onnx`` elsewhere, the runtime looks for a GPU only when a worker loads the
        model, so a GPU it cannot use fails the run with a :exc:`RuntimeError`.
      show_stats: What birdnet reports about each run: ``None`` nothing; ``"minimal"`` a
        summary, printed to stdout when the run ends; ``"progress"`` the same summary,
        and a process that tracks the progress for ``progress_callback`` (nothing is
        printed during the run); ``"benchmark"`` tracks the progress too, writes the
        statistics, the session log and the result of each run to a new folder under
        ``acoustic-benchmarks`` in birdnet's app data folder, and prints a longer
        summary with their paths.
      progress_callback: Function called with a :class:`birdnet.AcousticProgressStats`
        at most about once a second during a run, and once more with ``finished`` set
        when the run completes; a cancelled or failed run can end without that update.
        It needs ``show_stats`` ``"progress"`` or ``"benchmark"``, otherwise a
        :exc:`ValueError` is raised. It runs on a background thread of the calling
        process, not in a worker process, with a copy of the ``contextvars`` of the
        thread that starts the session, and a callback that raises cancels the run.
      segment_size_s: Length in seconds of the segments passed to the model, a
        positive, finite number. The official ``tf``, ``onnx`` and ``pt`` exports take
        lengths other than the default 3.0 s; one too short for the model, such as
        0.01 s, fails during the run. The ``pb`` export, a Raven export, a custom
        TFLite file that fixes its input to 3.0 s and a Mac's GPU take 3.0 s only and
        raise a :exc:`ValueError` for another length, except such a TFLite file loaded
        with ``check_validity=False`` and an explicit version, which fails during the
        run instead. ``overlap_duration_s`` must be smaller.

    Returns:
      For every array and segment, up to ``top_k`` classes with their scores; the arrays
      in the order given.

    Raises:
      ValueError: An input is not an ``(audio, sample_rate)`` tuple, ``audio`` is not a
        NumPy array of integers or floats, ``sample_rate`` is not a positive ``int``, no
        input is given, or a parameter is out of range, or conflicts with another
        parameter or with the backend, such as a ``device`` other than ``"CPU"`` on the
        ``tf`` backend.
      TypeError: A parameter has the wrong type.
      RuntimeError: The run failed or was cancelled: a pipeline process or a callback
        raised or died, also for a GPU that the runtime cannot use and for an array with
        more than two dimensions or with a single channel on its second axis. The
        message names the cause where it is known and points to the session log. On a
        Mac's GPU, also when the model does not start with CoreML, before any worker
        starts.
    """
    input_arrays = InferenceConfig.validate_input_audio(inp)
    with self.predict_session(
      top_k=top_k,
      n_producers=n_producers,
      n_workers=n_workers,
      batch_size=batch_size,
      prefetch_ratio=prefetch_ratio,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      bandpass_fmin=bandpass_fmin,
      bandpass_fmax=bandpass_fmax,
      apply_sigmoid=apply_sigmoid,
      apply_softmax=apply_softmax,
      sigmoid_sensitivity=sigmoid_sensitivity,
      default_confidence_threshold=default_confidence_threshold,
      custom_confidence_thresholds=custom_confidence_thresholds,
      custom_species_list=custom_species_list,
      half_precision=half_precision,
      max_audio_duration_min=max_audio_duration_min,
      device=device,
      show_stats=show_stats,
      progress_callback=progress_callback,
      max_n_files=len(input_arrays),
      segment_size_s=segment_size_s,
    ) as session:
      return session.run_arrays(input_arrays)
