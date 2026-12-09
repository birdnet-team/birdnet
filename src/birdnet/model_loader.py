"""Module for loading models.
Provides functions to load official and custom models.
"""

import platform
import sys
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

from birdnet.acoustic.models.custom_tflite import (
  LEGACY_V2_4_PREDICTION_INDICES,
  CustomTFLiteInfo,
)
from birdnet.acoustic.models.perch_v2.model import AcousticModelPerchV2
from birdnet.acoustic.models.perch_v2.pb import (
  AcousticPBBackendFP32PerchV2,
  AcousticPBDownloaderPerchV2,
  check_tf_version_for_perch_v2,
)
from birdnet.acoustic.models.v2_4.model import (
  AcousticModelV2_4,
)
from birdnet.acoustic.models.v2_4.pb import (
  AcousticPBBackendFP32V2_4,
  AcousticPBDownloaderV2_4,
  AcousticRavenBackendFP32V2_4,
)
from birdnet.acoustic.models.v2_4.tf import (
  AcousticTFBackendCustomNoEmbeddingsV2_4,
  AcousticTFBackendCustomV2_4,
  AcousticTFBackendFP16V2_4,
  AcousticTFBackendFP32V2_4,
  AcousticTFBackendInt8V2_4,
  AcousticTFDownloaderV2_4,
)
from birdnet.acoustic.models.v3_0.model import (
  AcousticModelV3_0,
)
from birdnet.acoustic.models.v3_0.onnx import (
  AcousticOnnxBackendFP16V3_0,
  AcousticOnnxBackendFP32V3_0,
  AcousticOnnxDownloaderV3_0,
)
from birdnet.acoustic.models.v3_0.pb import (
  AcousticPBBackendFP32V3_0,
  AcousticPBDownloaderV3_0,
  AcousticRavenBackendFP32V3_0,
)
from birdnet.acoustic.models.v3_0.pt import (
  AcousticPTBackendFP32V3_0,
  AcousticPTDownloaderV3_0,
)
from birdnet.acoustic.models.v3_0.tf import (
  AcousticTFBackendCustomFixedInputFP16V3_0,
  AcousticTFBackendCustomFixedInputNoEmbeddingsFP16V3_0,
  AcousticTFBackendCustomFixedInputNoEmbeddingsV3_0,
  AcousticTFBackendCustomFixedInputV3_0,
  AcousticTFBackendCustomFP16V3_0,
  AcousticTFBackendCustomNoEmbeddingsFP16V3_0,
  AcousticTFBackendCustomNoEmbeddingsV3_0,
  AcousticTFBackendCustomV3_0,
  AcousticTFBackendFP16V3_0,
  AcousticTFBackendFP32V3_0,
  AcousticTFDownloaderV3_0,
)
from birdnet.core.backends import (
  TF_BACKEND_LIB_ARG,
  BackendLoader,
  VersionedAcousticBackendProtocol,
  VersionedGeoBackendProtocol,
  check_is_intel_macos,
  litert_installed,
  onnxruntime_install_problem,
  onnxruntime_installed,
  tf_installed,
  torch_installed,
)
from birdnet.core.base import ModelBase
from birdnet.geo.models.v2_4.model import (
  GeoModelV2_4,
)
from birdnet.geo.models.v2_4.pb import GeoPBBackendFP32V2_4, GeoPBDownloaderV2_4
from birdnet.geo.models.v2_4.tf import (
  GeoTFBackendFP32V2_4,
  GeoTFDownloaderV2_4,
)
from birdnet.geo.models.v3_0.model import (
  GeoModelV3_0,
)
from birdnet.geo.models.v3_0.onnx import (
  GeoOnnxBackendFP16V3_0,
  GeoOnnxBackendFP32V3_0,
  GeoOnnxDownloaderV3_0,
)
from birdnet.geo.models.v3_0.pb import GeoPBBackendFP32V3_0, GeoPBDownloaderV3_0
from birdnet.geo.models.v3_0.pt import GeoPTBackendFP32V3_0, GeoPTDownloaderV3_0
from birdnet.geo.models.v3_0.tf import (
  GeoTFBackendFP16V3_0,
  GeoTFBackendFP32V3_0,
  GeoTFBackendInt8V3_0,
  GeoTFDownloaderV3_0,
  check_tf_library_for_v3_0,  # noqa: F401  # importable from here
  check_tf_runtime_compatibility_for_v3_0,
  supported_tf_unavailable_on,
  supported_tf_versions_for_v3_0,
)
from birdnet.geo.models.v4_0.model import (
  GeoModelV4_0,
)
from birdnet.geo.models.v4_0.onnx import (
  GeoOnnxBackendFP16V4_0,
  GeoOnnxBackendFP32V4_0,
  GeoOnnxBackendInt8V4_0,
  GeoOnnxDownloaderV4_0,
)
from birdnet.geo.models.v4_0.pb import GeoPBBackendFP32V4_0, GeoPBDownloaderV4_0
from birdnet.geo.models.v4_0.pt import GeoPTBackendFP32V4_0, GeoPTDownloaderV4_0
from birdnet.geo.models.v4_0.tf import (
  GeoTFBackendFP16V4_0,
  GeoTFBackendFP32V4_0,
  GeoTFDownloaderV4_0,
)
from birdnet.globals import (
  ACOUSTIC_MODEL_VERSION_AUTO,
  ACOUSTIC_MODEL_VERSION_V2_4,
  ACOUSTIC_MODEL_VERSION_V3_0,
  ACOUSTIC_MODEL_VERSIONS,
  CUSTOM_CLASSIFIER_REPLACE,
  CUSTOM_CLASSIFIER_TF_TYPE_PARAM,
  CUSTOM_CLASSIFIER_TYPES,
  CUSTOM_PB_IS_RAVEN_DEFAULT,
  CUSTOM_PB_IS_RAVEN_DEFAULT_V3_0,
  CUSTOM_PB_IS_RAVEN_PARAM,
  GEO_MODEL_VERSION_V2_4,
  GEO_MODEL_VERSION_V3_0,
  GEO_MODEL_VERSION_V4_0,
  GEO_MODEL_VERSIONS,
  LIBRARY_LITERT,
  LIBRARY_TF_DEFAULT,
  LIBRARY_TF_PARAM,
  LIBRARY_TFLITE,
  LIBRARY_TYPES,
  MODEL_BACKEND_ONNX,
  MODEL_BACKEND_PB,
  MODEL_BACKEND_PT,
  MODEL_BACKEND_TF,
  MODEL_BACKENDS,
  MODEL_LANGUAGE_EN_US,
  MODEL_LANGUAGES_V2_4,
  MODEL_LANGUAGES_V3_0,
  MODEL_PRECISION_FP16,
  MODEL_PRECISION_FP32,
  MODEL_PRECISION_INT8,
  MODEL_PRECISIONS,
  MODEL_TYPE_ACOUSTIC,
  MODEL_TYPE_GEO,
  MODEL_TYPES,
  VALID_ACOUSTIC_MODEL_VERSIONS,
  VALID_CUSTOM_CLASSIFIER_TYPES,
  VALID_GEO_MODEL_VERSIONS,
  VALID_LIBRARY_TYPES,
  VALID_MODEL_BACKENDS,
  VALID_MODEL_LANGUAGES_V2_4,
  VALID_MODEL_LANGUAGES_V3_0,
  VALID_MODEL_PRECISIONS,
  VALID_MODEL_TYPES,
)
from birdnet.utils.downloads import check_protobuf_model_files_exist
from birdnet.utils.species_lists import validate_species_list

# (base version, precision, file exposes embeddings, file fixes the input length)
# -> backend of a custom TFLite classifier. The backend resolves the tensors from
# the file itself.
_CUSTOM_TFLITE_BACKENDS: dict[
  tuple[str, str, bool, bool], type[VersionedAcousticBackendProtocol]
] = {
  (ACOUSTIC_MODEL_VERSION_V2_4, MODEL_PRECISION_FP32, True, False): (
    AcousticTFBackendCustomV2_4
  ),
  (ACOUSTIC_MODEL_VERSION_V2_4, MODEL_PRECISION_FP32, False, False): (
    AcousticTFBackendCustomNoEmbeddingsV2_4
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP32, True, False): (
    AcousticTFBackendCustomV3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP32, False, False): (
    AcousticTFBackendCustomNoEmbeddingsV3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP16, True, False): (
    AcousticTFBackendCustomFP16V3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP16, False, False): (
    AcousticTFBackendCustomNoEmbeddingsFP16V3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP32, True, True): (
    AcousticTFBackendCustomFixedInputV3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP32, False, True): (
    AcousticTFBackendCustomFixedInputNoEmbeddingsV3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP16, True, True): (
    AcousticTFBackendCustomFixedInputFP16V3_0
  ),
  (ACOUSTIC_MODEL_VERSION_V3_0, MODEL_PRECISION_FP16, False, True): (
    AcousticTFBackendCustomFixedInputNoEmbeddingsFP16V3_0
  ),
}


def _validate_model_type(model_type: Any) -> MODEL_TYPES:  # noqa: ANN401
  if model_type not in VALID_MODEL_TYPES:
    raise ValueError(
      f"Unknown model type: {model_type}. "
      f"Supported types are: {', '.join(VALID_MODEL_TYPES)}."
    )
  return cast(MODEL_TYPES, model_type)


def _validate_acoustic_model_version(version: Any) -> ACOUSTIC_MODEL_VERSIONS:  # noqa: ANN401
  if version not in VALID_ACOUSTIC_MODEL_VERSIONS:
    raise ValueError(
      f"Unsupported model version: {version}. "
      f"Available versions are: {', '.join(VALID_ACOUSTIC_MODEL_VERSIONS)}."
    )
  return cast(ACOUSTIC_MODEL_VERSIONS, version)


def _validate_geo_model_version(version: Any) -> GEO_MODEL_VERSIONS:  # noqa: ANN401
  if version not in VALID_GEO_MODEL_VERSIONS:
    raise ValueError(
      f"Unsupported model version: {version}. "
      f"Available versions are: {', '.join(VALID_GEO_MODEL_VERSIONS)}."
    )
  return cast(GEO_MODEL_VERSIONS, version)


def _validate_backend(backend: Any) -> MODEL_BACKENDS:  # noqa: ANN401
  if backend not in VALID_MODEL_BACKENDS:
    raise ValueError(
      f"Unknown model backend: {backend}. "
      f"Available backends are: {', '.join(VALID_MODEL_BACKENDS)}."
    )
  return cast(MODEL_BACKENDS, backend)


def _validate_precision(precision: Any) -> MODEL_PRECISIONS:  # noqa: ANN401
  if precision not in VALID_MODEL_PRECISIONS:
    raise ValueError(
      f"Unsupported model precision: {precision}. "
      f"Currently supported precisions: {', '.join(VALID_MODEL_PRECISIONS)}."
    )
  return cast(MODEL_PRECISIONS, precision)


def _validate_language_v2_4(lang: Any) -> MODEL_LANGUAGES_V2_4:  # noqa: ANN401
  if lang not in VALID_MODEL_LANGUAGES_V2_4:
    raise ValueError(
      f"Language '{lang}' is not supported by model v2.4. "
      f"Available languages are: {', '.join(VALID_MODEL_LANGUAGES_V2_4)}."
    )
  return cast(MODEL_LANGUAGES_V2_4, lang)


def _validate_language_v3_0(lang: Any) -> MODEL_LANGUAGES_V3_0:  # noqa: ANN401
  if lang not in VALID_MODEL_LANGUAGES_V3_0:
    raise ValueError(
      f"Language '{lang}' is not supported by model v3.0. "
      f"Available languages are: {', '.join(VALID_MODEL_LANGUAGES_V3_0)}."
    )
  return cast(MODEL_LANGUAGES_V3_0, lang)


def _validate_language_v4_0(lang: Any) -> MODEL_LANGUAGES_V3_0:  # noqa: ANN401
  # The geo 4.0 model takes the languages of the 3.0 models.
  if lang not in VALID_MODEL_LANGUAGES_V3_0:
    raise ValueError(
      f"Language '{lang}' is not supported by model v4.0. "
      f"Available languages are: {', '.join(VALID_MODEL_LANGUAGES_V3_0)}."
    )
  return cast(MODEL_LANGUAGES_V3_0, lang)


def _validate_species_list_path(species_list: Any | PathLike[Any]) -> Path:  # noqa: ANN401
  species_list = Path(species_list)
  if not species_list.is_file():
    raise ValueError(f"Species list file '{species_list.absolute()}' does not exist!")
  return species_list


def _validate_path(path: Any) -> Path:  # noqa: ANN401
  path = Path(path)
  if not path.exists():
    raise ValueError(f"Path '{path.absolute()}' does not exist!")
  return path


def _validate_pb_model_folder(folder_path: Any) -> Path:  # noqa: ANN401
  path = Path(folder_path)
  if not path.is_dir():
    raise ValueError(f"Model folder '{path.absolute()}' does not exist!")
  if not check_protobuf_model_files_exist(path):
    raise ValueError(
      f"Model folder '{path.absolute()}' does not contain valid protobuf model files!"
    )
  return path


def _validate_tf_file(model_path: Any) -> Path:  # noqa: ANN401
  path = Path(model_path)
  if not path.is_file():
    raise ValueError(f"Model file '{path.absolute()}' does not exist!")
  if not path.suffix == ".tflite":
    raise ValueError(
      f"Model file '{path.absolute()}' is not a valid TFLite model file!"
    )
  return path


def _validate_pt_file(model_path: Any) -> Path:  # noqa: ANN401
  path = Path(model_path)
  if not path.is_file():
    raise ValueError(f"Model file '{path.absolute()}' does not exist!")
  if path.suffix != ".pt":
    raise ValueError(f"Model file '{path.absolute()}' is not a valid PT model file!")
  return path


def _validate_onnx_file(model_path: Any) -> Path:  # noqa: ANN401
  path = Path(model_path)
  if not path.is_file():
    raise ValueError(f"Model file '{path.absolute()}' does not exist!")
  if path.suffix != ".onnx":
    raise ValueError(f"Model file '{path.absolute()}' is not a valid ONNX model file!")
  return path


def _validate_library(
  library: Any,  # noqa: ANN401
  compatibility_check: Callable[[LIBRARY_TYPES], None] | None = None,
) -> LIBRARY_TYPES:
  if library not in VALID_LIBRARY_TYPES:
    raise ValueError(
      f"Unsupported TensorFlow library: {library}. "
      f"Supported libraries are: {', '.join(VALID_LIBRARY_TYPES)}."
    )

  validated_library = cast(LIBRARY_TYPES, library)
  # Before the model's own check, which may import TensorFlow; after it for
  # litert, so a model that rejects litert says so instead of asking for it.
  if validated_library == LIBRARY_TFLITE and not tf_installed():
    raise ValueError(_tensorflow_missing_message(MODEL_BACKEND_TF))

  if compatibility_check is not None:
    compatibility_check(validated_library)

  if validated_library == LIBRARY_LITERT:
    if not litert_installed():
      message = (
        f"Parameter '{LIBRARY_TF_PARAM}': Library '{LIBRARY_LITERT}' requires "
        "ai-edge-litert, which is not installed"
      )
      tflite = (
        f"the default library '{LIBRARY_TFLITE}', which runs on the installed "
        "TensorFlow"
      )
      if _has_wheels("ai-edge-litert"):
        message += ". Install it ('pip install ai-edge-litert')"
        message += f" or use {tflite}." if tf_installed() else "."
      else:
        instead = tflite if tf_installed() else _python_option("ai-edge-litert")
        message += f", and {_no_wheels('it', 'ai-edge-litert')}" + _use([instead])
      raise ValueError(message)
  elif validated_library != LIBRARY_TFLITE:
    raise AssertionError()
  return validated_library


# CPython 3.x minors with wheels, per runtime and platform. The tensorflow and
# onnxruntime rows must match pyproject.toml (test_runtime_wheel_markers.py).
_WHEEL_MINORS: dict[str, dict[str, range]] = {
  "tensorflow": {
    "linux": range(11, 15),
    "macos-arm64": range(11, 15),
    "macos-x86_64": range(11, 13),
    "windows-amd64": range(11, 15),
  },
  "onnxruntime": {
    "linux": range(11, 15),
    "macos-arm64": range(11, 15),
    "macos-x86_64": range(11, 14),
    "windows-amd64": range(11, 15),
  },
  "ai-edge-litert": {
    "linux": range(11, 15),
    "macos-arm64": range(11, 15),
    "macos-x86_64": range(0),
    "windows-amd64": range(11, 15),
  },
  "torch": {
    "linux": range(11, 16),
    "macos-arm64": range(11, 16),
    "macos-x86_64": range(11, 13),
    "windows-amd64": range(11, 16),
  },
}
_WHEEL_PLATFORM_NAMES = {
  "linux": "Linux",
  "macos-arm64": "macOS arm64",
  "macos-x86_64": "macOS x86_64",
  "windows-amd64": "Windows x86_64",
}


def _wheel_platform() -> str:
  # Unlisted platforms (e.g. Windows ARM64) fall back to Linux.
  machine = platform.machine().lower()
  if sys.platform == "darwin":
    return "macos-x86_64" if machine == "x86_64" else "macos-arm64"
  if sys.platform == "win32" and machine in ("amd64", "x86_64"):
    return "windows-amd64"
  return "linux"


def _wheel_minors(package: str) -> range:
  return _WHEEL_MINORS[package][_wheel_platform()]


def _has_wheels(package: str) -> bool:
  return sys.version_info.major == 3 and sys.version_info.minor in _wheel_minors(
    package
  )


def _python_version() -> str:
  return f"{sys.version_info.major}.{sys.version_info.minor}"


def _pythons_with_wheels(package: str) -> str:
  minors = _wheel_minors(package)
  return f"Python 3.{minors[0]}-3.{minors[-1]}"


def _no_wheels(name: str, package: str) -> str:
  # Dated: a runtime may publish the wheels after this release.
  platform_name = _WHEEL_PLATFORM_NAMES[_wheel_platform()]
  if not _wheel_minors(package):
    where = platform_name
  elif _wheel_minors(package) != _WHEEL_MINORS[package]["linux"]:
    where = f"Python {_python_version()} on {platform_name}"
  else:
    where = f"Python {_python_version()}"
  return f"{name} had no wheels for {where} when this birdnet version was released"


def _use(options: list[str | None]) -> str:
  chosen = [option for option in options if option is not None]
  return f"; use {' or '.join(chosen)}." if chosen else "."


def _python_option(package: str) -> str | None:
  return _pythons_with_wheels(package) if _wheel_minors(package) else None


def _pt_option() -> str | None:
  if torch_installed():
    return f"the '{MODEL_BACKEND_PT}' backend"
  if _has_wheels("torch"):
    return f"the '{MODEL_BACKEND_PT}' backend ('pip install birdnet[pt]')"
  return None


def _onnx_option() -> str | None:
  if onnxruntime_installed():
    return f"the '{MODEL_BACKEND_ONNX}' backend"
  if _has_wheels("onnxruntime"):
    return f"the '{MODEL_BACKEND_ONNX}' backend ('pip install onnxruntime')"
  return None


def _validate_optional_backend_runtime(backend: MODEL_BACKENDS) -> None:
  if backend == MODEL_BACKEND_PT and not torch_installed():
    if _has_wheels("torch"):
      advice = "Install birdnet with [pt] option."
    else:
      advice = _no_wheels("PyTorch", "torch") + _use(
        [_onnx_option(), _python_option("torch")]
      )
    raise ValueError(
      f"Parameter 'backend': Backend '{MODEL_BACKEND_PT}' is not available. {advice}"
    )
  elif backend == MODEL_BACKEND_ONNX and (problem := onnxruntime_install_problem()):
    raise ValueError(
      f"Parameter 'backend': Backend '{MODEL_BACKEND_ONNX}' is not available: {problem}"
    )
  elif backend == MODEL_BACKEND_ONNX and not onnxruntime_installed():
    if _has_wheels("onnxruntime"):
      advice = "('pip install onnxruntime', or 'onnxruntime-gpu' for GPU support)."
    else:
      advice = f"and {_no_wheels('it', 'onnxruntime')}" + _use(
        [_pt_option(), _python_option("onnxruntime")]
      )
    raise ValueError(
      f"Parameter 'backend': Backend '{MODEL_BACKEND_ONNX}' is not available: "
      f"onnxruntime is not installed {advice}"
    )


def _validate_tf_backend_runtime(
  backend: MODEL_BACKENDS,
  model_kwargs: dict[str, object],
  model_type: MODEL_TYPES,
  version: object,
) -> None:
  """Fail early when TensorFlow is missing but the requested backend needs it.

  'pb' (SavedModel) always runs on TensorFlow. 'tf' runs the .tflite model on
  the interpreter chosen by the 'library' kwarg: the default 'tflite' lives
  inside the tensorflow package, while 'litert' is the separate ai-edge-litert
  package and never imports TensorFlow, so it must pass here without it. The
  kwarg is only peeked at; _validate_library validates it (and litert's
  presence) once the model-specific code has accepted it. Raising here, before
  any download, gives an actionable message instead of a bare ImportError deep
  in the backend (issue #55).
  """
  if backend == MODEL_BACKEND_TF:
    if model_kwargs.get(LIBRARY_TF_PARAM, LIBRARY_TF_DEFAULT) != LIBRARY_TFLITE:
      # 'litert' needs no TensorFlow; an invalid value is reported downstream.
      return
  elif backend != MODEL_BACKEND_PB:
    return
  if not tf_installed():
    geo_v3_0_tf = (model_type, version, backend) == (
      MODEL_TYPE_GEO,
      GEO_MODEL_VERSION_V3_0,
      MODEL_BACKEND_TF,
    )
    raise ValueError(_tensorflow_missing_message(backend, geo_v3_0_tf=geo_v3_0_tf))


def _geo_v3_0_tf_install_advice() -> str:
  # 'pip install birdnet[tf]' installs a TensorFlow this backend refuses.
  unavailable_on = supported_tf_unavailable_on()
  no_wheels = (
    "" if unavailable_on is None else f", which have no wheels for {unavailable_on}"
  )
  return (
    f"For the geo 3.0 model this backend needs TensorFlow "
    f"{supported_tf_versions_for_v3_0()}{no_wheels}; 'pip install birdnet[tf]' "
    f"installs another version, which runs the model with the '{MODEL_BACKEND_PB}' "
    "backend. "
  )


def _tensorflow_missing_message(
  backend: str,
  subject: str | None = None,
  alternatives: bool = True,
  geo_v3_0_tf: bool = False,
) -> str:
  if subject is None:
    if backend == MODEL_BACKEND_TF:
      subject = (
        f"Parameter 'backend': Backend '{MODEL_BACKEND_TF}' with library "
        f"'{LIBRARY_TFLITE}' (the default)"
      )
    else:
      subject = f"Parameter 'backend': Backend '{backend}'"
  base = f"{subject} requires TensorFlow, which is not installed. "
  if _has_wheels("tensorflow") and geo_v3_0_tf:
    reason = _geo_v3_0_tf_install_advice()
  elif _has_wheels("tensorflow"):
    reason = (
      "Install it with 'pip install birdnet[tf]' (on Linux 'birdnet[and-cuda]' "
      "for GPU support). "
    )
  elif _wheel_minors("tensorflow"):
    reason = (
      f"{_no_wheels('TensorFlow', 'tensorflow')}; use "
      f"{_pythons_with_wheels('tensorflow')} to run TensorFlow-based models. "
    )
  else:
    reason = f"{_no_wheels('TensorFlow', 'tensorflow')}. "
  if not alternatives:
    return base + reason.rstrip()
  if backend == MODEL_BACKEND_TF:
    how = f"pass {LIBRARY_TF_PARAM}='{LIBRARY_LITERT}'"
  else:
    how = (
      f"use the '{MODEL_BACKEND_TF}' backend with {LIBRARY_TF_PARAM}='{LIBRARY_LITERT}'"
    )
  litert_example = (
    " (e.g. birdnet.load('acoustic', '2.4', 'tf', library='litert'); not supported "
    "by the geo 3.0 model)"
  )
  options = []
  # ai-edge-litert does not run the geo 3.0 model.
  if not geo_v3_0_tf and litert_installed():
    options.append(
      f"{how} to run the TFLite model on ai-edge-litert, which is installed and "
      f"needs no TensorFlow{litert_example}"
    )
  elif not geo_v3_0_tf and _has_wheels("ai-edge-litert"):
    options.append(
      f"install ai-edge-litert ('pip install ai-edge-litert') and {how} to run the "
      f"TFLite model without TensorFlow{litert_example}"
    )
  pt_option = _pt_option()
  if onnxruntime_installed() or _has_wheels("onnxruntime"):
    also_pt = "" if pt_option is None else f" (all also offer '{MODEL_BACKEND_PT}')"
    options.append(
      f"use the '{MODEL_BACKEND_ONNX}' backend, available for the acoustic 3.0 and "
      f"the geo 3.0 and 4.0 models{also_pt}, e.g. birdnet.load('geo', '3.0', "
      f"'{MODEL_BACKEND_ONNX}')"
    )
  elif pt_option is not None:
    options.append(
      f"use {pt_option}, available for the acoustic 3.0 and the geo 3.0 and 4.0 "
      f"models, e.g. birdnet.load('geo', '3.0', '{MODEL_BACKEND_PT}')"
    )
  alternative = f"Alternatively, {', or '.join(options)}. " if options else ""
  return base + reason + alternative + "The Perch model is TensorFlow-only."


def _raise_unsupported_backend(
  model_type: MODEL_TYPES,
  version: str,
  backend: MODEL_BACKENDS,
  supported_backends: tuple[str, ...],
) -> NoReturn:
  raise ValueError(
    f"Unsupported backend '{backend}' for {model_type} model v{version}. "
    f"Supported backends are: {', '.join(supported_backends)}."
  )


def _validate_custom_classifier_type(classifier_type: Any) -> CUSTOM_CLASSIFIER_TYPES:  # noqa: ANN401
  if classifier_type not in VALID_CUSTOM_CLASSIFIER_TYPES:
    raise ValueError(
      f"Unknown classifier type: '{classifier_type}'. "
      f"Supported types are: {', '.join(VALID_CUSTOM_CLASSIFIER_TYPES)}."
    )
  return cast(CUSTOM_CLASSIFIER_TYPES, classifier_type)


def _validate_custom_pb_is_raven(is_raven: Any) -> bool:  # noqa: ANN401
  if not isinstance(is_raven, bool):
    raise ValueError(
      f"Parameter '{CUSTOM_PB_IS_RAVEN_PARAM}' must be of type bool, "
      f"got {type(is_raven)}."
    )
  return is_raven


def _validate_kwargs_allowed(
  model_kwargs: dict, allowed: set[str] | None
) -> dict[str, Any]:
  if allowed is None:
    not_allowed = set(model_kwargs.keys())
  else:
    not_allowed = set(model_kwargs.keys()) - allowed
  if len(not_allowed) > 0:
    raise ValueError(
      f"Unexpected keyword arguments: {', '.join(sorted(not_allowed))}. "
    )

  if allowed is None:
    model_kwargs = {}

  return model_kwargs


def _validate_device(device: Any) -> Literal["CPU", "GPU"]:  # noqa: ANN401
  if device not in ("CPU", "GPU"):
    raise ValueError(f"Unknown device: {device}. Supported devices are: CPU, GPU.")
  return cast(Literal["CPU", "GPU"], device)


def load_perch_v2(device: str = "CPU") -> AcousticModelPerchV2:
  """Load Google's Perch v2 model, downloading it on first use.

  Perch v2 is a TensorFlow SavedModel: it needs TensorFlow 2.20 or newer, which
  this function imports into the calling process to read its version, and it
  does not run on Intel Macs. The first call for a ``device`` downloads that
  build of the model with its labels into the model cache, in the calling thread
  and reporting to :func:`birdnet.set_download_progress_callback`; later calls
  read the cache. The model itself is opened only when an analysis runs.

  :meth:`birdnet.AcousticModelPerchV2.predict` and the model's other prediction
  methods return logits by default; ``apply_sigmoid=True`` gives scores.

  .. versionchanged:: 1.1.0
     ``device`` defaults to ``"CPU"``.

  Args:
    device: The build of the model to download and load, ``"CPU"`` or ``"GPU"``,
      written exactly so; each is a download of its own. The model does not keep
      this choice: an analysis runs on the ``device`` passed to the method or
      session that runs it, ``"CPU"`` by default.

  Returns:
    The model.

  Raises:
    OSError: The machine is an Intel Mac; also a network error that outlasts the
      download's retries, a cache directory that cannot be written, or a
      timed-out wait for another process that downloads the same files
      (:exc:`TimeoutError`).
    ValueError: ``device`` is not ``"CPU"`` or ``"GPU"``, or TensorFlow is not
      installed. A download that fails or that ``BIRDNET_OFFLINE`` refuses raises
      ``DownloadError`` from ``birdnet.utils.downloads``, a subclass of
      :exc:`ValueError` that is not part of the public API.
    RuntimeError: The installed TensorFlow is older than 2.20, or the cached
      label file fails its check.

  Example:
    .. code-block:: python

      from pathlib import Path

      import birdnet

      if __name__ == "__main__":
        model = birdnet.load_perch_v2()
        result = model.predict("soundscape.wav", apply_sigmoid=True)
        Path("results").mkdir(exist_ok=True)
        result.to_csv("results/detections.csv")
  """
  if check_is_intel_macos():
    # intel macos is not supported
    # it would raise "Graph execution error" as XlaCallModule cannot be deserialized
    raise OSError("The Perch v2 model is not supported on Intel macOS systems.")

  device = _validate_device(device)
  if not tf_installed():
    # Perch is pb-only; the litert/onnx alternatives concern the BirdNET models.
    raise ValueError(
      _tensorflow_missing_message(
        MODEL_BACKEND_PB, subject="The Perch V2 model", alternatives=False
      )
    )
  check_tf_version_for_perch_v2()
  model_path, species_list = AcousticPBDownloaderPerchV2.get_model_path_and_labels(
    device
  )

  backend_type: type[VersionedAcousticBackendProtocol]
  backend_type = AcousticPBBackendFP32PerchV2

  return AcousticModelPerchV2.load(
    model_path,
    species_list,
    backend_type=backend_type,
    backend_kwargs={},
  )


def load(
  model_type: str,
  version: str,
  backend: str,
  /,
  *,
  precision: str = MODEL_PRECISION_FP32,
  lang: str = MODEL_LANGUAGE_EN_US,
  **model_kwargs: object,
) -> ModelBase:
  """Load an official BirdNET model, downloading it on first use.

  Checks the arguments and that the runtime the backend needs is installed,
  downloads the files that are missing from the model cache, reads the species
  names in ``lang`` and returns the model. The first call for a model, backend
  and precision downloads; later calls read the cache. Downloads run in the
  calling thread and report to the callback registered with
  :func:`birdnet.set_download_progress_callback`; ``BIRDNET_APP_DATA`` moves the
  cache and ``BIRDNET_OFFLINE`` refuses downloads.

  The runtime is not started: no interpreter or session opens the model until an
  analysis runs. Which backends and precisions each model offers is listed in
  the support matrix in the documentation. Perch v2 is loaded with
  :func:`birdnet.load_perch_v2`, a model of your own with
  :func:`birdnet.load_custom`.

  Args:
    model_type: ``"acoustic"`` for a model that identifies species in audio,
      ``"geo"`` for a model that predicts the species expected at a location and
      week.
    version: The model release as a string: ``"2.4"`` or ``"3.0"``, and for a
      geo model also ``"4.0"``.
    backend: The format of the model file and the runtime that runs it:
      ``"tf"`` (TFLite, see ``library``), ``"pb"`` (TensorFlow SavedModel),
      ``"pt"`` (PyTorch) or ``"onnx"`` (ONNX Runtime). The 2.4 models come as
      ``"tf"`` and ``"pb"`` only.
    precision: The numeric precision of the model file, ``"fp32"`` (offered for
      every model and backend), ``"fp16"`` or ``"int8"``. Each precision is a
      file and a download of its own.
    lang: The language of the species names in the model's ``species_list``, as
      a code such as ``"en_us"`` or ``"de"``. The codes differ between the
      versions: :data:`birdnet.VALID_MODEL_LANGUAGES_V2_4` and
      :data:`birdnet.VALID_MODEL_LANGUAGES_V3_0` list them, and the geo 4.0
      model takes those of 3.0.
    **model_kwargs: Only ``library``, and only with ``backend="tf"``: the
      interpreter that runs the TFLite file, ``"tflite"`` (the default, part of
      TensorFlow) or ``"litert"`` (the ``ai-edge-litert`` package, which needs no
      TensorFlow). The geo 3.0 model runs on ``"tflite"`` only, with TensorFlow
      2.18 or 2.19.

  Returns:
    AcousticModelV2_4 | AcousticModelV3_0 | GeoModelV2_4 | GeoModelV3_0 | GeoModelV4_0:
    The model of ``model_type`` and ``version``.

  Raises:
    ValueError: An argument is not one of the accepted values, the model does not
      offer the backend or the precision, a keyword argument other than
      ``library`` is passed or ``library`` is passed with a backend other than
      ``"tf"``, or the runtime the backend needs is not installed. A
      download that fails or that ``BIRDNET_OFFLINE`` refuses raises
      ``DownloadError`` from ``birdnet.utils.downloads``, a subclass of
      :exc:`ValueError` that is not part of the public API.
    RuntimeError: The geo 3.0 model with ``backend="tf"`` gets
      ``library="litert"`` or a TensorFlow other than 2.18 or 2.19; or a
      downloaded file does not match its checksum, or a label file fails its
      check.
    OSError: A network error outlasts the download's retries, the cache
      directory cannot be written, or the wait for another process that
      downloads the same files times out (:exc:`TimeoutError`).

  Example:
    .. code-block:: python

      import birdnet

      model = birdnet.load("acoustic", "3.0", "onnx", lang="de")
      geo_model = birdnet.load("geo", "3.0", "onnx")
      tflite_model = birdnet.load("acoustic", "2.4", "tf", library="litert")
  """
  model_type = _validate_model_type(model_type)
  backend = _validate_backend(backend)
  _validate_tf_backend_runtime(backend, model_kwargs, model_type, version)
  precision = _validate_precision(precision)

  if model_type == MODEL_TYPE_ACOUSTIC:
    version = _validate_acoustic_model_version(version)
  elif model_type == MODEL_TYPE_GEO:
    version = _validate_geo_model_version(version)
  else:
    raise AssertionError()
  return _load_official(model_type, version, backend, precision, lang, model_kwargs)


# Acoustic and geo models share the version strings.
_LANGUAGE_VALIDATORS: dict[str, Callable[[Any], str]] = {
  ACOUSTIC_MODEL_VERSION_V2_4: _validate_language_v2_4,
  ACOUSTIC_MODEL_VERSION_V3_0: _validate_language_v3_0,
  GEO_MODEL_VERSION_V4_0: _validate_language_v4_0,
}

_BackendType = (
  type[VersionedAcousticBackendProtocol] | type[VersionedGeoBackendProtocol]
)


@dataclass(frozen=True)
class _OfficialSpec:
  model: type[ModelBase]
  downloader: type[Any]
  # precision -> backend, fp32 first: with a precision_subject these are the only
  # precisions served, in the order the error lists them.
  backends: dict[str, _BackendType]
  # Names the model in the precision error; None when `backends` covers every
  # valid precision.
  precision_subject: str | None
  downloader_takes_precision: bool = True
  checks_v3_0_tf_runtime: bool = False


def _check_precision(precision: str, supported: Collection[str], subject: str) -> None:
  if precision in supported:
    return
  if len(supported) == 1:
    detail = "Currently supported precision is"
  else:
    detail = "Currently supported precisions are"
  raise ValueError(
    f"Unsupported model precision for {subject} model: {precision}. "
    f"{detail}: {', '.join(supported)}."
  )


def _supported_backends(
  table: Mapping[tuple[str, str, str], object], model_type: str, version: str
) -> tuple[str, ...]:
  return tuple(b for t, v, b in table if t == model_type and v == version)


def _validate_runtime(
  backend: MODEL_BACKENDS, model_kwargs: dict[str, object], checks_v3_0_tf_runtime: bool
) -> LIBRARY_TYPES | None:
  # Only 'tf' runs on a selectable library.
  if backend != MODEL_BACKEND_TF:
    _validate_optional_backend_runtime(backend)
    return None
  return _validate_library(
    model_kwargs.get(LIBRARY_TF_PARAM, LIBRARY_TF_DEFAULT),
    compatibility_check=(
      check_tf_runtime_compatibility_for_v3_0 if checks_v3_0_tf_runtime else None
    ),
  )


def _backend_kwargs(library: LIBRARY_TYPES | None) -> dict[str, Any]:
  return {} if library is None else {TF_BACKEND_LIB_ARG: library}


_OFFICIAL_MODELS: dict[tuple[str, str, str], _OfficialSpec] = {
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V2_4, MODEL_BACKEND_TF): _OfficialSpec(
    model=AcousticModelV2_4,
    downloader=AcousticTFDownloaderV2_4,
    backends={
      MODEL_PRECISION_FP32: AcousticTFBackendFP32V2_4,
      MODEL_PRECISION_FP16: AcousticTFBackendFP16V2_4,
      MODEL_PRECISION_INT8: AcousticTFBackendInt8V2_4,
    },
    precision_subject=None,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V2_4, MODEL_BACKEND_PB): _OfficialSpec(
    model=AcousticModelV2_4,
    downloader=AcousticPBDownloaderV2_4,
    backends={MODEL_PRECISION_FP32: AcousticPBBackendFP32V2_4},
    precision_subject="acoustic pb",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_TF): _OfficialSpec(
    model=AcousticModelV3_0,
    downloader=AcousticTFDownloaderV3_0,
    backends={
      MODEL_PRECISION_FP32: AcousticTFBackendFP32V3_0,
      MODEL_PRECISION_FP16: AcousticTFBackendFP16V3_0,
    },
    precision_subject="acoustic tf",
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_PB): _OfficialSpec(
    model=AcousticModelV3_0,
    downloader=AcousticPBDownloaderV3_0,
    backends={MODEL_PRECISION_FP32: AcousticPBBackendFP32V3_0},
    precision_subject="acoustic pb",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_PT): _OfficialSpec(
    model=AcousticModelV3_0,
    downloader=AcousticPTDownloaderV3_0,
    backends={MODEL_PRECISION_FP32: AcousticPTBackendFP32V3_0},
    precision_subject="acoustic pt",
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_ONNX): _OfficialSpec(
    model=AcousticModelV3_0,
    downloader=AcousticOnnxDownloaderV3_0,
    backends={
      MODEL_PRECISION_FP32: AcousticOnnxBackendFP32V3_0,
      MODEL_PRECISION_FP16: AcousticOnnxBackendFP16V3_0,
    },
    precision_subject="acoustic onnx",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V2_4, MODEL_BACKEND_TF): _OfficialSpec(
    model=GeoModelV2_4,
    downloader=GeoTFDownloaderV2_4,
    backends={MODEL_PRECISION_FP32: GeoTFBackendFP32V2_4},
    precision_subject="geo",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V2_4, MODEL_BACKEND_PB): _OfficialSpec(
    model=GeoModelV2_4,
    downloader=GeoPBDownloaderV2_4,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V2_4},
    precision_subject="geo",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_TF): _OfficialSpec(
    model=GeoModelV3_0,
    downloader=GeoTFDownloaderV3_0,
    backends={
      MODEL_PRECISION_FP32: GeoTFBackendFP32V3_0,
      MODEL_PRECISION_FP16: GeoTFBackendFP16V3_0,
      MODEL_PRECISION_INT8: GeoTFBackendInt8V3_0,
    },
    precision_subject=None,
    checks_v3_0_tf_runtime=True,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_PB): _OfficialSpec(
    model=GeoModelV3_0,
    downloader=GeoPBDownloaderV3_0,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V3_0},
    precision_subject="geo",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_PT): _OfficialSpec(
    model=GeoModelV3_0,
    downloader=GeoPTDownloaderV3_0,
    backends={MODEL_PRECISION_FP32: GeoPTBackendFP32V3_0},
    precision_subject="geo pt",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_ONNX): _OfficialSpec(
    model=GeoModelV3_0,
    downloader=GeoOnnxDownloaderV3_0,
    backends={
      MODEL_PRECISION_FP32: GeoOnnxBackendFP32V3_0,
      MODEL_PRECISION_FP16: GeoOnnxBackendFP16V3_0,
    },
    precision_subject="geo onnx",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_TF): _OfficialSpec(
    model=GeoModelV4_0,
    downloader=GeoTFDownloaderV4_0,
    backends={
      MODEL_PRECISION_FP32: GeoTFBackendFP32V4_0,
      MODEL_PRECISION_FP16: GeoTFBackendFP16V4_0,
    },
    precision_subject="geo tf",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_PB): _OfficialSpec(
    model=GeoModelV4_0,
    downloader=GeoPBDownloaderV4_0,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V4_0},
    precision_subject="geo",
    downloader_takes_precision=False,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_PT): _OfficialSpec(
    model=GeoModelV4_0,
    downloader=GeoPTDownloaderV4_0,
    backends={MODEL_PRECISION_FP32: GeoPTBackendFP32V4_0},
    precision_subject="geo pt",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_ONNX): _OfficialSpec(
    model=GeoModelV4_0,
    downloader=GeoOnnxDownloaderV4_0,
    backends={
      MODEL_PRECISION_FP32: GeoOnnxBackendFP32V4_0,
      MODEL_PRECISION_FP16: GeoOnnxBackendFP16V4_0,
      MODEL_PRECISION_INT8: GeoOnnxBackendInt8V4_0,
    },
    precision_subject=None,
  ),
}


def _load_official(
  model_type: MODEL_TYPES,
  version: ACOUSTIC_MODEL_VERSIONS | GEO_MODEL_VERSIONS,
  backend: MODEL_BACKENDS,
  precision: MODEL_PRECISIONS,
  lang: str,
  model_kwargs: dict[str, object],
) -> ModelBase:
  lang = _LANGUAGE_VALIDATORS[version](lang)
  spec = _OFFICIAL_MODELS.get((model_type, version, backend))
  if spec is None:
    _raise_unsupported_backend(
      model_type,
      version,
      backend,
      _supported_backends(_OFFICIAL_MODELS, model_type, version),
    )
  if spec.precision_subject is not None:
    _check_precision(precision, spec.backends, spec.precision_subject)
  model_kwargs = _validate_kwargs_allowed(
    model_kwargs, {LIBRARY_TF_PARAM} if backend == MODEL_BACKEND_TF else None
  )
  library = _validate_runtime(backend, model_kwargs, spec.checks_v3_0_tf_runtime)

  if spec.downloader_takes_precision:
    model_path, species_list = spec.downloader.get_model_path_and_labels(
      lang, precision
    )
  else:
    model_path, species_list = spec.downloader.get_model_path_and_labels(lang)
  return spec.model.load(
    model_path,
    species_list,
    backend_type=spec.backends[precision],
    backend_kwargs=_backend_kwargs(library),
  )


def _inspect_custom_tflite(model: Path, library: LIBRARY_TYPES) -> CustomTFLiteInfo:
  return BackendLoader.inspect_custom_tflite_model(
    model, library, tuple(LEGACY_V2_4_PREDICTION_INDICES)
  )


def inspect_custom_tflite(
  model: str | PathLike[str],
  /,
  *,
  library: str = LIBRARY_TF_DEFAULT,
) -> CustomTFLiteInfo:
  """Describe a custom TFLite classifier exported by BirdNET-Analyzer.

  Reports the BirdNET version the classifier was trained on, whether it replaces
  the official classes or appends to them, its number of output classes, whether
  it applies the sigmoid itself, whether it exposes embeddings and the input
  length it fixes, if any. The version is read from the input length and the
  embeddings width, not from the file name.

  The file is opened, with its tensors allocated, in a subprocess, so a file the
  interpreter cannot run is rejected and the calling process does not import
  TensorFlow or LiteRT. The call blocks until the subprocess reports, for at most
  180 s. The subprocess starts the way birdnet starts its worker processes
  (``spawn`` unless ``BIRDNET_START_METHOD`` or a start method the application
  fixed says otherwise), so a script calls this function under
  ``if __name__ == "__main__":``.

  .. versionadded:: 1.2.0

  Args:
    model: The path of the ``.tflite`` file, with the suffix in lowercase.
    library: The interpreter that opens the file, ``"tflite"`` (the default,
      part of TensorFlow) or ``"litert"`` (the ``ai-edge-litert`` package, which
      needs no TensorFlow).

  Returns:
    What the file holds, read from its tensors.

  Raises:
    ValueError: The file does not exist or has another suffix, ``library`` is
      not one of the accepted values or its package is not installed, the file
      is not a BirdNET classifier (for example a detached head that takes
      embeddings instead of audio) or cannot be opened, with the subprocess's
      error as the cause, or the inspection takes longer than 180 s.

  Example:
    .. code-block:: python

      import birdnet

      if __name__ == "__main__":
        info = birdnet.inspect_custom_tflite("CustomClassifier.tflite")
        print(info.version, info.mode, info.n_species, info.supports_encoding)
  """
  model = _validate_tf_file(model)
  library = _validate_library(library)
  return _inspect_custom_tflite(model, library)


def _detect_custom_acoustic_version(
  backend: MODEL_BACKENDS, model: Path, model_kwargs: dict[str, object]
) -> tuple[ACOUSTIC_MODEL_VERSIONS, CustomTFLiteInfo]:
  if backend != MODEL_BACKEND_TF:
    raise ValueError(
      f"version='{ACOUSTIC_MODEL_VERSION_AUTO}' is only supported for custom "
      f"acoustic '{MODEL_BACKEND_TF}' (TFLite) models; pass the version explicitly "
      f"for the '{backend}' backend."
    )
  model = _validate_tf_file(model)
  library = _validate_library(model_kwargs.get(LIBRARY_TF_PARAM, LIBRARY_TF_DEFAULT))
  info = _inspect_custom_tflite(model, library)
  return info.version, info


def _custom_tflite_backend_type(
  version: ACOUSTIC_MODEL_VERSIONS,
  precision: MODEL_PRECISIONS,
  model: Path,
  species_list: Path,
  check_validity: bool,
  library: LIBRARY_TYPES,
  info: CustomTFLiteInfo | None,
) -> type[VersionedAcousticBackendProtocol]:
  """Validate a custom TFLite classifier and pick the backend that reads it.

  `info` is the file's description when the caller already inspected it (the
  "auto" version); otherwise the file is inspected here if `check_validity`.
  """
  if info is None and check_validity:
    info = _inspect_custom_tflite(model, library)
  supports_encoding = True
  fixed_input = False
  if info is not None:
    if info.version != version:
      raise ValueError(
        f"Model '{model.absolute()}' is a BirdNET {info.version} classifier, but "
        f"version '{version}' was requested. Pass version='{info.version}' or "
        f"version='{ACOUSTIC_MODEL_VERSION_AUTO}'."
      )
    supports_encoding = info.supports_encoding
    # Only the 3.0 model takes other segment lengths, so only there does a fixed
    # input need a backend that rejects them.
    fixed_input = (
      version == ACOUSTIC_MODEL_VERSION_V3_0 and info.input_samples is not None
    )
    if check_validity:
      loaded_species = validate_species_list(species_list)
      if info.n_species != len(loaded_species):
        raise ValueError(
          f"Model '{model.absolute()}' has {info.n_species} outputs, but "
          f"species list '{species_list.absolute()}' has "
          f"{len(loaded_species)} species!"
        )
  return _CUSTOM_TFLITE_BACKENDS[(version, precision, supports_encoding, fixed_input)]


def load_custom(
  model_type: str,
  version: str,
  backend: str,
  model: str | PathLike[str],
  species_list: str | PathLike[str],
  /,
  *,
  precision: str = MODEL_PRECISION_FP32,
  check_validity: bool = True,
  **model_kwargs: object,
) -> ModelBase:
  """Load a model from your own files, such as a custom classifier.

  The model and its labels come from ``model`` and ``species_list``, for example
  a classifier trained with BirdNET-Analyzer; nothing is downloaded.

  With ``check_validity`` (the default), and also with ``version="auto"``, the model
  is opened in a subprocess before this function returns, and the call blocks
  until that subprocess reports; each such check waits at most 180 s. The
  subprocess starts the way birdnet starts its worker processes (``spawn``
  unless ``BIRDNET_START_METHOD`` or a start method the application fixed says
  otherwise), so a script calls this function under
  ``if __name__ == "__main__":``. The calling process does
  not import the model's runtime for these checks. Which backends and precisions
  each version takes is listed in the support matrix in the documentation.

  .. versionchanged:: 1.2.0
     Accepts ``version="auto"``, and classifiers on the 3.0 base load and run;
     ``classifier_type`` has no effect. The checks run in a process of their own,
     started the way birdnet starts its worker processes.

  Args:
    model_type: ``"acoustic"`` for a model that identifies species in audio,
      ``"geo"`` for a model that predicts the species expected at a location and
      week.
    version: The official release the model is built on, ``"2.4"`` or ``"3.0"``,
      and for a geo model also ``"4.0"``.
      For an acoustic model with ``backend="tf"``, ``"auto"`` reads it from the
      file, which is then inspected as by :func:`birdnet.inspect_custom_tflite`
      even with ``check_validity=False``.
    backend: The format of ``model``: ``"tf"`` (TFLite), ``"pb"`` (TensorFlow
      SavedModel), ``"pt"`` (PyTorch) or ``"onnx"``. Models on the 2.4 base take
      ``"tf"`` and ``"pb"`` only.
    model: The path of a ``.tflite``, ``.pt`` or ``.onnx`` file for ``"tf"``,
      ``"pt"`` and ``"onnx"``, with the suffix in lowercase, or of a SavedModel
      folder (``saved_model.pb`` and ``variables/``) for ``"pb"``.
    species_list: The path of a UTF-8 text file with one label per line, in the
      order of the model's outputs. It becomes the model's ``species_list``.
      Keep every line unique: a line that repeats an earlier one is dropped, so
      the file gives fewer labels than the model has outputs. The validity check
      fails on the count; with ``check_validity=False`` the model loads and a
      later analysis or export fails. A file named ``label_names.csv``, as in a
      Raven export, is read as rows of ``id,label`` and gives the labels.
    precision: The numeric precision of the file, ``"fp32"``, ``"fp16"`` or
      ``"int8"``. For an acoustic 2.4 model with ``backend="tf"``, ``"fp16"`` and
      ``"int8"`` read the file with the tensor layout of the official quantized
      2.4 models instead of inspecting it.
    check_validity: If ``True``, open the model in a subprocess and check that
      it has as many outputs as ``species_list`` has labels. An acoustic TFLite
      classifier is inspected as by :func:`birdnet.inspect_custom_tflite` and must
      be built on ``version``; any other model is opened by its runtime on the
      CPU. If ``False``, only the species list is read and a faulty file fails
      when an analysis runs; ``version="auto"`` still inspects the file but does
      not count its outputs. A TFLite classifier with an explicit ``version`` is
      then not inspected at all: it is taken to expose embeddings and to take any
      input length, so encoding with a file that has no embeddings, or a
      ``segment_size_s`` other than 3.0 with a 3.0 file that fixes its input,
      fails during the run.
    **model_kwargs: The keyword arguments below. Each applies to some model
      types and backends only; one passed elsewhere, or any other, raises
      :exc:`ValueError`.

  Keyword Args:
    library: With ``backend="tf"`` only: the interpreter that runs the file,
      ``"tflite"`` (the default, part of TensorFlow) or ``"litert"`` (the
      ``ai-edge-litert`` package, which needs no TensorFlow). The geo 3.0 model
      runs on ``"tflite"`` only, with TensorFlow 2.18 or 2.19.
    is_raven: With an acoustic model and ``backend="pb"`` only, ``True`` or
      ``False``. ``True`` loads a Raven export of BirdNET-Analyzer: a SavedModel
      that outputs scores and no embeddings, so the model cannot encode.
      ``False`` loads a SavedModel in the layout of the official model. The
      default is ``True`` for version ``"2.4"`` and ``False`` for ``"3.0"``.
    classifier_type: With an acoustic model and ``backend="tf"`` only. Accepted
      and checked against :data:`birdnet.VALID_CUSTOM_CLASSIFIER_TYPES` but
      without effect: the layout of the classifier is read from the file.

  Returns:
    AcousticModelV2_4 | AcousticModelV3_0 | GeoModelV2_4 | GeoModelV3_0 | GeoModelV4_0:
    The model of ``model_type`` and of the version given or read from the file,
    with ``is_custom_model`` set to ``True``.

  Raises:
    ValueError: An argument is not one of the accepted values, the version does
      not take the backend or the precision, a path does not exist, a file has
      the wrong suffix, a SavedModel folder is incomplete, the species list
      cannot be read or is empty, a keyword argument does not apply to the
      backend, or the runtime the backend needs is not installed. With the
      checks: the file is not a BirdNET classifier or cannot be opened, with the
      subprocess's error as the cause, takes longer than 180 s to open, is built
      on another version than ``version``, or has another number of outputs than
      ``species_list`` has labels.
    RuntimeError: The geo 3.0 model with ``backend="tf"`` gets
      ``library="litert"`` or a TensorFlow other than 2.18 or 2.19.

  Example:
    .. code-block:: python

      from pathlib import Path

      import birdnet

      if __name__ == "__main__":
        model = birdnet.load_custom(
          "acoustic",
          "auto",
          "tf",
          "CustomClassifier.tflite",
          "CustomClassifier_Labels.txt",
        )
        result = model.predict("soundscape.wav")
        Path("results").mkdir(exist_ok=True)
        result.to_csv("results/detections.csv")
  """
  model_type = _validate_model_type(model_type)
  backend = _validate_backend(backend)
  _validate_tf_backend_runtime(backend, model_kwargs, model_type, version)
  model = _validate_path(model)
  species_list = _validate_species_list_path(species_list)
  precision = _validate_precision(precision)

  tflite_info: CustomTFLiteInfo | None = None
  if model_type == MODEL_TYPE_ACOUSTIC:
    if version == ACOUSTIC_MODEL_VERSION_AUTO:
      version, tflite_info = _detect_custom_acoustic_version(
        backend, model, model_kwargs
      )
    version = _validate_acoustic_model_version(version)
  elif model_type == MODEL_TYPE_GEO:
    version = _validate_geo_model_version(version)
  else:
    raise AssertionError()
  return _load_custom_model(
    model_type,
    version,
    backend,
    precision,
    model,
    species_list,
    check_validity,
    tflite_info,
    model_kwargs,
  )


@dataclass(frozen=True)
class _CustomCall:
  version: ACOUSTIC_MODEL_VERSIONS | GEO_MODEL_VERSIONS
  precision: MODEL_PRECISIONS
  model: Path
  species_list: Path
  check_validity: bool
  library: LIBRARY_TYPES | None
  model_kwargs: dict[str, object]
  tflite_info: CustomTFLiteInfo | None


@dataclass(frozen=True)
class _CustomSpec:
  model: type[ModelBase]
  validate_model_path: Callable[[Any], Path]
  backends: dict[str, _BackendType]
  # Names the model in the precision error raised before the path is validated;
  # None when `backends` covers every valid precision or `resolve` checks it.
  precision_subject: str | None
  allowed_kwargs: set[str] | None = None
  checks_v3_0_tf_runtime: bool = False
  # Picks the backend and the validity flag when that is more than a lookup of
  # the precision in `backends`.
  resolve: Callable[["_CustomSpec", _CustomCall], tuple[_BackendType, bool]] | None = (
    None
  )
  # Read by `_resolve_custom_pb`.
  raven_backend: _BackendType | None = None
  is_raven_default: bool = False


def _resolve_custom_tflite(
  spec: _CustomSpec, call: _CustomCall
) -> tuple[_BackendType, bool]:
  # Accepted for compatibility only: the layout is read from the file.
  _validate_custom_classifier_type(
    call.model_kwargs.get(CUSTOM_CLASSIFIER_TF_TYPE_PARAM, CUSTOM_CLASSIFIER_REPLACE)
  )
  if call.precision in spec.backends:
    # The quantized official models carry fixed indices; a classifier export is
    # always fp32.
    return spec.backends[call.precision], call.check_validity
  inspected_precisions = dict.fromkeys(
    p for v, p, _, _ in _CUSTOM_TFLITE_BACKENDS if v == call.version
  )
  _check_precision(call.precision, inspected_precisions, "acoustic tf")
  assert call.library is not None
  backend_type = _custom_tflite_backend_type(
    call.version,
    call.precision,
    call.model,
    call.species_list,
    call.check_validity,
    call.library,
    call.tflite_info,
  )
  # The checks `check_validity` asks for ran while picking the backend.
  return backend_type, False


def _resolve_custom_pb(
  spec: _CustomSpec, call: _CustomCall
) -> tuple[_BackendType, bool]:
  is_raven = _validate_custom_pb_is_raven(
    call.model_kwargs.get(CUSTOM_PB_IS_RAVEN_PARAM, spec.is_raven_default)
  )
  if is_raven:
    assert spec.raven_backend is not None
    return spec.raven_backend, call.check_validity
  return spec.backends[call.precision], call.check_validity


_CUSTOM_MODELS: dict[tuple[str, str, str], _CustomSpec] = {
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V2_4, MODEL_BACKEND_TF): _CustomSpec(
    model=AcousticModelV2_4,
    validate_model_path=_validate_tf_file,
    # No fp32 here: an fp32 file is a classifier export and must be inspected.
    backends={
      MODEL_PRECISION_FP16: AcousticTFBackendFP16V2_4,
      MODEL_PRECISION_INT8: AcousticTFBackendInt8V2_4,
    },
    precision_subject=None,
    allowed_kwargs={LIBRARY_TF_PARAM, CUSTOM_CLASSIFIER_TF_TYPE_PARAM},
    resolve=_resolve_custom_tflite,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V2_4, MODEL_BACKEND_PB): _CustomSpec(
    model=AcousticModelV2_4,
    validate_model_path=_validate_pb_model_folder,
    backends={MODEL_PRECISION_FP32: AcousticPBBackendFP32V2_4},
    precision_subject="acoustic pb",
    allowed_kwargs={CUSTOM_PB_IS_RAVEN_PARAM},
    resolve=_resolve_custom_pb,
    raven_backend=AcousticRavenBackendFP32V2_4,
    is_raven_default=CUSTOM_PB_IS_RAVEN_DEFAULT,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_TF): _CustomSpec(
    model=AcousticModelV3_0,
    validate_model_path=_validate_tf_file,
    backends={},
    precision_subject=None,
    allowed_kwargs={LIBRARY_TF_PARAM, CUSTOM_CLASSIFIER_TF_TYPE_PARAM},
    resolve=_resolve_custom_tflite,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_PB): _CustomSpec(
    model=AcousticModelV3_0,
    validate_model_path=_validate_pb_model_folder,
    backends={MODEL_PRECISION_FP32: AcousticPBBackendFP32V3_0},
    precision_subject="acoustic pb",
    allowed_kwargs={CUSTOM_PB_IS_RAVEN_PARAM},
    resolve=_resolve_custom_pb,
    raven_backend=AcousticRavenBackendFP32V3_0,
    is_raven_default=CUSTOM_PB_IS_RAVEN_DEFAULT_V3_0,
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_PT): _CustomSpec(
    model=AcousticModelV3_0,
    validate_model_path=_validate_pt_file,
    backends={MODEL_PRECISION_FP32: AcousticPTBackendFP32V3_0},
    precision_subject="acoustic pt",
  ),
  (MODEL_TYPE_ACOUSTIC, ACOUSTIC_MODEL_VERSION_V3_0, MODEL_BACKEND_ONNX): _CustomSpec(
    model=AcousticModelV3_0,
    validate_model_path=_validate_onnx_file,
    backends={
      MODEL_PRECISION_FP32: AcousticOnnxBackendFP32V3_0,
      MODEL_PRECISION_FP16: AcousticOnnxBackendFP16V3_0,
    },
    precision_subject="acoustic onnx",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V2_4, MODEL_BACKEND_TF): _CustomSpec(
    model=GeoModelV2_4,
    validate_model_path=_validate_tf_file,
    backends={MODEL_PRECISION_FP32: GeoTFBackendFP32V2_4},
    precision_subject="geo",
    allowed_kwargs={LIBRARY_TF_PARAM},
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V2_4, MODEL_BACKEND_PB): _CustomSpec(
    model=GeoModelV2_4,
    validate_model_path=_validate_pb_model_folder,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V2_4},
    precision_subject="geo",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_TF): _CustomSpec(
    model=GeoModelV3_0,
    validate_model_path=_validate_tf_file,
    backends={
      MODEL_PRECISION_FP32: GeoTFBackendFP32V3_0,
      MODEL_PRECISION_FP16: GeoTFBackendFP16V3_0,
      MODEL_PRECISION_INT8: GeoTFBackendInt8V3_0,
    },
    precision_subject=None,
    allowed_kwargs={LIBRARY_TF_PARAM},
    checks_v3_0_tf_runtime=True,
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_PB): _CustomSpec(
    model=GeoModelV3_0,
    validate_model_path=_validate_pb_model_folder,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V3_0},
    precision_subject="geo",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_PT): _CustomSpec(
    model=GeoModelV3_0,
    validate_model_path=_validate_pt_file,
    backends={MODEL_PRECISION_FP32: GeoPTBackendFP32V3_0},
    precision_subject="geo pt",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V3_0, MODEL_BACKEND_ONNX): _CustomSpec(
    model=GeoModelV3_0,
    validate_model_path=_validate_onnx_file,
    backends={
      MODEL_PRECISION_FP32: GeoOnnxBackendFP32V3_0,
      MODEL_PRECISION_FP16: GeoOnnxBackendFP16V3_0,
    },
    precision_subject="geo onnx",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_TF): _CustomSpec(
    model=GeoModelV4_0,
    validate_model_path=_validate_tf_file,
    backends={
      MODEL_PRECISION_FP32: GeoTFBackendFP32V4_0,
      MODEL_PRECISION_FP16: GeoTFBackendFP16V4_0,
    },
    precision_subject="geo tf",
    allowed_kwargs={LIBRARY_TF_PARAM},
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_PB): _CustomSpec(
    model=GeoModelV4_0,
    validate_model_path=_validate_pb_model_folder,
    backends={MODEL_PRECISION_FP32: GeoPBBackendFP32V4_0},
    precision_subject="geo",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_PT): _CustomSpec(
    model=GeoModelV4_0,
    validate_model_path=_validate_pt_file,
    backends={MODEL_PRECISION_FP32: GeoPTBackendFP32V4_0},
    precision_subject="geo pt",
  ),
  (MODEL_TYPE_GEO, GEO_MODEL_VERSION_V4_0, MODEL_BACKEND_ONNX): _CustomSpec(
    model=GeoModelV4_0,
    validate_model_path=_validate_onnx_file,
    backends={
      MODEL_PRECISION_FP32: GeoOnnxBackendFP32V4_0,
      MODEL_PRECISION_FP16: GeoOnnxBackendFP16V4_0,
      MODEL_PRECISION_INT8: GeoOnnxBackendInt8V4_0,
    },
    precision_subject=None,
  ),
}


def _load_custom_model(
  model_type: MODEL_TYPES,
  version: ACOUSTIC_MODEL_VERSIONS | GEO_MODEL_VERSIONS,
  backend: MODEL_BACKENDS,
  precision: MODEL_PRECISIONS,
  model: Path,
  species_list: Path,
  check_validity: bool,
  tflite_info: CustomTFLiteInfo | None,
  model_kwargs: dict[str, object],
) -> ModelBase:
  spec = _CUSTOM_MODELS.get((model_type, version, backend))
  if spec is None:
    _raise_unsupported_backend(
      model_type,
      version,
      backend,
      _supported_backends(_CUSTOM_MODELS, model_type, version),
    )
  if spec.precision_subject is not None:
    _check_precision(precision, spec.backends, spec.precision_subject)
  model = spec.validate_model_path(model)
  model_kwargs = _validate_kwargs_allowed(model_kwargs, spec.allowed_kwargs)
  library = _validate_runtime(backend, model_kwargs, spec.checks_v3_0_tf_runtime)

  if spec.resolve is None:
    backend_type = spec.backends[precision]
  else:
    backend_type, check_validity = spec.resolve(
      spec,
      _CustomCall(
        version,
        precision,
        model,
        species_list,
        check_validity,
        library,
        model_kwargs,
        tflite_info,
      ),
    )
  return spec.model.load_custom(
    model,
    species_list,
    backend_type=backend_type,
    backend_kwargs=_backend_kwargs(library),
    check_validity=check_validity,
  )
