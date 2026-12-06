import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ordered_set import OrderedSet

from birdnet.core.backends import TFBackend, VersionedBackendProtocol
from birdnet.globals import (
  GEO_MODEL_VERSIONS,
  GEO_YEAR_ROUND_AGGREGATIONS,
  VALID_GEO_YEAR_ROUND_AGGREGATIONS,
)


@dataclass(frozen=True)
class ModelConfig:
  species_list: OrderedSet[str]
  path: Path
  version: GEO_MODEL_VERSIONS
  is_custom: bool
  backend_type: type[VersionedBackendProtocol]
  backend_kwargs: dict[str, Any]

  @property
  def n_species(self) -> int:
    return len(self.species_list)


@dataclass(frozen=True)
class ProcessingConfig:
  half_precision: bool
  device: str

  @classmethod
  def validate_device(
    cls,
    device: Any,  # noqa: ANN401
  ) -> str:
    if isinstance(device, str):
      if "GPU" not in device and "CPU" not in device:
        raise ValueError("device name must contain 'CPU' or 'GPU'")
    else:
      raise TypeError("device must be a string")
    return device

  @classmethod
  def validate_device_for_backend(
    cls, device: str, backend_type: type[VersionedBackendProtocol]
  ) -> None:
    if issubclass(backend_type, TFBackend) and device != "CPU":
      raise ValueError(
        f"device '{device}' is not available for the '{backend_type.name()}' "
        "backend: its TFLite interpreter runs on the CPU only, so device must "
        "be 'CPU'"
      )

  @classmethod
  def validate_half_precision(cls, half_precision: Any) -> bool:  # noqa: ANN401
    if not isinstance(half_precision, bool):
      raise TypeError("half precision must be a boolean")
    return half_precision


@dataclass(frozen=True)
class PredictionConfig:
  min_confidence: float

  @classmethod
  def validate_min_confidence(cls, min_confidence: Any) -> float:  # noqa: ANN401
    if not 0 <= min_confidence < 1.0:
      raise ValueError(
        "Value for 'min_confidence' is invalid! It needs to be in interval [0.0, 1.0)."
      )
    return float(min_confidence)


@dataclass(frozen=True)
class RunConfig:
  latitude: float
  longitude: float
  week: int | None
  year_round_aggregation: GEO_YEAR_ROUND_AGGREGATIONS

  @classmethod
  def validate_latitude(cls, latitude: Any) -> float:  # noqa: ANN401
    if not isinstance(latitude, numbers.Real):
      raise TypeError("latitude must be a float")
    value = float(latitude)
    if not -90 <= value <= 90:
      raise ValueError(
        "Value for 'latitude' is invalid! It needs to be in interval [-90, 90]."
      )
    return value

  @classmethod
  def validate_longitude(cls, longitude: Any) -> float:  # noqa: ANN401
    if not isinstance(longitude, numbers.Real):
      raise TypeError("longitude must be a float")
    value = float(longitude)
    if not -180 <= value <= 180:
      raise ValueError(
        "Value for 'longitude' is invalid! It needs to be in interval [-180, 180]."
      )
    return value

  @classmethod
  def validate_week(cls, week: Any) -> int | None:  # noqa: ANN401
    if week is None:
      return None

    if not isinstance(week, numbers.Integral):
      raise TypeError("Value for 'week' is invalid! It must be an integer.")
    # A NumPy integer becomes a Python int; a builtin int is kept as it is.
    value = week if isinstance(week, int) else int(week)

    if not (1 <= value <= 48):
      raise ValueError(
        "Value for 'week' is invalid! It needs to be either None or in"
        " interval [1, 48]."
      )

    return value

  @classmethod
  def validate_year_round_aggregation(
    cls, year_round_aggregation: Any  # noqa: ANN401
  ) -> GEO_YEAR_ROUND_AGGREGATIONS:
    if year_round_aggregation not in VALID_GEO_YEAR_ROUND_AGGREGATIONS:
      raise ValueError(
        "Value for 'year_round_aggregation' is invalid!"
        " It must be either 'max' or 'average'."
      )
    return year_round_aggregation


@dataclass(frozen=True)
class InferenceConfig:
  model_conf: ModelConfig
  processing_conf: ProcessingConfig
