from abc import abstractmethod
from pathlib import Path
from typing import Any, Self

from ordered_set import OrderedSet

from birdnet.core.backends import BackendLoader, VersionedGeoBackendProtocol
from birdnet.core.base import ModelBase
from birdnet.geo.inference.prediction_result import GeoPredictionResult
from birdnet.geo.inference.session import GeoPredictionSession
from birdnet.globals import (
  GEO_MODEL_VERSIONS,
  GEO_YEAR_ROUND_AGGREGATION_MAX,
  GEO_YEAR_ROUND_AGGREGATIONS,
)
from birdnet.utils.species_lists import validate_species_list


class GeoModelBase(ModelBase):
  def __init__(
    self,
    model_path: Path,
    species_list: OrderedSet[str],
    is_custom_model: bool,
    backend_type: type[VersionedGeoBackendProtocol],
    backend_kwargs: dict[str, Any],
  ) -> None:
    super().__init__(model_path, species_list, is_custom_model)
    self._backend_type = backend_type
    self._backend_kwargs = backend_kwargs

  @property
  def backend_type(self) -> type[VersionedGeoBackendProtocol]:
    """Backend class a session loads the model with.

    Backend classes are internal to birdnet and not part of its public API.
    """
    return self._backend_type

  @property
  def backend_kwargs(self) -> dict[str, Any]:
    """Options the backend is created with.

    For the ``tf`` backend they name the TFLite library chosen at load time, otherwise
    they are empty. Internal to birdnet, like ``backend_type``.
    """
    return self._backend_kwargs

  @classmethod
  def load(
    cls,
    model_path: Path,
    species_list: OrderedSet[str],
    backend_type: type[VersionedGeoBackendProtocol],
    backend_kwargs: dict[str, Any],
  ) -> Self:
    return cls(
      model_path,
      species_list,
      is_custom_model=False,
      backend_type=backend_type,
      backend_kwargs=backend_kwargs,
    )

  @classmethod
  def load_custom(
    cls,
    model_path: Path,
    species_list: Path,
    backend_type: type[VersionedGeoBackendProtocol],
    backend_kwargs: dict[str, Any],
    check_validity: bool,
  ) -> Self:
    assert model_path.exists()
    assert species_list.is_file()

    loaded_species_list = validate_species_list(species_list)

    if check_validity:
      n_species_in_model = BackendLoader.check_model_can_be_loaded(
        model_path, backend_type, backend_kwargs
      )

      if n_species_in_model != len(loaded_species_list):
        raise ValueError(
          f"Model '{model_path.absolute()}' has {n_species_in_model} outputs, "
          f"but species list '{species_list.absolute()}' "
          f"has {len(loaded_species_list)} species!"
        )

    return cls(
      model_path,
      loaded_species_list,
      is_custom_model=True,
      backend_type=backend_type,
      backend_kwargs=backend_kwargs,
    )

  @classmethod
  @abstractmethod
  def get_version(cls) -> GEO_MODEL_VERSIONS:
    """Return the version of the model, ``"2.4"``, ``"3.0"`` or ``"4.0"``.

    The results of the model record it as ``model_version``.
    """

  def predict_session(
    self,
    /,
    *,
    min_confidence: float = 0.03,
    half_precision: bool = False,
    device: str = "CPU",
  ) -> GeoPredictionSession:
    """Create a session that keeps the model loaded across any number of predictions.

    Creating the session checks its parameters but loads nothing. Use it in a ``with``
    block: entering it loads the model into the calling process, and leaving it
    unloads the model again. Inside the block, the session's ``run`` predicts for one
    location and week per call, with the settings given here, so the load is paid
    once for many locations or weeks. No process is started.

    Args:
      min_confidence: Threshold on the scores, from 0.0 up to but not including 1.0: a
        class whose score is below it is masked in the result and left out of its
        exports. ``0.0`` keeps every class.
      half_precision: Cast the scores to float16 after inference; inference itself
        runs at the model's precision, which the result's ``model_precision`` names.
      device: Where the model runs: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``). The ``tf`` backend runs on the CPU
        only and rejects any other device when the session is created. A GPU that
        another backend cannot use, as on a Mac for ``pt`` and ``onnx``, raises a
        :exc:`ValueError` when the model loads, that is, when the session is entered.

    Returns:
      GeoPredictionSession: The session, with its model not loaded yet.

    Raises:
      ValueError: ``min_confidence`` is out of range, ``device`` contains neither
        ``"CPU"`` nor ``"GPU"``, or the ``tf`` backend is given a ``device`` other
        than ``"CPU"``.
      TypeError: ``half_precision`` is not a ``bool``, ``device`` is not a ``str``, or
        ``min_confidence`` is not a number.
    """
    return GeoPredictionSession(
      species_list=self.species_list,
      model_path=self.model_path,
      model_is_custom=self.is_custom_model,
      model_version=self.get_version(),
      model_backend_type=self.backend_type,
      model_backend_custom_kwargs=self.backend_kwargs,
      min_confidence=min_confidence,
      half_precision=half_precision,
      device=device,
    )

  def predict(
    self,
    latitude: float,
    longitude: float,
    /,
    *,
    week: int | None = None,
    year_round_aggregation: GEO_YEAR_ROUND_AGGREGATIONS = GEO_YEAR_ROUND_AGGREGATION_MAX,  # noqa: E501
    min_confidence: float = 0.03,
    half_precision: bool = False,
    device: str = "CPU",
  ) -> GeoPredictionResult:
    """Predict the species to expect at a location in a week, or over the whole year.

    Loads the model, runs one prediction and unloads the model again, all in the
    calling process. For several locations or weeks, create one session with
    ``predict_session(..)`` and call its ``run`` for each, so the model loads once.

    Args:
      latitude: Latitude in decimal degrees, from -90 (south) to 90 (north).
      longitude: Longitude in decimal degrees, from -180 (west) to 180 (east).
      week: Week of the year, an integer from 1 to 48. The BirdNET-Analyzer
        documentation counts the weeks four to a month, so they are not calendar
        weeks: the third week of May is week 19. ``None`` predicts for the whole
        year, and the result's ``week`` is then ``-1``.
      year_round_aggregation: How a prediction for the whole year combines the
        weeks: ``"max"`` keeps the highest of a class's 48 weekly scores,
        ``"average"`` their mean. The 3.0 and 4.0 models run the 48 weeks; the 2.4
        model has an input for the whole year, runs once and ignores this option. It
        is checked even when ``week`` is given, where it has no effect.
      min_confidence: Threshold on the scores, from 0.0 up to but not including 1.0: a
        class whose score is below it is masked in the result and left out of its
        exports. ``0.0`` keeps every class.
      half_precision: Cast the scores to float16 after inference; inference itself
        runs at the model's precision, which the result's ``model_precision`` names.
      device: Where the model runs: ``"CPU"``, ``"GPU"`` (the first GPU) or
        ``"GPU:N"`` (the GPU with index ``N``). The ``tf`` backend runs on the CPU
        only and rejects any other device before the model loads. A GPU that another
        backend cannot use, as on a Mac for ``pt`` and ``onnx``, raises a
        :exc:`ValueError` when the model loads.

    Returns:
      GeoPredictionResult: The score of every class of the model, with those below
      ``min_confidence`` masked.

    Raises:
      ValueError: ``latitude``, ``longitude``, ``week`` or ``min_confidence`` is out
        of range, ``year_round_aggregation`` is neither ``"max"`` nor ``"average"``,
        ``device`` contains neither ``"CPU"`` nor ``"GPU"``, the ``tf`` backend is
        given a ``device`` other than ``"CPU"``, or the backend cannot use the GPU
        requested.
      TypeError: ``latitude`` or ``longitude`` is not a real number, ``week`` is
        neither an integer nor ``None``, ``half_precision`` is not a ``bool``,
        ``device`` is not a ``str``, or ``min_confidence`` is not a number.
      RuntimeError: The ``pb`` backend cannot run the model on the GPU because
        TensorFlow's oneDNN optimizations are on; the message names the ways out.
    """
    with self.predict_session(
      min_confidence=min_confidence,
      half_precision=half_precision,
      device=device,
    ) as session:
      return session.run(
        latitude,
        longitude,
        week=week,
        year_round_aggregation=year_round_aggregation,
      )
