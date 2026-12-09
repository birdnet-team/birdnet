from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Any, Self

import numpy as np
from ordered_set import OrderedSet

from birdnet.core.backends import (
  BackendLoader,
  VersionedGeoBackendProtocol,
)
from birdnet.core.base import SessionBase
from birdnet.geo.inference.configs import (
  InferenceConfig,
  ModelConfig,
  PredictionConfig,
  ProcessingConfig,
  RunConfig,
)
from birdnet.geo.inference.prediction_result import GeoPredictionResult
from birdnet.globals import (
  GEO_MODEL_VERSIONS,
  GEO_YEAR_ROUND_AGGREGATION_MAX,
  GEO_YEAR_ROUND_AGGREGATIONS,
)
from birdnet.utils.dtypes import get_uint_dtype


class GeoSessionBase(SessionBase, ABC):
  def __init__(
    self,
    conf: InferenceConfig,
    specific_config: PredictionConfig,
  ) -> None:
    self._conf = conf
    self._specific_config = specific_config
    # Built once and shared, read-only, by every result of this session.
    species_list = conf.model_conf.species_list
    max_len = max(map(len, species_list))
    self._species_list = np.array(list(species_list), dtype=f"<U{max_len}")
    n_species = conf.model_conf.n_species
    self._species_ids = np.arange(
      n_species, dtype=get_uint_dtype(max(0, n_species - 1))
    )
    self._species_list.setflags(write=False)
    self._species_ids.setflags(write=False)
    self._backend: VersionedGeoBackendProtocol | None = None
    self._backend_loader: BackendLoader | None = None
    self._is_initialized = False
    super().__init__()

  def __enter__(self) -> Self:
    if self._is_initialized:
      raise RuntimeError(
        "This session is already open: 'with session:' cannot be nested. Use the "
        "open session, or create another one with predict_session(..)."
      )

    self._backend_loader = BackendLoader(
      model_path=self._conf.model_conf.path,
      backend_type=self._conf.model_conf.backend_type,
      backend_kwargs=self._conf.model_conf.backend_kwargs,
    )

    self._backend = self._backend_loader.load_backend(
      self._conf.processing_conf.device, self._conf.processing_conf.half_precision
    )

    self._is_initialized = True
    return self

  def _predict(self, samples: np.ndarray) -> np.ndarray:
    assert self._backend is not None
    # An export with a fixed batch dimension takes the weeks of a year in parts.
    max_batch = self._backend.max_batch_size()
    if max_batch is None or len(samples) <= max_batch:
      return self._predict_batch(samples)
    return np.concatenate(
      [
        self._predict_batch(samples[start : start + max_batch])
        for start in range(0, len(samples), max_batch)
      ]
    )

  def _predict_batch(self, samples: np.ndarray) -> np.ndarray:
    # Go through the backend's transfer methods instead of handing it the NumPy
    # array directly: the TF/ONNX backends pass it through, while the PB and PT
    # backends need their own tensor type on the target device.
    assert self._backend is not None
    batch = self._backend.copy_to_device(samples)
    prediction = self._backend.predict(batch)
    # Guarded here, as in the acoustic worker: PBBackend.half_precision casts
    # regardless of the flag it was loaded with.
    if self._conf.processing_conf.half_precision:
      prediction = self._backend.half_precision(prediction)
    return self._backend.copy_from_device(prediction)

  def _run(self, run_config: RunConfig) -> GeoPredictionResult:
    if not self._is_initialized:
      raise RuntimeError(
        "This session is not open: call run() inside a 'with session:' block."
      )
    assert self._backend is not None

    if run_config.week is None:
      week_inputs = self._backend.year_round_week_inputs()
      samples = np.array(
        [
          [run_config.latitude, run_config.longitude, week_input]
          for week_input in week_inputs
        ],
        dtype=np.float32,
      )
      res_batch = self._predict(samples)
      if len(week_inputs) == 1:
        res = np.squeeze(res_batch, axis=0)
      else:
        if run_config.year_round_aggregation == GEO_YEAR_ROUND_AGGREGATION_MAX:
          res = np.max(res_batch, axis=0)
        else:
          res = np.mean(res_batch, axis=0)
      result_week = -1
    else:
      sample = np.expand_dims(
        np.array(
          [run_config.latitude, run_config.longitude, run_config.week],
          dtype=np.float32,
        ),
        0,
      )
      res = np.squeeze(self._predict(sample), axis=0)
      result_week = run_config.week

    invalid_mask = res < self._specific_config.min_confidence
    prediction = GeoPredictionResult(
      model_path=self._conf.model_conf.path,
      model_version=self._conf.model_conf.version,
      model_precision=self._backend.precision(),
      latitude=run_config.latitude,
      longitude=run_config.longitude,
      week=result_week,
      species_list=self._species_list,
      species_probs=res,
      species_ids=self._species_ids,
      species_masked=invalid_mask,
    )

    return prediction

  def __exit__(self, *args) -> None:  # noqa: ANN002
    assert self._is_initialized
    assert self._backend_loader is not None
    self._backend_loader.unload_backend()
    self._backend = None
    self._backend_loader = None
    self._is_initialized = False


class GeoPredictionSession(GeoSessionBase):
  """A geo model kept loaded for any number of predictions.

  Obtain it from the ``predict_session(..)`` method of a geo model
  (:class:`birdnet.GeoModelV2_4`, :class:`birdnet.GeoModelV3_0` or
  :class:`birdnet.GeoModelV4_0`); its constructor is internal. Its settings,
  ``min_confidence``, ``half_precision`` and ``device``, are fixed when it is created,
  while the location, the week and ``year_round_aggregation`` change from run to run.
  Everything happens in the calling process: the session starts no process, and
  :meth:`run` blocks until its result is ready.

  The life of a session:

  - Creating it validates its settings and raises on an invalid one, such as a device
    other than ``"CPU"`` for the ``tf`` backend; the model is not loaded yet.
  - Entering ``with session:`` loads the model into the calling process; a GPU that
    another backend cannot use raises :exc:`ValueError` here. Entering a session that
    is already open raises :exc:`RuntimeError`.
  - Inside the block, :meth:`run` can be called any number of times; each call runs
    one inference and returns a new result. Outside the block it raises
    :exc:`RuntimeError`.
  - Leaving the block unloads the model. The session can be entered again later,
    which loads it again.

  The ``pb`` backend sets the environment variable ``CUDA_VISIBLE_DEVICES`` of the
  calling process when it loads, to an empty value on the CPU and to the GPU's index on
  a GPU, and leaves it set, so processes started later with ``spawn`` or ``fork``
  inherit it.

  Example:
    The species expected at one place in week 16 but not in week 40::

      import birdnet

      model = birdnet.load("geo", "3.0", "onnx")
      with model.predict_session(min_confidence=0.1) as session:
        spring = session.run(42.5, -76.45, week=16)
        autumn = session.run(42.5, -76.45, week=40)
      print(sorted(spring.to_set() - autumn.to_set()))
  """

  def __init__(
    self,
    species_list: OrderedSet[str],
    model_path: Path,
    model_is_custom: bool,
    model_version: GEO_MODEL_VERSIONS,
    model_backend_type: type[VersionedGeoBackendProtocol],
    model_backend_custom_kwargs: dict[str, Any],
    *,
    min_confidence: float,
    half_precision: bool,
    device: str,
  ) -> None:
    assert len(species_list) > 0
    assert model_path.exists()
    assert model_backend_custom_kwargs is not None

    half_precision = ProcessingConfig.validate_half_precision(half_precision)

    min_confidence = PredictionConfig.validate_min_confidence(min_confidence)

    device = ProcessingConfig.validate_device(device)
    ProcessingConfig.validate_device_for_backend(device, model_backend_type)

    super().__init__(
      conf=InferenceConfig(
        model_conf=ModelConfig(
          species_list=species_list,
          path=model_path,
          is_custom=model_is_custom,
          version=model_version,
          backend_type=model_backend_type,
          backend_kwargs=model_backend_custom_kwargs,
        ),
        processing_conf=ProcessingConfig(
          half_precision=half_precision,
          device=ProcessingConfig.validate_device(device),
        ),
      ),
      specific_config=PredictionConfig(
        min_confidence=min_confidence,
      ),
    )

  def run(
    self,
    latitude: float,
    longitude: float,
    /,
    *,
    week: int | None = None,
    year_round_aggregation: GEO_YEAR_ROUND_AGGREGATIONS = GEO_YEAR_ROUND_AGGREGATION_MAX,  # noqa: E501
  ) -> GeoPredictionResult:
    """Predict the species to expect at a location in a week, or over the whole year.

    Runs one inference with the loaded model, in the calling process, and blocks until
    the result is ready. Call it inside the session's ``with`` block.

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

    Returns:
      The score of every class of the model, with those below the session's
      ``min_confidence`` masked. The results of one session share their read-only
      ``species_list`` and ``species_ids`` arrays.

    Raises:
      ValueError: ``latitude``, ``longitude`` or ``week`` is out of range, or
        ``year_round_aggregation`` is neither ``"max"`` nor ``"average"``.
      TypeError: ``latitude`` or ``longitude`` is not a real number, or ``week`` is
        neither an integer nor ``None``.
      RuntimeError: The session is not open, that is, this is called outside its
        ``with`` block. Also when the ``pb`` backend cannot run the model on the GPU
        because TensorFlow's oneDNN optimizations are on; the message names the ways
        out.
    """
    latitude = RunConfig.validate_latitude(latitude)
    longitude = RunConfig.validate_longitude(longitude)
    week = RunConfig.validate_week(week)
    year_round_aggregation = RunConfig.validate_year_round_aggregation(
      year_round_aggregation
    )

    return self._run(
      RunConfig(
        latitude=latitude,
        longitude=longitude,
        week=week,
        year_round_aggregation=year_round_aggregation,
      ),
    )
