from __future__ import annotations

from typing import final

from ordered_set import OrderedSet

from birdnet.geo.models.base import GeoModelBase
from birdnet.globals import (
  GEO_MODEL_VERSION_V2_4,
  GEO_MODEL_VERSIONS,
  MODEL_TYPE_GEO,
  MODEL_TYPES,
)

_YEAR_ROUND_WEEK_INPUTS = (-1.0,)


class GeoDownloaderBaseV2_4:
  AVAILABLE_LANGUAGES: OrderedSet[str] = OrderedSet(
    (
      "af",
      "ar",
      "cs",
      "da",
      "de",
      "en_uk",
      "en_us",
      "es",
      "fi",
      "fr",
      "hu",
      "it",
      "ja",
      "ko",
      "nl",
      "no",
      "pl",
      "pt",
      "ro",
      "ru",
      "sk",
      "sl",
      "sv",
      "th",
      "tr",
      "uk",
      "zh",
    )
  )


class GeoModelV2_4(GeoModelBase):
  """The BirdNET 2.4 geo model.

  It predicts the species to expect at a location in a week of the year, or over the
  whole year: for a latitude and a longitude it returns a score for each of its 6,522
  classes, which are the classes and labels of the acoustic 2.4 model
  (:class:`birdnet.AcousticModelV2_4`), including its 11 classes that are not species.
  With both models loaded in the same ``lang``, the labels a prediction keeps, from
  :meth:`birdnet.GeoPredictionResult.to_set`, restrict an acoustic 2.4 analysis to
  the species of a place and season.

  Get an instance from :func:`birdnet.load`, for example
  ``birdnet.load("geo", "2.4", "tf")``, with the ``tf`` or ``pb`` backend; a custom geo
  model trained for 2.4 loads into this class with :func:`birdnet.load_custom`.
  Predictions run in the calling process. For the whole year the model runs once, on
  its own input for the whole year, so ``year_round_aggregation`` has no effect.
  """

  @classmethod
  @final
  def get_version(cls) -> GEO_MODEL_VERSIONS:
    """Return ``"2.4"``, the version of the BirdNET 2.4 geo model.

    The results of the model record it as ``model_version``.
    """
    return GEO_MODEL_VERSION_V2_4

  @classmethod
  @final
  def get_model_type(cls) -> MODEL_TYPES:
    """Return the model type, ``"geo"``, as :func:`birdnet.load` takes it."""
    return MODEL_TYPE_GEO

  @classmethod
  @final
  def get_n_classes(cls) -> int:
    """Return the number of classes of the official 2.4 output, 6,522.

    The label list of the acoustic 2.4 model, so it includes that model's 11
    classes that are not species, such as Dog, Engine and Noise.

    .. versionadded:: 1.4.0
    """
    return 6522
