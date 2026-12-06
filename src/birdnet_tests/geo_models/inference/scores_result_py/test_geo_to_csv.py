"""GeoPredictionResult.to_csv quotes a label that needs it and keeps the rest as is."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest
from ordered_set import OrderedSet

from birdnet.geo.inference.prediction_result import GeoPredictionResult

pytestmark = pytest.mark.no_tf


def _result(labels: list[str], scores: list[float]) -> GeoPredictionResult:
  return GeoPredictionResult(
    model_path=Path("/dummy/model.onnx"),
    model_version="3.0",
    model_precision="fp32",
    latitude=42.5,
    longitude=-76.45,
    week=20,
    species_masked=np.zeros(len(labels), dtype=bool),
    species_ids=np.arange(len(labels), dtype=np.uint16),
    species_probs=np.array(scores, dtype=np.float32),
    species_list=OrderedSet(labels),
  )


def test_labels_with_a_comma_or_a_quote_read_back_as_one_field(tmp_path: Path) -> None:
  # csv.reader keeps a quote inside an unquoted field as it is, so the quotes sit
  # where only a quoted field with doubled quotes reads back.
  labels = [
    "Molothrus ater_Коровий трупиал, буроголовый желтушник",
    '"Gymnorhina tibicen"_Australian Magpie',
    'Corvus corax_Raven, "Common"',
    "Spinus tristis_American Goldfinch",
  ]
  path = tmp_path / "result.csv"

  _result(labels, [0.75, 0.5, 0.375, 0.25]).to_csv(path, sort_by=None)

  with path.open(encoding="utf8", newline="") as f:
    rows = list(csv.reader(f))
  assert rows == [
    ["species_name", "confidence"],
    [labels[0], "0.75"],
    [labels[1], "0.5"],
    [labels[2], "0.375"],
    [labels[3], "0.25"],
  ]


def test_labels_without_special_characters_are_written_unquoted(
  tmp_path: Path,
) -> None:
  labels = [
    "Turdus merula_Amsel",
    "Spinus tristis_American Goldfinch",
    "Junco hyemalis_Dark-eyed Junco",
  ]
  path = tmp_path / "result.csv"

  _result(labels, [0.9, 0.2, 0.5]).to_csv(path)

  expected = (
    "species_name,confidence\n"
    "Junco hyemalis_Dark-eyed Junco,0.5\n"
    "Spinus tristis_American Goldfinch,0.20000000298023224\n"
    "Turdus merula_Amsel,0.8999999761581421\n"
  )
  # The file is written in text mode, so lines end as the platform ends them.
  assert path.read_bytes() == expected.replace("\n", os.linesep).encode("utf8")
