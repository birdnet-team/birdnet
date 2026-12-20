from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from ordered_set import OrderedSet

from birdnet.core.base import ResultBase

VAR_SPECIES_NAME = "species_name"
VAR_CONFIDENCE = "confidence"

NP_SPECIES_IDS_KEY = "species_ids"
NP_SPECIES_PROBS_KEY = "species_probs"
NP_SPECIES_MASKED_KEY = "species_masked"
NP_SPECIES_LIST_KEY = "species_list"

NP_LATITUDE_KEY = "latitude"
NP_LONGITUDE_KEY = "longitude"
NP_WEEK_KEY = "week"

if TYPE_CHECKING:
  import pandas as pd
  import pyarrow as pa


class GeoPredictionResult(ResultBase):
  """The scores of a geo model for one location, in one week or over the whole year.

  Returned by the ``predict`` method of :class:`birdnet.GeoModelV2_4`,
  :class:`birdnet.GeoModelV3_0` and :class:`birdnet.GeoModelV4_0` and by
  :meth:`birdnet.GeoPredictionSession.run`; its constructor is internal. It holds
  one score for every class of the model, in the order of the model's outputs,
  and a mask that marks the classes whose score is
  below the ``min_confidence`` of the prediction. The exports :meth:`to_csv`,
  :meth:`to_txt`, :meth:`to_set`, :meth:`to_dataframe`, :meth:`to_arrow_table` and
  :meth:`to_structured_array` hold only the classes that are not masked;
  :meth:`save` writes the whole result to a ``.npz`` file, which :meth:`load` reads.
  """

  def __init__(
    self,
    model_path: Path,
    model_version: str,
    model_precision: str,
    latitude: float,
    longitude: float,
    week: int,
    species_masked: np.ndarray,
    species_ids: np.ndarray,
    species_probs: np.ndarray,
    species_list: OrderedSet[str] | np.ndarray,
  ) -> None:
    super().__init__(
      model_path=model_path,
      model_version=model_version,
      model_precision=model_precision,
    )

    assert species_ids.dtype in (np.uint8, np.uint16, np.uint32, np.uint64)
    assert species_probs.dtype in (np.float16, np.float32)
    assert species_masked.dtype == bool
    assert (
      species_masked.shape
      == species_ids.shape
      == species_probs.shape
      == (len(species_list),)
    )

    # A session hands every result the same prebuilt array.
    if isinstance(species_list, np.ndarray):
      assert species_list.ndim == 1 and species_list.dtype.kind == "U"
      self._species_list = species_list
    else:
      max_len = max(map(len, species_list))
      self._species_list = np.array(list(species_list), dtype=f"<U{max_len}")
    self._species_probs = species_probs
    self._species_ids = species_ids
    self._species_masked = species_masked

    self._latitude = np.array([latitude], dtype=np.float32)
    self._longitude = np.array([longitude], dtype=np.float32)

    assert week == -1 or (1 <= week <= 48)
    self._week = np.array([week], dtype=np.int8)

  @property
  def memory_size_MiB(self) -> float:
    """Size of the result's NumPy arrays, in MiB (1,048,576 bytes).

    Counts the array data, not the Python objects around it. The ``species_list`` and
    ``species_ids`` arrays, which the results of one session share, count in full for
    each result.
    """
    return super().memory_size_MiB + (
      (
        self._species_ids.nbytes
        + self._species_probs.nbytes
        + self._species_masked.nbytes
        + self._species_list.nbytes
        + self._latitude.nbytes
        + self._longitude.nbytes
        + self._week.nbytes
      )
      / 1024**2
    )

  @property
  def latitude(self) -> float:
    """Latitude of the prediction, in decimal degrees.

    The value the model received: the latitude given, rounded to a 32-bit float, so
    it can differ from it in the last digits.
    """
    return float(self._latitude[0])

  @property
  def longitude(self) -> float:
    """Longitude of the prediction, in decimal degrees.

    The value the model received: the longitude given, rounded to a 32-bit float, so
    it can differ from it in the last digits (``-76.45`` reads ``-76.44999694824219``).
    """
    return float(self._longitude[0])

  @property
  def week(self) -> int:
    """Week of the prediction, from 1 to 48, or ``-1`` when it covers the whole year."""
    return int(self._week[0])

  @property
  def species_list(self) -> np.ndarray:
    """Labels of the model's classes, in the order of its outputs.

    A 1-D NumPy array of strings (dtype ``<U``, as wide as the longest label) with
    ``n_species`` entries, one for every class, masked or not; ``species_ids``,
    ``species_probs`` and ``species_masked`` follow its order. Official labels have the
    form ``Scientific name_Common name``. The results of one session share this array,
    which is read-only.
    """
    return self._species_list

  @property
  def species_ids(self) -> np.ndarray:
    """Position of each class in the model's output, ``0`` to ``n_species - 1``.

    A 1-D NumPy array, aligned with ``species_list``, of the smallest unsigned integer
    dtype that holds ``n_species - 1`` (``uint16`` for the official models). The
    results of one session share this array, which is read-only.
    """
    return self._species_ids

  @property
  def species_probs(self) -> np.ndarray:
    """Score of each class, aligned with ``species_list``.

    A 1-D NumPy array with ``n_species`` entries, ``float32``, or ``float16`` with
    ``half_precision=True``. The official models' scores lie between 0 and 1; they are
    scores, not calibrated probabilities. For the whole year, the 3.0 model's score of
    a class is the highest or the mean of its 48 weekly scores, as
    ``year_round_aggregation`` chose. Masked classes keep their scores here.
    """
    return self._species_probs

  @property
  def species_masked(self) -> np.ndarray:
    """Whether each class is masked, aligned with ``species_list``.

    A 1-D boolean NumPy array with ``n_species`` entries: ``True`` where the score is
    below the ``min_confidence`` of the prediction, which leaves the class out of
    every export, and ``False`` where the class is kept.
    """
    return self._species_masked

  @property
  def n_species(self) -> int:
    """Number of classes of the model, masked or not.

    The length of ``species_list``. The number of classes kept is
    ``len(result.to_set())``.
    """
    return len(self._species_list)

  def _get_extra_save_data(self) -> dict[str, np.ndarray]:
    return {
      NP_SPECIES_IDS_KEY: self._species_ids,
      NP_SPECIES_PROBS_KEY: self._species_probs,
      NP_SPECIES_MASKED_KEY: self._species_masked,
      NP_SPECIES_LIST_KEY: self._species_list,
      NP_LATITUDE_KEY: self._latitude,
      NP_LONGITUDE_KEY: self._longitude,
      NP_WEEK_KEY: self._week,
    }

  def _set_extra_load_data(self, data: dict[str, np.ndarray]) -> None:
    self._species_ids = data[NP_SPECIES_IDS_KEY]
    self._species_probs = data[NP_SPECIES_PROBS_KEY]
    self._species_masked = data[NP_SPECIES_MASKED_KEY]
    self._species_list = data[NP_SPECIES_LIST_KEY]
    self._latitude = data[NP_LATITUDE_KEY]
    self._longitude = data[NP_LONGITUDE_KEY]
    self._week = data[NP_WEEK_KEY]

  def to_structured_array(
    self,
    sort_by: Literal["species", "confidences"] | None = "species",
  ) -> np.ndarray:
    """Return the classes that are not masked as a NumPy structured array.

    One row per class whose score reached ``min_confidence``, with the fields
    ``species_name``, the label (dtype ``<U``, as wide as the longest label in the
    array), and ``confidence``, the score (the dtype of ``species_probs``).

    Args:
      sort_by: Order of the rows: ``"species"`` by label, in Unicode code point order,
        which for official labels is by scientific name; ``"confidences"`` by score,
        highest first; ``None`` in the order of the model's outputs.

    Returns:
      A 1-D structured array, empty (with ``species_name`` of dtype ``<U1``) when
      every class is masked.

    Raises:
      ValueError: ``sort_by`` has another value, and at least one class is kept.
    """
    unmasked_indices = ~self._species_masked
    unmasked_probs = self._species_probs[unmasked_indices]
    unmasked_species = self._species_list[unmasked_indices]

    n_predictions = len(unmasked_species)

    max_len = max(map(len, unmasked_species), default=1)
    dtype = [
      (VAR_SPECIES_NAME, f"<U{max_len}"),
      (VAR_CONFIDENCE, self._species_probs.dtype),
    ]

    structured_array = np.empty(n_predictions, dtype=dtype)

    if n_predictions == 0:
      return structured_array

    if sort_by is not None:
      if sort_by == "species":
        sorted_indices = np.argsort(unmasked_species)
      elif sort_by == "confidences":
        sorted_indices = np.argsort(unmasked_probs)[::-1]
      else:
        raise ValueError("sort_by must be either None, 'species' or 'confidences'")
      unmasked_species = unmasked_species[sorted_indices]
      unmasked_probs = unmasked_probs[sorted_indices]

    structured_array[VAR_SPECIES_NAME] = unmasked_species
    structured_array[VAR_CONFIDENCE] = unmasked_probs

    return structured_array

  def to_arrow_table(
    self,
    sort_by: Literal["species", "confidences"] | None = "species",
  ) -> pa.Table:
    """Return the classes that are not masked as a :class:`pyarrow.Table`.

    One row per class whose score reached ``min_confidence``, in the columns
    ``species_name`` (``string``), the label, and ``confidence`` (``float``, or
    ``halffloat`` for float16 scores), the score; neither column is nullable. The
    schema's metadata holds the number of classes of the model, not of rows, in decimal
    digits under the key ``n_species``; pyarrow returns both as bytes, as in
    ``{b"n_species": b"6522"}``.

    Args:
      sort_by: Order of the rows: ``"species"`` by label, in Unicode code point order,
        which for official labels is by scientific name; ``"confidences"`` by score,
        highest first; ``None`` in the order of the model's outputs.

    Raises:
      ValueError: ``sort_by`` has another value, and at least one class is kept.
    """
    import pyarrow as pa

    structured = self.to_structured_array(sort_by)

    arrow_arrays = {}
    arrow_arrays[VAR_SPECIES_NAME] = pa.array(
      structured[VAR_SPECIES_NAME], type=pa.string()
    )
    arrow_arrays[VAR_CONFIDENCE] = pa.array(
      structured[VAR_CONFIDENCE],
      type=pa.from_numpy_dtype(self._species_probs.dtype),
    )

    fields = [
      pa.field(VAR_SPECIES_NAME, arrow_arrays[VAR_SPECIES_NAME].type, nullable=False),
      pa.field(VAR_CONFIDENCE, arrow_arrays[VAR_CONFIDENCE].type, nullable=False),
    ]

    metadata: dict[bytes | str, bytes | str] | None = {
      "n_species": str(self.n_species),
    }

    schema_with_metadata = pa.schema(fields, metadata=metadata)
    table = pa.table(arrow_arrays, schema=schema_with_metadata)
    return table

  def to_dataframe(
    self, sort_by: Literal["species", "confidences"] | None = "species"
  ) -> pd.DataFrame:
    """Return the classes that are not masked as a :class:`pandas.DataFrame`.

    One row per class whose score reached ``min_confidence``, with a default integer
    index, in the columns ``species_name``, the label, and ``confidence``, the score
    (the dtype of ``species_probs``).

    Args:
      sort_by: Order of the rows: ``"species"`` by label, in Unicode code point order,
        which for official labels is by scientific name; ``"confidences"`` by score,
        highest first; ``None`` in the order of the model's outputs.

    Raises:
      ValueError: ``sort_by`` has another value, and at least one class is kept.
    """
    import pandas as pd

    df = pd.DataFrame(self.to_structured_array(sort_by), copy=True)
    return df

  def to_set(self) -> set[str]:
    """Return the labels of the classes that are not masked.

    The form the ``custom_species_list`` of an acoustic model's ``predict`` takes, to
    restrict its analysis to the species of the place and week. The set is empty when
    every class is masked, and an empty ``custom_species_list`` restricts nothing: the
    acoustic model then keeps every class, so check for it before you pass the set.
    The acoustic model raises a :exc:`ValueError` for a label it does not have: the geo
    and acoustic 2.4 models share their labels when loaded in the same ``lang``, but
    the 3.0 models do not, so match the labels by scientific name first and by English
    name for the rest. For BirdNET 3.0 and the geo 4.0 model,
    :meth:`birdnet.AcousticModelV3_0.species_list_for` returns the labels to pass.
    """
    structured = self.to_structured_array(sort_by=None)
    result = set(structured[VAR_SPECIES_NAME].tolist())
    return result

  def to_txt(
    self,
    txt_out_path: os.PathLike[str] | str,
    sort_by: Literal["species", "confidences"] | None = "species",
    encoding: str = "utf8",
  ) -> None:
    """Write the labels of the classes that are not masked to a text file.

    One label per line, without its score, and a line break after the last one; a
    single empty line when every class is masked. Lines end in the platform's line
    separator, ``os.linesep``. An acoustic model's ``custom_species_list`` takes the
    path of such a file and reads it as UTF-8, the default ``encoding``. Its labels
    must match the acoustic model's, as :meth:`to_set` describes, and a file without
    labels, from a result in which every class is masked, raises a :exc:`ValueError`
    there. An existing file is overwritten.

    Args:
      txt_out_path: File to write; its name must end in ``.txt``, in lowercase.
      sort_by: Order of the lines: ``"species"`` by label, in Unicode code point order,
        which for official labels is by scientific name; ``"confidences"`` by score,
        highest first; ``None`` in the order of the model's outputs.
      encoding: Text encoding of the file.

    Raises:
      ValueError: ``txt_out_path`` does not end in ``.txt``, or ``sort_by`` has
        another value and at least one class is kept. Nothing is written.
      LookupError: ``encoding`` names no known encoding. The file is created
        empty, or emptied.
      UnicodeEncodeError: A label holds a character that ``encoding`` cannot
        represent. The file is created empty, or emptied.
      FileNotFoundError: The folder of ``txt_out_path`` does not exist.
    """
    txt_out_path = Path(txt_out_path)
    if txt_out_path.suffix != ".txt":
      raise ValueError("Output path must have a .txt suffix")

    structured = self.to_structured_array(sort_by)

    with txt_out_path.open("w", encoding=encoding) as f:
      f.write("\n".join(structured[VAR_SPECIES_NAME]))
      f.write("\n")

  def to_csv(
    self,
    csv_out_path: os.PathLike[str] | str,
    sort_by: Literal["species", "confidences"] | None = "species",
    encoding: str = "utf8",
  ) -> None:
    """Write the classes that are not masked to a CSV file.

    The header line ``species_name,confidence`` comes first, then one row per class
    whose score reached ``min_confidence``: its label, and its score written as
    ``repr(float(score))`` (``0.8999999761581421`` for the 32-bit score 0.9). Python's
    ``csv`` module writes the rows with minimal quoting: a label that contains a comma,
    a double quote or a line feed is enclosed in double quotes, with its double quotes
    doubled. Lines end in the platform's line separator, ``os.linesep``. When every
    class is masked, only the header line is written. An existing file is overwritten.

    Args:
      csv_out_path: File to write; its name must end in ``.csv``, in lowercase.
      sort_by: Order of the rows: ``"species"`` by label, in Unicode code point order,
        which for official labels is by scientific name; ``"confidences"`` by score,
        highest first; ``None`` in the order of the model's outputs.
      encoding: Text encoding of the file.

    Raises:
      ValueError: ``csv_out_path`` does not end in ``.csv``, or ``sort_by`` has
        another value and at least one class is kept. Nothing is written.
      LookupError: ``encoding`` names no known encoding. The file is created
        empty, or emptied.
      UnicodeEncodeError: A label holds a character that ``encoding`` cannot
        represent. The file is left incomplete.
      FileNotFoundError: The folder of ``csv_out_path`` does not exist.
    """
    csv_out_path = Path(csv_out_path)
    if csv_out_path.suffix != ".csv":
      raise ValueError("Output path must have a .csv suffix")

    structured = self.to_structured_array(sort_by)

    with csv_out_path.open("w", encoding=encoding) as f:
      # Text mode writes each "\n" as the platform's line ending.
      writer = csv.writer(f, lineterminator="\n")
      writer.writerow((VAR_SPECIES_NAME, VAR_CONFIDENCE))
      for record in structured:
        # Formatted here: csv would call str(), which prints a float32 with fewer
        # digits.
        writer.writerow((record[VAR_SPECIES_NAME], f"{record[VAR_CONFIDENCE]}"))
