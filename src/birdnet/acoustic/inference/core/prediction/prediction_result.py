from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ordered_set import OrderedSet

from birdnet.acoustic.inference.core.prediction.prediction_tensor import (
  AcousticPredictionTensor,
)
from birdnet.acoustic.inference.core.result_base import (
  VAR_END_TIME,
  VAR_INPUT,
  VAR_START_TIME,
  AcousticResultBase,
  take_as_objects,
)
from birdnet.utils.csv_format import format_input_for_csv, hms_centis_fast

if TYPE_CHECKING:
  import pyarrow as pa

VAR_SPECIES_NAME = "species_name"
VAR_CONFIDENCE = "confidence"

NP_SPECIES_IDS_KEY = "species_ids"
NP_SPECIES_PROBS_KEY = "species_probs"
NP_SPECIES_MASKED_KEY = "species_masked"
NP_SPECIES_LIST_KEY = "species_list"
NP_UNPROCESSABLE_INPUTS_KEY = "unprocessable_inputs"


class AcousticPredictionResultBase(AcousticResultBase):
  """Result of a prediction: the best-scoring classes of every segment of every input.

  Returned by ``predict`` and ``predict_arrays`` of the acoustic models, such as
  :meth:`birdnet.AcousticModelV3_0.predict`, and by
  :meth:`birdnet.AcousticPredictionSession.run` and
  :meth:`birdnet.AcousticPredictionSession.run_arrays`; ``on_file_complete``
  receives one per file. An analysis returns one of the two subclasses:
  :class:`birdnet.AcousticFilePredictionResult` for files,
  :class:`birdnet.AcousticDataPredictionResult` for arrays.

  The arrays ``species_ids``, ``species_probs`` and ``species_masked`` share the
  shape ``(n_inputs, max_n_segments, top_k)``. The ``top_k`` slots of a segment
  are in no particular order, and only the slots that ``species_masked`` leaves
  unmasked hold detections. ``to_structured_array()`` and the exports built on it
  (``to_dataframe()``, ``to_arrow_table()``, ``to_parquet()``, ``to_csv()``) list
  the detections only, sorted by input, segment and descending score.

  ``save()`` writes the arrays to a ``.npz`` file under their property names
  (``species_ids``, ``species_probs``, ``species_masked``, ``species_list``,
  ``unprocessable_inputs``, ``inputs``, ``input_durations``), and each setting
  (``segment_duration_s``, ``overlap_duration_s``, ``speed``, ``model_path``,
  ``model_version``, ``model_precision``, ``model_fmin``, ``model_fmax``,
  ``model_sr``) as an array of one element. ``load()`` of the same class
  restores the result with identical arrays.
  """

  def __init__(
    self,
    inputs: np.ndarray,
    input_durations: np.ndarray,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
    species_list: OrderedSet[str],
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    tensor: AcousticPredictionTensor,
    species_list_array: np.ndarray | None = None,
  ) -> None:
    super().__init__(
      inputs=inputs,
      input_durations=input_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
    )
    species_ids, species_probs, species_masked = tensor.arrays()
    assert species_ids.dtype in (np.uint8, np.uint16, np.uint32, np.uint64)
    assert species_probs.dtype in (np.float16, np.float32)
    assert species_masked.dtype == bool
    assert tensor.unprocessable_inputs.dtype in (
      np.uint8,
      np.uint16,
      np.uint32,
      np.uint64,
    )

    # A caller may pass a prebuilt species-name array to avoid rebuilding it per
    # result (e.g. the per-file completion path constructs one result per file
    # from the same species list). The array is immutable and identical for all
    # results of a run.
    if species_list_array is not None:
      self._species_list = species_list_array
    else:
      max_len = max(map(len, species_list))
      self._species_list = np.array(list(species_list), dtype=f"<U{max_len}")
    self._species_probs = species_probs
    self._species_ids = species_ids
    self._species_masked = species_masked
    self._unprocessable_inputs = tensor.unprocessable_inputs

  @property
  def memory_size_MiB(self) -> float:
    return super().memory_size_MiB + (
      (
        self._species_ids.nbytes
        + self._species_probs.nbytes
        + self._species_masked.nbytes
        + self._species_list.nbytes
        + self._unprocessable_inputs.nbytes
      )
      / 1024**2
    )

  @property
  def species_list(self) -> np.ndarray:
    """Labels of all the model's classes, which ``species_ids`` index.

    A NumPy string array (dtype ``<U``) of ``n_species`` labels in the order of
    the model's outputs, whether or not ``custom_species_list`` filtered the run:
    ``species_list[i]`` names class ``i``. Official BirdNET labels have the form
    ``Scientific name_Common name``, with the common name in the language the
    model was loaded with; Perch v2 labels are scientific names and sound class
    names, and a custom classifier's labels come from its species list file. The
    results that one session passes to ``on_file_complete`` share one read-only
    array.
    """
    return self._species_list

  @property
  def species_ids(self) -> np.ndarray:
    """Class of each top-k slot, as an index into ``species_list``.

    Shape ``(n_inputs, max_n_segments, top_k)``: axis 0 follows ``inputs``, axis
    1 is the segment index (segment ``j`` starts at ``j * float(hop_duration_s)``,
    as ``hop_duration_s`` is a NumPy scalar, float16 by default), and axis 2 holds
    the ``top_k`` slots of a segment in no particular order, neither by score nor
    by class; rank the unmasked slots by ``species_probs`` to find a
    segment's best class. The dtype is the smallest unsigned integer type that
    holds ``n_species - 1`` (``uint16`` for the official models). Only slots
    where ``species_masked`` is ``False`` hold a detection. Elsewhere the value is
    undefined and may lie outside ``species_list``, so select with the mask
    first, for example ``species_ids[~species_masked]``.
    """
    return self._species_ids

  @property
  def species_probs(self) -> np.ndarray:
    """Score of each top-k slot, aligned with ``species_ids``.

    Same shape and axes as ``species_ids``; float32, or float16 with
    ``half_precision=True``. The values are scores as the run produced them:
    between 0 and 1 by default, but logits when the run kept the raw output of a
    model that outputs logits (``apply_sigmoid=False``, the default of Perch v2),
    and with ``apply_softmax=True`` the softmax over all the model's classes of
    the segment. They are not calibrated probabilities. Only slots where
    ``species_masked`` is ``False`` hold a detection. Elsewhere the value is
    undefined, so select with the mask first, for example
    ``species_probs[~species_masked]``.
    """
    return self._species_probs

  @property
  def species_masked(self) -> np.ndarray:
    """Whether each top-k slot holds no detection.

    Same shape and axes as ``species_ids``; dtype ``bool``. ``True`` (masked)
    marks a slot whose score lies below the threshold of its class, whose class
    is not in ``custom_species_list``, whose segment lies past the end of its
    input (the segment axis is sized for the longest input), or whose input is
    unprocessable. ``False`` marks a detection: a class whose score reached its
    threshold and that ``custom_species_list`` keeps. A segment has fewer than
    ``top_k`` detections when fewer classes pass, and none when none does.
    """
    return self._species_masked

  @property
  def n_species(self) -> int:
    """Number of labels in ``species_list``, one per class of the model.

    Not the length of ``custom_species_list``, which only masks slots.
    """
    return len(self._species_list)

  @property
  def max_n_segments(self) -> int:
    """Length of the segment axis (axis 1) of the arrays, shared by all inputs.

    At least the segment count of the longest input, and possibly larger when
    the run set ``max_audio_duration_min``. The positions past an input's own
    last segment are masked. A result passed to ``on_file_complete`` holds
    exactly the segments of its file, none for an unprocessable file. 0 in the
    result a run with ``keep_result=False`` returns.
    """
    return int(self._species_ids.shape[1])

  @property
  def top_k(self) -> int:
    """Number of slots per segment (axis 2 of the arrays).

    The ``top_k`` of the run. When it was ``None``, the number of detections in
    the segment with the most of them, and 1 when no segment has one; a result
    passed to ``on_file_complete`` counts the segments of its file only.

    .. versionchanged:: 1.7.0
       It was ``n_species`` when the ``top_k`` of the run was ``None``.
    """
    return int(self._species_ids.shape[2])

  @property
  def unprocessable_inputs(self) -> np.ndarray:
    """Indices into ``inputs`` of the inputs that could not be processed.

    A one-dimensional array of unsigned integers in ascending order, empty when
    every input was processed. Such an input, for example a file that cannot be
    opened as audio, does not fail the run: all its slots are masked, so it has no
    rows in the exports. A property here; the encoding results have the method
    ``unprocessable_inputs()`` instead.
    """
    return self._unprocessable_inputs

  def _get_extra_save_data(self) -> dict[str, np.ndarray]:
    return super()._get_extra_save_data() | {
      NP_SPECIES_IDS_KEY: self._species_ids,
      NP_SPECIES_PROBS_KEY: self._species_probs,
      NP_SPECIES_MASKED_KEY: self._species_masked,
      NP_SPECIES_LIST_KEY: self._species_list,
      NP_UNPROCESSABLE_INPUTS_KEY: self._unprocessable_inputs,
    }

  def _set_extra_load_data(self, data: dict[str, np.ndarray]) -> None:
    super()._set_extra_load_data(data)
    self._species_ids = data[NP_SPECIES_IDS_KEY]
    self._species_probs = data[NP_SPECIES_PROBS_KEY]
    self._species_masked = data[NP_SPECIES_MASKED_KEY]
    self._species_list = data[NP_SPECIES_LIST_KEY]
    self._unprocessable_inputs = data[NP_UNPROCESSABLE_INPUTS_KEY]

  def to_structured_array(self) -> np.ndarray:
    """Return the detections as a NumPy structured array, one row per detection.

    A detection is a slot that ``species_masked`` leaves unmasked. The fields, in
    this order:

    - ``input``: the input as in ``inputs``: the path as a Python ``str`` (dtype
      ``object``) in a file result, the array index (unsigned integer) in an
      array result.
    - ``start_time``: start of the segment in seconds of the recording,
      ``segment index * float(hop_duration_s)``.
    - ``end_time``: ``start_time + segment_duration_s * speed``, clipped to the
      input's duration in ``input_durations``.
    - ``species_name``: the label from ``species_list``, a Python ``str`` (dtype
      ``object``).
    - ``confidence``: the score from ``species_probs``, in its dtype.

    ``start_time`` and ``end_time`` are float32, or float64 when
    ``input_durations`` is float64. The rows are sorted by input in the order of
    ``inputs``, then by segment, then by descending score; equal scores of one
    segment stay in an arbitrary order. Unprocessable inputs have no rows. Each
    call builds a new array.

    Returns:
      A one-dimensional structured array, empty when there is no detection.
    """
    valid_mask = ~self._species_masked
    valid_indices = np.where(valid_mask)
    del valid_mask

    n_predictions = len(valid_indices[0])
    time_dtype = self._time_dtype
    dtype = [
      (VAR_INPUT, self._input_dtype),
      (VAR_START_TIME, time_dtype),
      (VAR_END_TIME, time_dtype),
      (VAR_SPECIES_NAME, object),
      (VAR_CONFIDENCE, self._species_probs.dtype),
    ]

    structured_array = np.empty(n_predictions, dtype=dtype)
    del dtype

    if n_predictions == 0:
      return structured_array
    del n_predictions

    file_idx_flat = valid_indices[0]
    chunk_idx_flat = valid_indices[1]
    confidences_flat = self._species_probs[valid_indices]

    sort_keys = (
      -confidences_flat,
      chunk_idx_flat,
      file_idx_flat,
    )
    sort_indices = np.lexsort(sort_keys)
    del sort_keys
    del confidences_flat

    file_idx_flat = file_idx_flat[sort_indices]
    chunk_idx_flat = chunk_idx_flat[sort_indices]
    valid_indices = (
      valid_indices[0][sort_indices],
      valid_indices[1][sort_indices],
      valid_indices[2][sort_indices],
    )
    del sort_indices

    self._fill_shared_columns(structured_array, file_idx_flat, chunk_idx_flat)
    del file_idx_flat
    del chunk_idx_flat
    structured_array[VAR_SPECIES_NAME] = take_as_objects(
      self._species_list, self._species_ids[valid_indices]
    )
    structured_array[VAR_CONFIDENCE] = self._species_probs[valid_indices]
    del valid_indices

    return structured_array

  def to_arrow_table(self) -> pa.Table:
    """Return the detections as a PyArrow table, with the run's settings as metadata.

    The rows and columns of ``to_structured_array()``, every column
    non-nullable:

    - ``input``: dictionary-encoded, with ``string`` values in a file result and
      the unsigned integer type of ``inputs`` in an array result.
    - ``start_time``, ``end_time``: ``float`` (32-bit), or ``double`` where
      ``to_structured_array()`` has float64.
    - ``species_name``: dictionary-encoded, with ``string`` values.
    - ``confidence``: ``float``, or ``halffloat`` with ``half_precision=True``.

    The schema metadata holds ``segment_duration_s``, ``overlap_duration_s``,
    ``speed``, ``n_inputs``, ``n_species``, ``model_path``, ``model_version``,
    ``model_fmin``, ``model_fmax``, ``model_sr`` and ``model_precision``, each the
    value of the property of that name as text. An empty result keeps the same
    schema.

    Returns:
      The table, with one row per row of ``to_structured_array()``.
    """
    import pyarrow as pa

    structured = self.to_structured_array()

    arrow_arrays = self._arrow_shared_columns(structured)
    arrow_arrays[VAR_SPECIES_NAME] = pa.array(
      structured[VAR_SPECIES_NAME], type=pa.string()
    ).dictionary_encode()
    arrow_arrays[VAR_CONFIDENCE] = pa.array(
      structured[VAR_CONFIDENCE],
      type=pa.from_numpy_dtype(structured[VAR_CONFIDENCE].dtype),
    )

    fields = self._arrow_fields(arrow_arrays)

    metadata: dict[bytes | str, bytes | str] | None = {
      "segment_duration_s": str(self._segment_duration_s[0]),
      "overlap_duration_s": str(self._overlap_duration_s[0]),
      "speed": str(self._speed[0]),
      "n_inputs": str(self.n_inputs),
      "n_species": str(self.n_species),
      "model_path": str(self._model_path[0]),
      "model_version": str(self._model_version[0]),
      "model_fmin": str(self._model_fmin[0]),
      "model_fmax": str(self._model_fmax[0]),
      "model_sr": str(self._model_sr[0]),
      "model_precision": str(self._model_precision[0]),
    }
    schema_with_metadata = pa.schema(fields, metadata=metadata)
    table = pa.table(list(arrow_arrays.values()), schema=schema_with_metadata)
    return table

  def to_csv(
    self,
    path: os.PathLike | str,
    *,
    encoding: str = "utf-8",
    buffer_size_kb: int = 1024,
    silent: bool = False,
  ) -> None:
    """Write the detections to a CSV file, one line per detection.

    The header line ``input,start_time,end_time,species_name,confidence`` is
    followed by the rows of ``to_structured_array()`` in its order. ``input`` and
    ``species_name`` are enclosed in double quotes, with a double quote inside a
    value doubled; an array result writes its index, quoted as well.
    ``start_time`` and ``end_time`` are quoted ``HH:MM:SS.ss`` (for example
    ``"01:02:03.50"``), rounded to hundredths of a second, with at least two
    digits for the hours, which do not wrap at 24. ``confidence`` is unquoted with
    six decimals. The CSV is lossy: ``to_parquet()`` and ``save()`` keep full
    precision.

    Lines end with ``os.linesep``, so with a carriage return and line feed on
    Windows. A result without detections writes the header line only. An
    existing file is overwritten; a missing folder is not created. Unless
    ``silent``, a line is printed to stdout and a progress bar shown on stderr.

    Args:
      path: File to write; its name must end in ``.csv``, in lowercase.
      encoding: Text encoding of the file, any name :func:`open` accepts.
      buffer_size_kb: Size in KiB of the blocks of lines collected before each
        write, also the buffer size of the file. Give a positive number: ``0``
        raises a :exc:`ValueError`.
      silent: ``True`` prints nothing and shows no progress bar.

    Raises:
      ValueError: ``path`` does not end in ``.csv`` (nothing is written), or
        ``buffer_size_kb`` is ``0`` (the file is created empty, or emptied).
      LookupError: ``encoding`` names no known encoding. The file is created
        empty, or emptied.
      UnicodeEncodeError: A path or label holds a character that ``encoding``
        cannot represent. The file is left incomplete.
      FileNotFoundError: The folder of ``path`` does not exist.
    """
    self._write_csv(
      path,
      header=(
        f"{VAR_INPUT},{VAR_START_TIME},{VAR_END_TIME},"
        f"{VAR_SPECIES_NAME},{VAR_CONFIDENCE}"
      ),
      unit="predictions",
      encoding=encoding,
      buffer_size_kb=buffer_size_kb,
      silent=silent,
    )

  def _format_csv_record(self, record: np.void) -> str:
    return (
      f"{format_input_for_csv(record[VAR_INPUT])},"
      f'"{hms_centis_fast(record[VAR_START_TIME])}",'
      f'"{hms_centis_fast(record[VAR_END_TIME])}",'
      f"{format_input_for_csv(record[VAR_SPECIES_NAME])},"
      f"{record[VAR_CONFIDENCE]:.6f}\n"
    )


class AcousticFilePredictionResult(AcousticPredictionResultBase):
  """Prediction result for audio files.

  Returned by ``predict`` of the acoustic models and by
  :meth:`birdnet.AcousticPredictionSession.run`, and passed to
  ``on_file_complete`` for a single file. ``inputs`` holds the absolute path of
  each file once, whatever the order and the folders the files were given in.
  The paths are sorted as :class:`pathlib.Path` objects, which can differ from
  sorting the strings, and the ``input`` column of the exports holds them.
  ``get_unprocessed_files()`` returns the files that could not be processed.
  """

  def __init__(
    self,
    tensor: AcousticPredictionTensor,
    files: list[Path],
    species_list: OrderedSet[str],
    file_durations: np.ndarray,
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
    species_list_array: np.ndarray | None = None,
  ) -> None:
    inputs = self._inputs_from_files(files)

    super().__init__(
      tensor=tensor,
      species_list=species_list,
      input_durations=file_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      inputs=inputs,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
      species_list_array=species_list_array,
    )

  def get_unprocessed_files(self) -> set[Path]:
    """Return the paths of the files that could not be processed.

    The entries of ``inputs`` at ``unprocessable_inputs``, as absolute
    :class:`pathlib.Path` objects.

    Returns:
      The paths, unordered; empty when every file was processed.
    """
    inputs = self._inputs[self._unprocessable_inputs]
    inputs_paths = {Path(input_str) for input_str in inputs}
    return inputs_paths

  @property
  def _input_dtype(self) -> type:
    # object dtype: repeated path/species strings share one Python object.
    return object


class AcousticDataPredictionResult(AcousticPredictionResultBase):
  """Prediction result for audio arrays.

  Returned by ``predict_arrays`` of the acoustic models and by
  :meth:`birdnet.AcousticPredictionSession.run_arrays`. ``inputs`` holds the
  0-based index of each array, in the order the arrays were given, and the
  ``input`` column of the exports holds these indices.
  """

  def __init__(
    self,
    tensor: AcousticPredictionTensor,
    species_list: OrderedSet[str],
    input_durations: np.ndarray,
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    model_path: Path,
    model_fmin: int,
    model_fmax: int,
    model_sr: int,
    model_precision: str,
    model_version: str,
  ) -> None:
    array_indices = self._inputs_from_count(len(input_durations))

    super().__init__(
      tensor=tensor,
      species_list=species_list,
      input_durations=input_durations,
      segment_duration_s=segment_duration_s,
      overlap_duration_s=overlap_duration_s,
      speed=speed,
      inputs=array_indices,
      model_path=model_path,
      model_fmin=model_fmin,
      model_fmax=model_fmax,
      model_sr=model_sr,
      model_precision=model_precision,
      model_version=model_version,
    )
