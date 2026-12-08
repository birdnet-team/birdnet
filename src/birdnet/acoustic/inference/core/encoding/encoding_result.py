from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from birdnet.acoustic.inference.core.encoding.encoding_tensor import (
  AcousticEncodingTensor,
)
from birdnet.acoustic.inference.core.result_base import (
  VAR_END_TIME,
  VAR_INPUT,
  VAR_START_TIME,
  AcousticResultBase,
)
from birdnet.utils.csv_format import format_input_for_csv, hms_centis_fast

if TYPE_CHECKING:
  import pyarrow as pa

VAR_EMBEDDING = "embedding"

# A `list` column addresses its values with int32 offsets; a larger export is
# split into chunks, as `pa.array` splits a list of lists.
_MAX_VALUES_PER_CHUNK = np.iinfo(np.int32).max

NP_EMB_KEY = "embeddings"
NP_EMB_MASKED_KEY = "embeddings_masked"
NP_UNPROCESSABLE_INPUTS_KEY = "unprocessable_inputs"


class AcousticEncodingResultBase(AcousticResultBase):
  """Result of an encoding: one embedding per segment of every input.

  Returned by ``encode`` and ``encode_arrays`` of the acoustic models, such as
  :meth:`birdnet.AcousticModelV3_0.encode`, and by
  :meth:`birdnet.AcousticEncodingSession.run` and
  :meth:`birdnet.AcousticEncodingSession.run_arrays`; ``on_file_complete``
  receives one per file. An analysis returns one of the two subclasses:
  :class:`birdnet.AcousticFileEncodingResult` for files,
  :class:`birdnet.AcousticDataEncodingResult` for arrays.

  ``embeddings`` has the shape ``(n_inputs, max_n_segments, emb_dim)``, and
  ``embeddings_masked`` marks the segments without an embedding.
  ``to_structured_array()`` and the exports built on it (``to_dataframe()``,
  ``to_arrow_table()``, ``to_parquet()``, ``to_csv()``) list one row per segment
  with an embedding, sorted by input and segment.

  ``save()`` writes the arrays to a ``.npz`` file under their names
  (``embeddings``, ``embeddings_masked``, ``unprocessable_inputs``, ``inputs``,
  ``input_durations``), and each setting (``segment_duration_s``,
  ``overlap_duration_s``, ``speed``, ``model_path``, ``model_version``,
  ``model_precision``, ``model_fmin``, ``model_fmax``, ``model_sr``) as an array
  of one element. ``load()`` of the same class restores the result with
  identical arrays.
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
    segment_duration_s: int | float,
    overlap_duration_s: int | float,
    speed: int | float,
    tensor: AcousticEncodingTensor,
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
    embeddings, embeddings_masked = tensor.arrays()
    assert embeddings.dtype in (np.float16, np.float32)
    assert embeddings_masked.dtype == bool

    self._embeddings = embeddings
    self._embeddings_masked = embeddings_masked
    self._unprocessable_inputs = tensor.unprocessable_inputs

  @property
  def memory_size_MiB(self) -> float:
    """Size of the result's NumPy arrays, in MiB (1,048,576 bytes).

    Counts the array data, not the Python objects around it.
    """
    return super().memory_size_MiB + (
      (
        self._embeddings.nbytes
        + self._embeddings_masked.nbytes
        + self._unprocessable_inputs.nbytes
      )
      / 1024**2
    )

  @property
  def embeddings(self) -> np.ndarray:
    """Embedding of every segment of every input.

    Shape ``(n_inputs, max_n_segments, emb_dim)``: axis 0 follows ``inputs``,
    axis 1 is the segment index (segment ``j`` starts at
    ``j * float(hop_duration_s)``, as ``hop_duration_s`` is a NumPy scalar, float16
    by default), and axis 2 holds the ``emb_dim`` values of one embedding;
    float32, or float16 with ``half_precision=True``. Only segments where
    ``embeddings_masked`` is ``False`` hold an embedding. Elsewhere the values are
    undefined, so select with the mask first:
    ``embeddings[~embeddings_masked[..., 0]]`` is an array of shape
    ``(n, emb_dim)`` with the ``n`` embeddings, in input and segment order.
    """
    return self._embeddings

  @property
  def embeddings_masked(self) -> np.ndarray:
    """Whether each position of ``embeddings`` holds no embedding.

    Same shape as ``embeddings``; dtype ``bool``. ``True`` (masked) marks a
    segment without an embedding: one that lies past the end of its input (the
    segment axis is sized for the longest input), or any segment of an
    unprocessable input. ``False`` marks a segment with an embedding. The value
    is the same for all ``emb_dim`` values of a segment, so
    ``embeddings_masked[..., 0]`` is the mask per segment.
    """
    return self._embeddings_masked

  @property
  def emb_dim(self) -> int:
    """Number of values in one embedding, the length of axis 2 of ``embeddings``.

    The model's ``get_embeddings_dim()``: 1,024 for BirdNET 2.4, 1,280 for
    BirdNET 3.0 and 1,536 for Perch v2.
    """
    return int(self._embeddings.shape[-1])

  @property
  def max_n_segments(self) -> int:
    """Length of the segment axis (axis 1) of the arrays, shared by all inputs.

    At least the segment count of the longest input, and possibly larger when
    the run set ``max_audio_duration_min``. The positions past an input's own
    last segment are masked. A result passed to ``on_file_complete`` holds
    exactly the segments of its file, none for an unprocessable file. 0 in the
    result a run with ``keep_result=False`` returns.
    """
    return int(self._embeddings.shape[1])

  def to_structured_array(self) -> np.ndarray:
    """Return the embeddings as a NumPy structured array, one row per embedding.

    A row for each segment that ``embeddings_masked`` leaves unmasked. The
    fields, in this order:

    - ``input``: the input as in ``inputs``: the path as a Python ``str`` (dtype
      ``object``) in a file result, the array index (unsigned integer) in an
      array result.
    - ``start_time``: start of the segment in seconds of the recording,
      ``segment index * float(hop_duration_s)``.
    - ``end_time``: ``start_time + segment_duration_s * speed``, clipped to the
      input's duration in ``input_durations``.
    - ``embedding``: the ``emb_dim`` values of the embedding, a sub-array field
      in the dtype of ``embeddings``.

    ``start_time`` and ``end_time`` are float32, or float64 when
    ``input_durations`` is float64. The rows are sorted by input in the order of
    ``inputs``, then by segment. Unprocessable inputs have no rows. Each call
    builds a new array.

    Returns:
      A one-dimensional structured array, empty when there is no embedding.
    """
    valid_mask_per_segment = ~(self._embeddings_masked).all(axis=2)
    valid_file_idx, valid_seg_idx = np.where(valid_mask_per_segment)
    n_embeddings = len(valid_file_idx)

    embeddings_selected = self.embeddings[valid_file_idx, valid_seg_idx]

    time_dtype = self._time_dtype

    dtype = [
      (VAR_INPUT, self._input_dtype),
      (VAR_START_TIME, time_dtype),
      (VAR_END_TIME, time_dtype),
      (VAR_EMBEDDING, self._embeddings.dtype, self.emb_dim),
    ]

    structured_array = np.empty(n_embeddings, dtype=dtype)
    del dtype

    if n_embeddings == 0:
      return structured_array
    del n_embeddings

    sort_keys = (
      valid_seg_idx,
      valid_file_idx,
    )
    sort_indices = np.lexsort(sort_keys)
    del sort_keys

    file_idx_flat = valid_file_idx[sort_indices]
    chunk_idx_flat = valid_seg_idx[sort_indices]
    emb_flat = embeddings_selected[sort_indices]
    del embeddings_selected
    del sort_indices

    self._fill_shared_columns(structured_array, file_idx_flat, chunk_idx_flat)
    del file_idx_flat
    del chunk_idx_flat

    structured_array[VAR_EMBEDDING] = emb_flat
    del emb_flat

    return structured_array

  def to_arrow_table(self) -> pa.Table:
    """Return the embeddings as a PyArrow table, with the run's settings as metadata.

    The rows and columns of ``to_structured_array()``, every column
    non-nullable:

    - ``input``: dictionary-encoded, with ``string`` values in a file result and
      the unsigned integer type of ``inputs`` in an array result.
    - ``start_time``, ``end_time``: ``float`` (32-bit), or ``double`` where
      ``to_structured_array()`` has float64.
    - ``embedding``: a list of the ``emb_dim`` values per row, ``list<float>``,
      or ``list<halffloat>`` with ``half_precision=True``.

    The schema metadata holds ``segment_duration_s``, ``overlap_duration_s``,
    ``speed``, ``n_inputs``, ``model_path``, ``model_version``, ``model_fmin``,
    ``model_fmax``, ``model_sr`` and ``model_precision``, each the value of the
    property of that name as text, and ``embedding_dim``, the value of
    ``emb_dim``. An empty result keeps the same schema.

    Returns:
      The table, with one row per row of ``to_structured_array()``.
    """
    import pyarrow as pa

    structured = self.to_structured_array()

    arrow_arrays = self._arrow_shared_columns(structured)
    fields = self._arrow_fields(arrow_arrays)

    embedding_element_type = pa.from_numpy_dtype(self._embeddings.dtype)
    embedding_type = pa.list_(embedding_element_type)
    arrow_arrays[VAR_EMBEDDING] = _embedding_column(structured[VAR_EMBEDDING])
    fields.append(pa.field(VAR_EMBEDDING, embedding_type, nullable=False))

    metadata: dict[bytes | str, bytes | str] = {
      "segment_duration_s": str(self._segment_duration_s[0]),
      "overlap_duration_s": str(self._overlap_duration_s[0]),
      "speed": str(self._speed[0]),
      "n_inputs": str(self.n_inputs),
      "model_path": str(self._model_path[0]),
      "model_version": str(self._model_version[0]),
      "model_fmin": str(self._model_fmin[0]),
      "model_fmax": str(self._model_fmax[0]),
      "model_sr": str(self._model_sr[0]),
      "model_precision": str(self._model_precision[0]),
      "embedding_dim": str(self.emb_dim),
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
    """Write the embeddings to a CSV file, one line per segment with an embedding.

    The header line ``input,start_time,end_time,embedding`` is followed by the
    rows of ``to_structured_array()`` in its order. ``input`` is enclosed in
    double quotes, with a double quote inside a value doubled; an array result
    writes its index, quoted as well. ``start_time`` and ``end_time`` are quoted
    ``HH:MM:SS.ss`` (for example ``"01:02:03.50"``), rounded to hundredths of a
    second, with at least two digits for the hours, which do not wrap at 24.
    ``embedding`` is one quoted field with the ``emb_dim`` values separated by
    commas, each with six decimals, so a value smaller than 0.0000005 in
    magnitude is written as ``0.000000``, or ``-0.000000`` when negative. The CSV
    is lossy: ``to_parquet()`` and ``save()`` keep full precision.

    Lines end with ``os.linesep``, so with a carriage return and line feed on
    Windows. A result without embeddings writes the header line only. An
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
      UnicodeEncodeError: A path holds a character that ``encoding`` cannot
        represent. The file is left incomplete.
      FileNotFoundError: The folder of ``path`` does not exist.
    """
    self._write_csv(
      path,
      header=f"{VAR_INPUT},{VAR_START_TIME},{VAR_END_TIME},{VAR_EMBEDDING}",
      unit="embeddings",
      encoding=encoding,
      buffer_size_kb=buffer_size_kb,
      silent=silent,
    )

  def _format_csv_record(self, record: np.void) -> str:
    return (
      f"{format_input_for_csv(record[VAR_INPUT])},"
      f'"{hms_centis_fast(record[VAR_START_TIME])}",'
      f'"{hms_centis_fast(record[VAR_END_TIME])}",'
      f"{_format_embedding_for_csv(record[VAR_EMBEDDING])}\n"
    )

  def unprocessable_inputs(self) -> np.ndarray:
    """Return the indices into ``inputs`` of the inputs that could not be processed.

    A method here, called with parentheses, unlike the ``unprocessable_inputs``
    property of the prediction results. Such an input, for example a file that
    cannot be opened as audio, does not fail the run: all its segments are masked,
    so it has no rows in the exports. ``result.inputs[result.unprocessable_inputs()]``
    lists the paths of the files in a file result.

    Returns:
      A one-dimensional array of unsigned integers in ascending order, empty when
      every input was processed.
    """
    return self._unprocessable_inputs

  def _get_extra_save_data(self) -> dict[str, np.ndarray]:
    return super()._get_extra_save_data() | {
      NP_EMB_KEY: self._embeddings,
      NP_EMB_MASKED_KEY: self._embeddings_masked,
      NP_UNPROCESSABLE_INPUTS_KEY: self._unprocessable_inputs,
    }

  def _set_extra_load_data(self, data: dict[str, np.ndarray]) -> None:
    super()._set_extra_load_data(data)
    self._embeddings = data[NP_EMB_KEY]
    self._embeddings_masked = data[NP_EMB_MASKED_KEY]
    self._unprocessable_inputs = data[NP_UNPROCESSABLE_INPUTS_KEY]


class AcousticFileEncodingResult(AcousticEncodingResultBase):
  """Encoding result for audio files.

  Returned by ``encode`` of the acoustic models and by
  :meth:`birdnet.AcousticEncodingSession.run`, and passed to ``on_file_complete``
  for a single file. ``inputs`` holds the absolute path of each file once,
  whatever the order and the folders the files were given in. The paths are
  sorted as :class:`pathlib.Path` objects, which can differ from sorting the
  strings, and the ``input`` column of the exports holds them.
  ``inputs[unprocessable_inputs()]`` lists the files that could not be
  processed.
  """

  def __init__(
    self,
    tensor: AcousticEncodingTensor,
    files: list[Path],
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
  ) -> None:
    inputs = self._inputs_from_files(files)

    super().__init__(
      tensor=tensor,
      inputs=inputs,
      input_durations=file_durations,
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

  @property
  def _input_dtype(self) -> type:
    # object dtype: repeated path strings share one Python object.
    return object


class AcousticDataEncodingResult(AcousticEncodingResultBase):
  """Encoding result for audio arrays.

  Returned by ``encode_arrays`` of the acoustic models and by
  :meth:`birdnet.AcousticEncodingSession.run_arrays`. ``inputs`` holds the
  0-based index of each array, in the order the arrays were given, and the
  ``input`` column of the exports holds these indices.
  """

  def __init__(
    self,
    tensor: AcousticEncodingTensor,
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
      inputs=array_indices,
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


def _format_embedding_for_csv(embedding: np.ndarray, decimals: int = 6) -> str:
  fmt = f"{{:.{decimals}f}}"
  # Python floats format about twice as fast as NumPy scalars.
  formatted = ",".join(fmt.format(value) for value in embedding.tolist())
  return f'"{formatted}"'


def _embedding_column(embeddings: np.ndarray) -> pa.ChunkedArray:
  import pyarrow as pa

  n_embeddings, emb_dim = embeddings.shape
  rows_per_chunk = max(1, _MAX_VALUES_PER_CHUNK // max(1, emb_dim))
  chunks: list[pa.ListArray] = []
  # An empty result still gets one (empty) chunk.
  for start in range(0, max(1, n_embeddings), rows_per_chunk):
    rows = embeddings[start : start + rows_per_chunk]
    offsets = np.arange(0, (len(rows) + 1) * emb_dim, emb_dim, dtype=np.int32)
    # One contiguous copy: the field is a strided view into the structured array.
    values = np.ascontiguousarray(rows).reshape(-1)
    # No type=: pyarrow 7 lacks it, and the default child field is already "item".
    chunks.append(
      pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(values))
    )
  return pa.chunked_array(chunks)
