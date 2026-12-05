import hashlib
import itertools
import os
import time
from abc import ABC, abstractmethod
from multiprocessing import current_process
from pathlib import Path
from threading import current_thread
from typing import Self

import numpy as np
from ordered_set import OrderedSet

NP_MODEL_PATH_KEY = "model_path"
NP_MODEL_PRECISION_KEY = "model_precision"
NP_MODEL_VERSION_KEY = "model_version"


class ResultBase(ABC):
  def __init__(
    self,
    model_path: Path,
    model_version: str,
    model_precision: str,
  ) -> None:
    super().__init__()

    self._model_path = np.array(
      [str(model_path)], dtype=np.dtype("U" + str(len(str(model_path.absolute()))))
    )
    self._model_precision = np.array(
      [model_precision],
      dtype=np.dtype("U" + str(len(model_precision))),
    )
    self._model_version = np.array(
      [model_version],
      dtype=np.dtype("U" + str(len(model_version))),
    )

  @property
  def model_path(self) -> Path:
    """Path of the model file or folder that produced the result.

    The ``model_path`` of the model the analysis ran with. The result stores it,
    so a result read with ``load()`` reports the path on the machine that ran the
    analysis.
    """
    return Path(self._model_path[0])

  @property
  def model_precision(self) -> str:
    """Precision of the model that produced the result.

    ``"fp32"``, ``"fp16"`` or ``"int8"``: the ``precision`` given to
    :func:`birdnet.load` or :func:`birdnet.load_custom`, and ``"fp32"`` for
    Perch v2. Not the ``half_precision`` option, which sets the dtype of the
    stored scores or embeddings.
    """
    return str(self._model_precision[0])

  @property
  def model_version(self) -> str:
    """Version of the model that produced the result.

    ``"2.4"`` or ``"3.0"``, and ``"v2"`` for Perch v2.
    """
    return str(self._model_version[0])

  @abstractmethod
  def _get_extra_save_data(self) -> dict[str, np.ndarray]: ...

  @abstractmethod
  def _set_extra_load_data(self, data: dict[str, np.ndarray]) -> None: ...

  def save(self, npz_out_path: os.PathLike | str, /, *, compress: bool = True) -> None:
    """Write the result to a NumPy ``.npz`` file.

    The file holds the result's arrays and model metadata as plain NumPy arrays,
    without pickled objects, so :func:`numpy.load` reads it with its default
    ``allow_pickle=False``. Read it back with ``load()`` of the same class. An
    existing file is overwritten; a missing folder is not created.

    Args:
      npz_out_path: File to write; its name must end in ``.npz``, in lowercase.
      compress: ``True`` compresses the arrays (a smaller file, slower to write);
        ``False`` stores them uncompressed.

    Raises:
      ValueError: ``npz_out_path`` does not end in ``.npz``. Nothing is written.
      FileNotFoundError: The folder of ``npz_out_path`` does not exist.
    """
    npz_out_path = Path(npz_out_path)
    if npz_out_path.suffix != ".npz":
      raise ValueError("Output path must have a .npz suffix")

    save_method = np.savez_compressed if compress else np.savez

    extra_data = self._get_extra_save_data()

    data = {
      NP_MODEL_PATH_KEY: self._model_path,
      NP_MODEL_VERSION_KEY: self._model_version,
      NP_MODEL_PRECISION_KEY: self._model_precision,
    }

    assert extra_data.keys().isdisjoint(data.keys())
    data.update(extra_data)

    save_method(npz_out_path, **data)

  @classmethod
  def load(cls, path: os.PathLike | str) -> Self:
    """Read a result that ``save()`` wrote.

    Call it on the class of the saved result; the file does not record that
    class. A file of another kind of result raises :exc:`KeyError`, but
    :class:`birdnet.AcousticFilePredictionResult` and
    :class:`birdnet.AcousticDataPredictionResult` load each other's files without
    an error, as do :class:`birdnet.AcousticFileEncodingResult` and
    :class:`birdnet.AcousticDataEncodingResult`.

    Only load files you trust: a crafted file can run code while it loads. To
    inspect a file first, open it with :func:`numpy.load` and its default
    ``allow_pickle=False``.

    Args:
      path: The ``.npz`` file.

    Returns:
      The result, an instance of the class this is called on.

    Raises:
      KeyError: The file lacks an array the class needs, as a file of another
        kind of result or a zip archive of other files does.
      pickle.UnpicklingError: ``path`` is not a NumPy file, such as a CSV export.
      zipfile.BadZipFile: The file is cut short.
      TypeError: ``path`` is an ``.npy`` file, which holds a single array.
      EOFError: ``path`` is empty.
      FileNotFoundError: ``path`` does not exist.
    """
    result = cls.__new__(cls)
    with np.load(path, allow_pickle=True) as npz:
      data = {k: npz[k] for k in npz.files}

    result._model_path = data[NP_MODEL_PATH_KEY]
    result._model_version = data[NP_MODEL_VERSION_KEY]
    result._model_precision = data[NP_MODEL_PRECISION_KEY]

    result._set_extra_load_data(data)

    return result

  @property
  def memory_size_MiB(self) -> float:
    """Size of the result's NumPy arrays, in MiB (1,048,576 bytes).

    Counts the array data, not the Python objects around it. An array that
    several results share, such as the species list, counts in full for each.
    """
    return (
      self._model_path.nbytes
      + self._model_precision.nbytes
      + self._model_version.nbytes
    ) / 1024**2


class SessionBase(ABC):
  def __init__(self) -> None:
    self._session_id = get_session_id()

  @abstractmethod
  def __enter__(self) -> Self:
    """Start the session and return it.

    An acoustic session starts its worker processes; a geo session loads its model.
    """
    ...

  @abstractmethod
  def __exit__(self, *args) -> None:  # noqa: ANN002
    """End the session and release what entering it started.

    An acoustic session stops its worker processes; a geo session unloads its model.
    """
    ...

  @abstractmethod
  def run(self, *args, **kwargs) -> ResultBase:  # noqa: ANN002, ANN003
    """Analyze inputs with the started session and return the result.

    Call it inside the session's ``with`` block, where it can run many times;
    each call returns a new result. Inputs, options and the result class depend
    on the session: see :meth:`birdnet.AcousticPredictionSession.run`,
    :meth:`birdnet.AcousticEncodingSession.run` and
    :meth:`birdnet.GeoPredictionSession.run`.
    """
    ...


# The wall clock alone repeats: on Windows before Python 3.13 it advances in
# steps of up to 15.6 ms, and two ids one thread takes within a step would be equal.
_SESSION_COUNTER = itertools.count()


def get_session_id() -> str:
  """
  Get a unique session ID based on the current process, thread and call.

  Example for two processes (fork):
    Process 1: 53554_127397175535424_1762165676846175803_0
    Process 2: 53555_127397175535424_1762165676846559511_0

  Example for two processes (spawn):
    Process 1: 54155_126834937165632_1762165717644505438_0
    Process 2: 54154_132842492557120_1762165717644777865_0

  Example for two threads in the same process:
    Thread 1: 53142_138235445503680_1762165643891762916_0
    Thread 2: 53142_138235453896384_1762165653498085145_1

  Example for same thread and process but different calls:
    Call 1: 50179_128078941120320_1762165462208616340_0
    Call 2: 50179_128078941120320_1762165485281125126_1
  """
  proc = current_process()
  thread = current_thread()
  timestamp = time.time_ns()
  result = f"{proc.ident}_{thread.ident}_{timestamp}_{next(_SESSION_COUNTER)}"
  return result


def get_hash(session_id: str) -> str:
  hash_digest = hashlib.sha256(session_id.encode()).hexdigest()
  return hash_digest


def get_session_id_hash(session_id: str) -> str:
  hash_digest = get_hash(session_id)[:5]
  return hash_digest


def get_session_tag(session_id: str) -> str:
  """Names what a session shares with other processes.

  64 bits, where the 20 of ``get_session_id_hash`` let two sessions alive at once
  meet on one name. Behind ``bn_file_idx_`` it stays within the 31 characters
  macOS allows for a shared memory name, leading slash included.
  """
  return get_hash(session_id)[:16]


class ModelBase(ABC):
  def __init__(
    self,
    model_path: Path,
    species_list: OrderedSet[str],
    is_custom_model: bool,
  ) -> None:
    super().__init__()
    self._model_path = model_path
    self._species_list = species_list
    self._is_custom_model = is_custom_model

  @property
  def model_path(self) -> Path:
    """Path of the model file or folder the model runs from.

    A file for the ``tf``, ``pt`` and ``onnx`` backends, a SavedModel folder for
    ``pb`` and for Perch v2. An official model's path lies in birdnet's model
    cache; a custom model's is the path given to :func:`birdnet.load_custom`,
    unchanged.
    """
    return self._model_path

  @property
  def species_list(self) -> OrderedSet[str]:
    """Labels of the model's classes, in the order of its outputs.

    The label at position ``i`` names output ``i``; the ``species_ids`` of a
    result are such positions. Official BirdNET labels have the form
    ``Scientific name_Common name``, with the common name in the language chosen
    with ``lang``; Perch v2 labels are scientific names and sound class names. A
    custom model's labels come from the species list file given to
    :func:`birdnet.load_custom`. The ordered set supports ``in``, indexing by
    position, and ``index(label)``, which returns a label's position.
    """
    return self._species_list

  @property
  def n_species(self) -> int:
    """Number of labels in ``species_list``.

    A class count, so it can include classes that are not species. For an
    official model it equals ``get_n_classes()``. For a custom model it is the
    number of distinct labels in its species list file, which
    :func:`birdnet.load_custom` checks against the model's outputs unless
    ``check_validity=False``.
    """
    return len(self.species_list)

  @property
  def is_custom_model(self) -> bool:
    """Whether the model was loaded with :func:`birdnet.load_custom`."""
    return self._is_custom_model

  @classmethod
  @abstractmethod
  def load(cls, *args, **kwargs) -> Self:  # noqa: ANN002, ANN003
    """Internal; use :func:`birdnet.load` or :func:`birdnet.load_perch_v2` instead."""
    ...

  @classmethod
  @abstractmethod
  def load_custom(cls, *args, **kwargs) -> Self:  # noqa: ANN002, ANN003
    """Internal; custom models are loaded with :func:`birdnet.load_custom`."""
    ...

  @classmethod
  @abstractmethod
  def get_n_classes(cls) -> int:
    """Return the number of classes the official model outputs.

    The length of the official label list and the number of outputs of the
    official model, known without downloading or loading it. A class count
    rather than a species count: most official models also output classes that
    are not species, such as Dog or Engine. A custom classifier loaded into one
    of these classes keeps its own count in ``n_species``.

    .. versionadded:: 1.4.0
    """
    ...

  @abstractmethod
  def predict(self, *args, **kwargs) -> ResultBase:  # noqa: ANN002, ANN003
    ...

  @abstractmethod
  def predict_session(self, *args, **kwargs) -> SessionBase:  # noqa: ANN002, ANN003
    ...
