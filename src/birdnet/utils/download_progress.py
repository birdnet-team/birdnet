"""Process-wide progress callback for model, label and taxonomy downloads.

The event contract is documented on ``DownloadProgress`` and
``set_download_progress_callback``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

DownloadStatus = Literal["started", "progress", "retrying", "finished", "failed"]
"""The stage of a download that a :class:`birdnet.DownloadProgress` reports."""


@dataclass(frozen=True)
class DownloadProgress:
  """One event of a model, label or taxonomy download.

  The callback registered with :func:`birdnet.set_download_progress_callback`
  receives these events for each file that :func:`birdnet.load` or
  :func:`birdnet.load_perch_v2` downloads, by ``status``:

  - ``"started"``: once per attempt, before the request is sent, with
    ``bytes_done`` at 0. A repeat with a higher ``attempt`` begins a retry.
  - ``"progress"``: after the first chunk of an attempt, then at most every
    0.1 s.
  - ``"retrying"``: before the wait for the next attempt, with ``error`` and
    ``retry_in_s``.
  - ``"finished"`` or ``"failed"``: exactly one of them, as the last event of the
    file. ``"failed"`` is followed by the error being raised; a download that
    ``BIRDNET_OFFLINE`` refuses sends only ``"failed"``, with ``attempt`` 0.
    ``"finished"`` means that all bytes arrived; a checksum check after it can
    still fail the load.

  One call can download several files, such as labels and a model: tell them
  apart by ``url`` or ``description``. A callback that raises receives no
  further event.

  .. versionadded:: 1.1.0

  Attributes:
    description: A label for the file, such as
      ``"Downloading acoustic model v3.0 (onnx, fp32)"``, or the URL where the
      download has none.
    url: The URL the file is downloaded from.
    bytes_done: The number of bytes received in the current attempt.
    bytes_total: The size of the file in bytes, or ``None`` while it is unknown.
    attempt: The number of the current attempt, from 1; 0 on the event of a
      download that ``BIRDNET_OFFLINE`` refuses.
    max_attempts: The most attempts the download makes before it fails.
    status: The stage of the download.
    error: The text of the error on ``"retrying"`` and ``"failed"``, otherwise
      ``None``.
    retry_in_s: The seconds until the next attempt on ``"retrying"``, otherwise
      ``None``.
  """

  description: str
  url: str
  bytes_done: int
  bytes_total: int | None
  attempt: int
  max_attempts: int
  status: DownloadStatus
  error: str | None = None
  retry_in_s: float | None = None

  @property
  def fraction(self) -> float | None:
    """Progress in [0, 1], or ``None`` while the total size is unknown."""
    if self.bytes_total is None or self.bytes_total <= 0:
      return None
    return min(self.bytes_done / self.bytes_total, 1.0)

  @property
  def is_terminal(self) -> bool:
    """``True`` for the last event of a file, ``"finished"`` or ``"failed"``."""
    return self.status in ("finished", "failed")


DownloadProgressCallback = Callable[[DownloadProgress], None]
"""A download progress callback: takes one :class:`birdnet.DownloadProgress`."""

_lock = threading.Lock()
_callback: DownloadProgressCallback | None = None

# Downloads stream in 64 KiB chunks, so a 520 MB model is thousands of
# chunks; the callback must not be invoked per chunk. 0.1 s is fast enough
# for any UI.
_PROGRESS_MIN_INTERVAL_S = 0.1
# Indirection so tests can drive the throttle with a fake clock without
# patching `time.monotonic` for the whole process (requests/urllib3 use it).
_monotonic = time.monotonic


def set_download_progress_callback(
  callback: DownloadProgressCallback | None,
) -> DownloadProgressCallback | None:
  """Register a process-wide download progress callback; return the previous one.

  The callback receives a :class:`birdnet.DownloadProgress` for each event of
  each file that :func:`birdnet.load` or :func:`birdnet.load_perch_v2`
  downloads, synchronously on the thread that made that call. One callback
  serves every thread of the process. It is looked up when the download of a
  file starts, so a change applies from the next file on. While a callback is
  registered, downloads print no progress bar to stderr; with none registered,
  the default, they do.

  A callback that raises cancels the download: it stops without a retry, the
  partial file is removed, and the exception propagates out of the ``load``
  call. An exception raised on the ``"failed"`` event is ignored, and the
  download's own error propagates.

  .. versionadded:: 1.1.0

  Args:
    callback: The function to call, or ``None`` to unregister.

  Returns:
    The callback that was registered before, or ``None``.
  """
  global _callback
  with _lock:
    previous = _callback
    _callback = callback
  return previous


def get_download_progress_callback() -> DownloadProgressCallback | None:
  """Return the registered download progress callback, or ``None``.

  .. versionadded:: 1.1.0

  Returns:
    The callback that :func:`birdnet.set_download_progress_callback` or
    :func:`birdnet.download_progress_callback` registered, or ``None``.
  """
  with _lock:
    return _callback


@contextmanager
def download_progress_callback(
  callback: DownloadProgressCallback,
) -> Generator[None, None, None]:
  """Register a download progress callback for the duration of a ``with`` block.

  Registers ``callback`` as :func:`birdnet.set_download_progress_callback` does
  and restores the callback registered before, or ``None``, when the block
  exits, also on an exception. The registration is process-wide, not limited to
  the thread that enters the block.

  .. versionadded:: 1.1.0

  Args:
    callback: The function to call for each download event.

  Returns:
    contextlib.AbstractContextManager[None]: A context manager for a ``with``
    statement; it binds nothing to ``as``.
  """
  previous = set_download_progress_callback(callback)
  try:
    yield
  finally:
    set_download_progress_callback(previous)


class _ProgressThrottle:
  def __init__(self, min_interval_s: float) -> None:
    self._min_interval_s = min_interval_s
    self._last_reported_at: float | None = None

  def should_report(self) -> bool:
    now = _monotonic()
    if (
      self._last_reported_at is None
      or now - self._last_reported_at >= self._min_interval_s
    ):
      self._last_reported_at = now
      return True
    return False


class DownloadReporter:
  """Emits the events of one download (all attempts) to one captured callback.

  Internal helper for ``download_file_tqdm``; not part of the public API. With
  ``callback=None`` every method is a no-op, so the default path costs one
  attribute check per chunk.
  """

  def __init__(
    self,
    url: str,
    description: str | None,
    max_attempts: int,
    callback: DownloadProgressCallback | None,
  ) -> None:
    self.url = url
    self.description = description or url
    self.max_attempts = max_attempts
    self._callback = callback
    self.attempt = 0
    self.bytes_done = 0
    self.bytes_total: int | None = None
    self.callback_failed = False
    self._throttle = _ProgressThrottle(_PROGRESS_MIN_INTERVAL_S)

  @property
  def enabled(self) -> bool:
    return self._callback is not None

  def started(self, attempt: int, bytes_total: int | None) -> None:
    self.attempt = attempt
    self.bytes_done = 0
    self.bytes_total = bytes_total
    self._throttle = _ProgressThrottle(_PROGRESS_MIN_INTERVAL_S)
    self._emit("started")

  def total_known(self, bytes_total: int | None) -> None:
    # Called once the response headers are in; matters when no chunk follows
    # (empty file) so that "finished" still carries the total.
    self.bytes_total = bytes_total

  def progress(self, bytes_done: int) -> None:
    self.bytes_done = bytes_done
    if self._callback is not None and self._throttle.should_report():
      self._emit("progress")

  def finished(self) -> None:
    self._emit("finished")

  def retrying(self, error: BaseException, wait_s: float) -> None:
    self._emit("retrying", error=str(error), retry_in_s=wait_s)

  def failed(self, error: BaseException) -> None:
    self._emit("failed", error=str(error))

  def _emit(
    self,
    status: DownloadStatus,
    *,
    error: str | None = None,
    retry_in_s: float | None = None,
  ) -> None:
    if self._callback is None:
      return
    progress = DownloadProgress(
      description=self.description,
      url=self.url,
      bytes_done=self.bytes_done,
      bytes_total=self.bytes_total,
      attempt=self.attempt,
      max_attempts=self.max_attempts,
      status=status,
      error=error,
      retry_in_s=retry_in_s,
    )
    try:
      self._callback(progress)
    except BaseException:
      # Lets the retry loop tell a callback failure from a download failure:
      # the callback may raise ValueError, which the loop would otherwise retry.
      self.callback_failed = True
      raise
