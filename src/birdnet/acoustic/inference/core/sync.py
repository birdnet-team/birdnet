from __future__ import annotations

import ctypes
import functools
import logging
import multiprocessing as mp
import multiprocessing.synchronize
import os
import queue as pyqueue
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from multiprocessing.sharedctypes import Synchronized
from types import TracebackType
from typing import Any, Generic, Protocol, TypeVar, cast

_LOGGER = logging.getLogger(__name__)

# How long a waiter blocks on a cross-process lock before looking up to see
# whether the run is still alive. Long enough that normal contention never
# reaches the check (the protected sections are microseconds), short enough that
# a leaked lock is noticed promptly.
LOCK_POLL_INTERVAL_S = 1.0
# How long ThreadedQueueReader.confirm_stopped waits for its pump. The pump
# polls every _PUMP_POLL_S, so a healthy one stops well inside this; one that
# does not is stuck inside the queue and will never stop.
READER_CLOSE_TIMEOUT_S = 2.0
# Travels through the queue to wake a pump blocked waiting for data, so a
# stop costs microseconds instead of a poll interval. Recognised by value and
# always discarded, never forwarded: a stray one (its own pump raced past the
# stop check) may be consumed by the next reader of that queue instead.
_READER_STOP_TOKEN = "__threaded_queue_reader_stop__"
# How long a message a finished child already promised may take to arrive. The
# sender handed it to its feeder thread before setting its finish signal, so on
# a healthy run it is milliseconds away; this bounds the child that was killed
# on its way out, which the liveness check can no longer flag because the
# signal is already set.
PROMISED_MESSAGE_DEADLINE_S = 30.0
# Room for a child's exception type and message, as the parent reports them.
FAILURE_SLOT_BYTES = 2048

FailureSlot = ctypes.Array[ctypes.c_char]


class ChildToParentQueue(Protocol):
  """A cross-process queue as this package types it: the write side only.

  A read of a cross-process queue can stop its thread for good on a frame a
  killed writer left half-written, and no ``get`` timeout bounds that. So the
  reads live on threads the run can lose (``ThreadedQueueReader``, the
  cancel-path drainer, the progress dispatcher), which take the real queue
  through ``readable``; a ``get`` on a queue typed like this anywhere else is
  a type error. Typed as a plain ``Queue`` instead, on purpose: the logging
  queue, read by the log writer thread; the two stats queues, read by the
  performance tracker in its own process; and the parent-to-child input queue,
  whose reader, the producer, is bounded only between frames: a frame the
  parent was killed inside of (an array from ``run_arrays``; a path is one
  small write) keeps it waiting.
  """

  def put(
    self,
    obj: Any,  # noqa: ANN401 - whatever the writer sends
    block: bool = ...,
    timeout: float | None = ...,
  ) -> None: ...

  def put_nowait(self, obj: Any) -> None: ...  # noqa: ANN401 - as put

  def close(self) -> None: ...

  def cancel_join_thread(self) -> None: ...

  def join_thread(self) -> None: ...


class ReadableQueue(ChildToParentQueue, Protocol):
  def get(
    self,
    block: bool = ...,
    timeout: float | None = ...,
  ) -> Any: ...  # noqa: ANN401 - whatever the writer sent

  def get_nowait(self) -> Any: ...  # noqa: ANN401 - as get


def readable(q: ChildToParentQueue) -> ReadableQueue:
  """The read side of a queue, for a thread the run can afford to lose."""
  return cast(ReadableQueue, q)


class ChildSideEvent(Protocol):
  """A signal as a child process may use it: polled and set, never waited on.

  What a child waits on, the parent must be able to release without blocking,
  whoever died inside the wait: the start signals are semaphores for that.
  The other signals a child is handed, ``SharedFlag`` and ``FinishSignal``,
  are typed as this so that a new child-side wait is a type error; the one
  ``FinishSignal`` a child does wait at is typed ``ChildSideGate``. A
  ``threading.Event`` or a ``multiprocessing`` one satisfies this protocol
  too, so the type cannot catch either handed to a child: pickling catches
  the first under spawn and forkserver, and
  ``test_nothing_a_session_shares_is_built_on_a_condition`` the second.
  """

  def is_set(self) -> bool: ...

  def set(self) -> None: ...


class ChildSideGate(Protocol):
  """A ``FinishSignal`` the parent sets and clears and a child waits at.

  Neither blocks the parent, whoever died inside the wait: ``set()`` stores and
  releases, ``clear()`` takes only the permits that are there.
  """

  def wait(self, timeout: float) -> bool: ...


class SharedFlag:
  """A cross-process flag with nothing to hold: one byte of shared memory.

  ``multiprocessing.Event`` runs ``is_set()``, ``set()`` and ``clear()``
  inside a ``Condition`` over an ownerless lock, so a process killed inside
  any of them leaves the lock held and every other process's next call blocks
  for good, without a timeout to give up on. A flag that is only polled and
  set needs none of that: setting is one store of a constant, which no
  concurrent setter can undo, and a process killed around it leaves the byte
  written or not.

  A flag orders nothing else: a process that sees it set may not yet see what
  its setter wrote before it. Only a reader that takes a semaphore the setter
  released after its store is ordered: a ``FinishSignal.wait()`` that blocks,
  and a worker woken by the ring permit the last producer releases after
  setting the all-finished flag. A child writes its failure slot and then sets
  the cancel flag, so on a weakly ordered CPU the parent may see the cancel
  before the slot's text; that costs the error its detail, not the run.
  """

  def __init__(self, ctx: BaseContext) -> None:
    self._value = ctx.RawValue(ctypes.c_bool, False)

  def is_set(self) -> bool:
    return self._value.value

  def set(self) -> None:
    self._value.value = True

  def clear(self) -> None:
    self._value.value = False


class FinishSignal:
  """A child's end of a run: set by the child, polled and waited on by the parent.

  The producers' input gate is one the other way round (``ChildSideGate``).

  A ``SharedFlag`` plus a semaphore. ``set()`` stores the flag, then releases,
  and a release never blocks, so a child whose parent died inside ``wait()``
  still gets past it; ``Event.set()`` waits for every registered waiter to
  confirm it woke, forever for a dead one. The flag is the answer and the
  semaphore only the wake: ``wait()`` returns at once while the flag is set,
  however often it is called, and a permit without the flag wakes it without
  making it true. A child killed between the store and the release costs one
  wait its timeout. A waiter that takes the permit while the flag is set
  releases it again, so one ``set()`` wakes every waiter, as an ``Event``
  does.
  """

  def __init__(self, ctx: BaseContext) -> None:
    self._flag = SharedFlag(ctx)
    self._wake = ctx.Semaphore(0)

  def is_set(self) -> bool:
    return self._flag.is_set()

  def set(self) -> None:
    self._flag.set()
    self._wake.release()

  def wait(self, timeout: float) -> bool:
    """Whether the signal is set, after waiting at most ``timeout`` seconds for it."""
    if self._flag.is_set():
      return True
    if self._wake.acquire(timeout=timeout) and self._flag.is_set():
      # Passed on, so that every other waiter wakes too.
      self._wake.release()
    return self._flag.is_set()

  def clear(self) -> None:
    """For ``reset()``, between runs, and for the parent to shut the input gate.

    Drained before the flag is cleared, so a ``set()`` overlapping it leaves at
    worst a wake without the flag.
    """
    while self._wake.acquire(block=False):
      pass
    self._flag.clear()


class Deadline:
  """One point in time that every step of a bounded procedure draws from."""

  def __init__(self, budget_s: float) -> None:
    self.budget_s = budget_s
    self._start = time.monotonic()

  def remaining(self) -> float:
    # Budget minus elapsed cannot exceed the budget; end minus now can, by a
    # rounding error, when both clock reads fall in one tick (15.6 ms on
    # Windows before 3.13).
    return max(0.0, self.budget_s - (time.monotonic() - self._start))


def create_failure_slot(ctx: BaseContext) -> FailureSlot:
  """Shared bytes a child writes its own exception into for the parent to read.

  No lock and no queue: each child has its own slot, a write is a bounded
  ``memcpy``, and the parent reads it after the cancel event, so a child killed
  halfway through writing costs a truncated message, not a hang.
  """
  return ctx.RawArray(ctypes.c_char, FAILURE_SLOT_BYTES)


def write_failure(slot: FailureSlot, exc: BaseException) -> None:
  """``module.Type: message``, cut to the slot; the type alone if ``str`` fails."""
  kind = type(exc)
  name = kind.__qualname__
  if kind.__module__ not in ("builtins", "__main__"):
    name = f"{kind.__module__}.{name}"
  try:
    text = f"{name}: {exc}"
  except Exception:  # noqa: BLE001 - an exception's __str__ can raise too
    text = name
  slot.value = text.encode("utf-8", "replace")[: len(slot) - 1]


def read_failure(slot: FailureSlot) -> str | None:
  text = slot.value
  return text.decode("utf-8", "replace") if text else None


def clear_failure(slot: FailureSlot) -> None:
  slot.value = b""


def abandon_queue_feeders(*queues: ChildToParentQueue | None) -> None:
  """Let the current process exit without flushing these queues' feeders.

  On the cancellation path the parent stops reading the child->parent queues, so
  any items still buffered in a child's feeder thread would otherwise block the
  child's shutdown: its exit handler joins the feeder, which is stuck writing to
  a full pipe that nobody drains. ``cancel_join_thread`` drops that buffered data
  and lets the process exit immediately. Losing the data is fine here -- the run
  was cancelled and the results are discarded anyway.

  Exiting cleanly this way (instead of being force-terminated by the parent) also
  avoids leaking the semaphores the child inherited: a killed process never runs
  the finalizers that unregister them from the multiprocessing resource tracker.

  Only call this once cancellation is certain; ``None`` entries are skipped so
  callers can pass optional queues directly.
  """
  for q in queues:
    if q is not None:
      q.cancel_join_thread()


def parent_is_alive() -> bool:
  """Whether the process that started this one is still there.

  A child cannot otherwise learn that its parent is gone: the cancel and end
  events it leaves on are the parent's to set, and ``daemon=True`` only acts
  when the parent's interpreter exits normally, not when it is killed, crashes
  or leaves through ``os._exit``. Without this check every child waits in its
  polls for a signal nobody will send, keeping its model, and a GPU worker its
  device memory, for good.

  Two signals, each covering the other's blind spot. The parent sentinel every
  start method sets up, polled with a zero timeout: the parent's process handle
  on Windows; on POSIX a pipe, whose write end every process the parent forks
  after this child started inherits too, so a fork-mode pool or an
  ``os.fork()`` in the application keeps it open past the parent's death. And
  the OS parent: the kernel hands an orphan to a new one at once, whatever fds
  survive. That is compared only where the OS parent *is* the parent, which
  under ``forkserver`` it is not (the fork server is), so a forked descendant
  does keep a forkserver pipeline waiting: the fork server's own exit hangs on
  the same pipe inheritance. Windows never reparents, so the comparison is
  inert there. A process ``multiprocessing`` did not start has no parent to
  lose and counts as alive.
  """
  parent = mp.parent_process()
  if parent is None:
    return True
  if not parent.is_alive():
    return False
  if _os_parent_is_the_parent(os.getpid(), parent.pid):
    return os.getppid() == parent.pid
  return True


@functools.lru_cache(maxsize=1)
def _os_parent_is_the_parent(pid: int, parent_pid: int) -> bool:
  """Whether ``os.getppid()`` names the parent: under spawn and fork, not forkserver.

  Decided once per process (``pid`` keys the cache, so a fork child does not
  inherit its parent's answer). Both tests are needed: a forkserver child
  always reports its start method, but a fork child inherits the parent's
  global, which unset reads as the platform default (``forkserver`` on Linux
  from 3.14); and the pid comparison only tells while the parent is alive.
  """
  return mp.get_start_method() != "forkserver" or os.getppid() == parent_pid


def acquire_or_give_up_when_cancelled(
  lock: multiprocessing.synchronize.Lock,
  cancel_event: ChildSideEvent,
  poll_interval_s: float = LOCK_POLL_INTERVAL_S,
) -> bool:
  """Take a cross-process lock, giving up if the run was cancelled or the parent died.

  A ``multiprocessing.Lock`` is a semaphore on every platform -- a POSIX
  semaphore, or a Windows kernel semaphore (``CreateSemaphore``), not a mutex.
  Neither is released when its holder is killed by SIGKILL from the OOM killer
  or by a native crash, and semaphores have no owner to abandon them to the
  next waiter, so every other process blocking on one blocks for good. Blocking
  outright would therefore turn one dead child into a wedged pipeline that no
  liveness check can report, because the survivors are alive -- just stuck.

  Polling makes the leak survivable instead: the parent notices the dead child
  within a second and sets the cancel event, and every waiter here then leaves
  on its own; a waiter whose parent has died, which no cancel will reach, leaves
  too. Returns ``False`` when it gave up, in which case the caller has *not*
  got the lock and must not touch what the lock protects.

  The non-blocking attempt first is not an optimization for its own sake. macOS
  has no ``sem_timedwait``, so CPython emulates *any* timed acquire with a
  poll loop that sleeps in steps of up to 20 ms -- which would put that latency
  on a per-batch path, and replace the kernel's wait queue with a free-for-all
  that can starve a waiter. ``acquire(block=False)`` is a plain ``sem_trywait``
  on every platform, so an uncontended take -- effectively all of them, the
  protected sections being microseconds -- costs exactly what it did before,
  and only a genuinely contended one falls back to polling.
  """
  if lock.acquire(block=False):
    return True
  while not lock.acquire(timeout=poll_interval_s):
    if not parent_is_alive() or cancel_event.is_set():
      return False
  return True


@dataclass(frozen=True)
class _ReaderFailure:
  """A payload the pump could receive but not deserialize, forwarded as data."""

  error: Exception


T = TypeVar("T")


class ThreadedQueueReader(Generic[T]):
  """Reads a cross-process queue on its own thread, so the caller cannot block.

  ``Queue.get`` is unbounded in a way its signature hides: the timeout covers
  acquiring the read lock and the poll, but not ``_recv_bytes`` -- so a message
  a killed child left half-written stops the calling thread for good, with
  nothing raised (issues #77/#83). And the write side loops on partial writes,
  so this is not preventable by keeping messages small: any message can be cut
  mid-frame when the pipe is full, down to the platform's PIPE_BUF (512 bytes
  on macOS). What can be controlled is who gets stopped.

  Reading through a sacrificial daemon thread confines the stop: the caller
  reads an in-process buffer whose timeouts are real, its liveness checks keep
  running, and a torn frame costs a parked thread instead of the run.

  One reader per queue per run. Stopping is split in two on purpose:
  ``stop()`` returns immediately, because joining a pump that is merely asleep
  in its poll costs tens of milliseconds and runs on every ``session.run``
  call -- a fixed per-call latency ``test_a_warm_call_pays_no_fixed_reader_toll``
  guards against. ``confirm_stopped()`` does the bounded join, and is called
  where the answer is actually needed: before the same queue is read again,
  and before it is closed. A pump that does not confirm is wedged inside the
  queue, and the owner must then leave that queue open -- closing it would
  free its descriptor for reuse underneath the blocked read (see
  ProcessManager._collect_wedged_drainers).
  """

  # Only a backstop: data wakes the pump through the queue, and stop wakes it
  # through the token, so nothing correct ever waits this long. It bounds the
  # exit of a pump whose stop token could not be delivered.
  _PUMP_POLL_S = 0.2

  # Bounded so the pipe's backpressure survives the reader thread: without a
  # bound the pump would drain everything a fast backend produces into the
  # parent's heap. The bound is in blocks, so the bytes scale with block size:
  # ~11 MB at the largest single-segment block (~45 KB, top_k=None), up to
  # ~270 MB at batch_size=32 with top_k=None. The buffer only fills when the
  # workers outrun the consumer; a full buffer parks the pump, which parks the
  # pipe, which parks the writer.
  _BUFFER_MAX_ITEMS = 256

  def __init__(self, q: ChildToParentQueue, name: str) -> None:
    self._q = readable(q)
    self._buffer: pyqueue.Queue = pyqueue.Queue(maxsize=self._BUFFER_MAX_ITEMS)
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._pump, name=name, daemon=True)
    self._thread.start()

  def _pump(self) -> None:
    while not self._stop.is_set():
      try:
        # A blocking get, so data wakes the pump at kernel speed -- a polling
        # read here puts its poll interval onto every block's delivery, which
        # is a per-block latency the pipeline must not have. Stopping is also
        # instant: ``stop`` sends a token through the queue. The timeout is
        # only a backstop for a stop whose token could not be delivered.
        item = self._q.get(timeout=self._PUMP_POLL_S)
      except pyqueue.Empty:
        continue
      except Exception as e:  # noqa: BLE001
        # A payload that arrived intact but cannot be deserialized surfaces
        # here as any number of exceptions. Forward it instead of dying
        # silently: the caller then fails the run the same way it would have
        # when it read the queue itself, rather than waiting on a buffer
        # nobody fills any more.
        self._forward(_ReaderFailure(e))
        return
      if isinstance(item, str) and item == _READER_STOP_TOKEN:
        # Ours (or a stray from a raced predecessor on this queue); either
        # way it is a wake-up, never data.
        continue
      if not self._forward(item):
        return

  def _forward(self, item: object) -> bool:
    # Never an unconditional put: with the buffer full that would block, and
    # close() would then misreport a merely-parked pump as wedged.
    while not self._stop.is_set():
      try:
        self._buffer.put(item, timeout=self._PUMP_POLL_S)
        return True
      except pyqueue.Full:
        continue
    return False

  def _unwrap(self, item: object) -> object:
    if isinstance(item, _ReaderFailure):
      raise RuntimeError(
        "A message on a pipeline queue could not be deserialized."
      ) from item.error
    return item

  def get(self, timeout: float) -> T:
    """Bounded for real, unlike ``Queue.get``. Raises ``queue.Empty``."""
    return cast("T", self._unwrap(self._buffer.get(timeout=timeout)))

  def get_nowait(self) -> T:
    return cast("T", self._unwrap(self._buffer.get_nowait()))

  def stop(self) -> None:
    """Ask the pump to exit; returns immediately.

    The token wakes a pump blocked waiting for data, so the exit is prompt
    rather than one poll interval away. Until ``confirm_stopped`` says
    otherwise, the pump may still take one more item off the queue -- which is
    why the owner confirms before anything reads that queue again.
    """
    self._stop.set()
    # A closed or stand-in queue cannot take the token; the pump's timeout
    # backstop covers that case.
    with suppress(Exception):
      self._q.put_nowait(_READER_STOP_TOKEN)

  def confirm_stopped(self, timeout: float = READER_CLOSE_TIMEOUT_S) -> bool:
    """Bounded join; ``False`` means the pump is wedged inside the queue."""
    self._stop.set()
    self._thread.join(timeout=timeout)
    return not self._thread.is_alive()

  def close(self, timeout: float = READER_CLOSE_TIMEOUT_S) -> bool:
    """stop + confirm in one call, for owners with no later sweep point."""
    return self.confirm_stopped(timeout=timeout)


class CountedSemaphore:
  """
  Drop-in replacement for ``mp.Semaphore`` whose ``get_value()`` works on
  macOS by mirroring acquire/release into a shared counter.
  """

  def __init__(self, initial: int = 0, ctx: BaseContext | None = None) -> None:
    # The context must match the one the pipeline's processes are created
    # with; primitives from mismatched contexts cannot be shared reliably.
    ctx = ctx if ctx is not None else mp.get_context()
    self._sem = ctx.Semaphore(initial)
    self._counter: Synchronized = ctx.Value("i", initial)
    self._counter_lock_lost = False

  def acquire(self, block: bool = True, timeout: float | None = None) -> bool:
    acquired = self._sem.acquire(block, timeout)
    if acquired:
      self._adjust_counter(-1)
    return acquired

  def release(self) -> None:
    # Counter first, then the semaphore: a permit must never be visible to a
    # waiter before the gauge has caught up (see PipelineResources.reset).
    self._adjust_counter(+1)
    self._sem.release()

  def _adjust_counter(self, delta: int) -> None:
    """Move the mirrored counter without ever blocking indefinitely on it.

    The counter is only a gauge for the progress display -- the semaphore is
    what the pipeline actually runs on. Its lock is a semaphore all the same,
    so a process killed while holding it would otherwise stop every other
    process here for the rest of the run. Giving up costs a gauge that reads a
    few counts off from then on; blocking would cost the run.
    """
    if self._counter_lock_lost:
      return
    lock = self._counter.get_lock()
    # Non-blocking first, for the reason given in
    # acquire_or_give_up_when_cancelled: this runs on every permit handed
    # between a producer and a worker, and a timed acquire is a poll loop on
    # macOS.
    if not lock.acquire(block=False) and not lock.acquire(timeout=LOCK_POLL_INTERVAL_S):
      # A microsecond-long critical section that cannot be entered within a
      # second is not contention, it is a lock that nobody will release again.
      # Stop trying, or every later call pays the same second. Said out loud
      # because the gauges silently freeze from here on, and a reader of the
      # progress output has no other way to know.
      self._counter_lock_lost = True
      _LOGGER.warning(
        "Gave up on the slot-counter lock; it is held by a process that will "
        "not release it. The slot and busy-worker gauges are frozen for the "
        "rest of this process."
      )
      return
    try:
      self._counter.value += delta
    finally:
      lock.release()

  def get_value(self) -> int:
    # Deliberately not ``self._counter.value``: that property takes the counter
    # lock, which is exactly the lock a killed process leaves held -- and this
    # is read by the performance tracker on every stats interval, so it would
    # simply move the block from the writers to the reader. A gauge does not
    # need the lock: reads of a C int do not tear, and a count that is one
    # behind costs a progress line nothing.
    return self._counter.get_obj().value

  def __enter__(self) -> bool:
    return self.acquire()

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    tb: TracebackType | None,
  ) -> None:
    self.release()
