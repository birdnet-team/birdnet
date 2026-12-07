"""What `birdnet-benchmark` sets up before a run, and the worker count it runs with."""

import logging
import os
from argparse import Namespace
from collections.abc import Callable

import pytest

from birdnet_benchmark import cli

pytestmark = pytest.mark.no_tf


@pytest.fixture
def package_logger(monkeypatch: pytest.MonkeyPatch) -> logging.Logger:
  """A logger outside logging's registry, standing in for birdnet's."""
  logger = logging.Logger("birdnet_tests.benchmark_cli")
  monkeypatch.setattr(cli, "get_package_logger", lambda: logger)
  return logger


@pytest.fixture
def basic_configs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
  calls: list[dict[str, object]] = []
  monkeypatch.setattr(cli.logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
  return calls


@pytest.fixture
def runs(
  monkeypatch: pytest.MonkeyPatch,
  package_logger: logging.Logger,
  basic_configs: list[dict[str, object]],
) -> list[Namespace]:
  """The options of every run, with the command's process-wide setup kept local."""
  ran: list[Namespace] = []
  monkeypatch.setattr(cli, "run_benchmark_from_ns", ran.append)
  monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "0")
  return ran


def _cpu_count(physical: int | None) -> Callable[[bool], int | None]:
  def cpu_count(logical: bool = True) -> int | None:
    return 99 if logical else physical

  return cpu_count


@pytest.mark.parametrize(("physical", "workers"), [(6, 6), (None, 4)])
def test_workers_default_to_the_physical_cores(
  runs: list[Namespace],
  monkeypatch: pytest.MonkeyPatch,
  physical: int | None,
  workers: int,
) -> None:
  monkeypatch.setattr(cli.psutil, "cpu_count", _cpu_count(physical))

  cli.run_benchmark_from_args(["audio.wav"])

  [ns] = runs
  assert ns.workers == workers


def test_a_given_worker_count_is_kept(
  runs: list[Namespace], monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr(cli.psutil, "cpu_count", _cpu_count(6))

  cli.run_benchmark_from_args(["audio.wav", "-w", "3"])

  [ns] = runs
  assert ns.workers == 3


def test_the_command_sets_up_logging_and_quiets_tensorflow(
  runs: list[Namespace],
  package_logger: logging.Logger,
  basic_configs: list[dict[str, object]],
) -> None:
  cli.run_benchmark_from_args(["audio.wav", "-w", "1"])

  assert len(runs) == 1
  assert [kwargs["level"] for kwargs in basic_configs] == [logging.WARNING]
  assert package_logger.level == logging.DEBUG
  assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "3"
