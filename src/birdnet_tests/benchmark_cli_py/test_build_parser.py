"""The parser of `birdnet-benchmark`, which the documentation build also calls."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from birdnet_benchmark.cli import build_parser

pytestmark = pytest.mark.no_tf


def test_defaults_without_options() -> None:
  ns = build_parser().parse_args(["audio.wav"])

  assert vars(ns) == {
    "inputs": {Path("audio.wav")},
    "model_version": "2.4",
    "backend": "tf",
    "tf_library": "tflite",
    "precision": "fp32",
    "producers": 1,
    "workers": None,
    "top_k": 5,
    "batch_size": 1,
    "half_precision": False,
    "devices": ["CPU"],
    "overlap": 0.0,
    "confidence": 0.1,
    "prefetch_ratio": 1,
    "speed": 1.0,
    "show_stats": "benchmark",
    "use_perch": False,
  }


@pytest.mark.parametrize("level", ["no", "minimal"])
def test_show_stats_rejects_the_levels_without_statistics(
  level: str, capsys: pytest.CaptureFixture[str]
) -> None:
  with pytest.raises(SystemExit) as exited:
    build_parser().parse_args(["audio.wav", "--show-stats", level])

  assert exited.value.code == 2
  error = capsys.readouterr().err
  assert "--show-stats: invalid choice" in error
  assert f"'{level}'" in error


@pytest.mark.parametrize("level", ["progress", "benchmark"])
def test_show_stats_accepts_the_levels_with_statistics(level: str) -> None:
  ns = build_parser().parse_args(["audio.wav", "--show-stats", level])

  assert ns.show_stats == level


def test_options_with_choices_list_them_in_the_help() -> None:
  # argparse prints the choices only for an option without a metavar.
  with_choices = [a for a in build_parser()._actions if a.choices is not None]

  assert {a.dest for a in with_choices} == {
    "model_version",
    "backend",
    "tf_library",
    "precision",
    "show_stats",
  }
  assert [a.dest for a in with_choices if a.metavar is not None] == []


def test_the_help_says_what_devices_and_half_precision_apply_to() -> None:
  help_text = " ".join(build_parser().format_help().split())

  assert "device of the workers" in help_text
  assert "store the scores as float16" in help_text


def test_building_the_parser_changes_nothing_in_the_process() -> None:
  code = """
    import logging
    import os
    import sys

    from birdnet.utils.logging_utils import get_package_logger
    from birdnet_benchmark.cli import build_parser

    root = logging.getLogger()
    before = (list(root.handlers), root.level, get_package_logger().level)
    # Emptied, so a variable the parser sets shows even if it was inherited.
    os.environ.clear()

    build_parser()

    assert dict(os.environ) == {}
    assert (list(root.handlers), root.level, get_package_logger().level) == before
    loaded = [m for m in sys.modules if m.partition(".")[0] in ("tensorflow", "torch")]
    assert loaded == [], loaded
  """
  subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=120)
