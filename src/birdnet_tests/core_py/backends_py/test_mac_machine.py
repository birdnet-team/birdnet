"""A Mac is told from other systems, and its machine type with it."""

from __future__ import annotations

import platform
import sys

import pytest

from birdnet.core import backends

pytestmark = pytest.mark.no_tf


@pytest.mark.parametrize(
  ("system", "machine", "expected"),
  [
    ("darwin", "arm64", "arm64"),
    ("darwin", "x86_64", "x86_64"),
    ("linux", "aarch64", None),
    ("win32", "AMD64", None),
  ],
)
def test_the_machine_type_is_given_on_a_mac_only(
  monkeypatch: pytest.MonkeyPatch, system: str, machine: str, expected: str | None
) -> None:
  monkeypatch.setattr(sys, "platform", system)
  monkeypatch.setattr(platform, "machine", lambda: machine)
  assert backends.mac_machine() == expected
  assert backends.on_apple_silicon() is (expected == "arm64")


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
@pytest.mark.parametrize(
  ("device", "expected"),
  [
    ("GPU", True),
    ("GPU:0", True),
    (["CPU", "GPU"], True),
    ("CPU", False),
    (["CPU", "CPU"], False),
  ],
)
def test_a_gpu_among_the_devices_of_a_mac_is_a_macs_gpu(
  monkeypatch: pytest.MonkeyPatch,
  machine: str,
  device: str | list[str],
  expected: bool,
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: machine)
  assert backends.uses_mac_gpu(device) is expected


@pytest.mark.parametrize("device", ["GPU", "CPU", ["CPU", "GPU:1"]])
def test_no_device_of_another_system_is_a_macs_gpu(
  monkeypatch: pytest.MonkeyPatch, device: str | list[str]
) -> None:
  monkeypatch.setattr(backends, "mac_machine", lambda: None)
  assert not backends.uses_mac_gpu(device)
