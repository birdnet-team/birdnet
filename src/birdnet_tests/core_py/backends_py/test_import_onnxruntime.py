"""ONNX Runtime is imported with ORT_DISABLE_TELEMETRY=1 unless the variable is set.

Outside Windows ONNX Runtime uploads a device id and the machine's details from the
import on; only the variable stops that, set before the process's first import. An
empty value does not stop it, so it counts as unset.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import birdnet
from birdnet_tests.helper import ensure_onnxruntime_or_skip

pytestmark = pytest.mark.no_tf

_VARIABLE = "ORT_DISABLE_TELEMETRY"
_TIMEOUT_S = 120

# Prints the variable as the process's first import of onnxruntime sees it.
_REPORT_THE_VARIABLE = """
def report(event, args):
  if event == "import" and args[0] == "onnxruntime":
    print(os.environ.get("ORT_DISABLE_TELEMETRY"), flush=True)

sys.addaudithook(report)
"""


def _import_onnxruntime(folder: Path, value: str | None, first: str = "") -> str:
  """Imports onnxruntime through birdnet in a new interpreter with its home in `folder`.

  The interpreter has its temporary folder there too and ends right after the
  import, long before ONNX Runtime's uploader first tries to send, about 9 s after it.
  """
  home, temp = folder / "home", folder / "temp"
  home.mkdir(parents=True)
  temp.mkdir()
  environment = {
    k: v for k, v in os.environ.items() if k != _VARIABLE and not k.startswith("XDG_")
  }
  environment.update(HOME=str(home), TMPDIR=str(temp))
  if value is not None:
    environment[_VARIABLE] = value
  snippet = (
    f"import os, sys\n{first}\n"
    "from birdnet.core.backends import import_onnxruntime\n"
    "import_onnxruntime()\n"
    "os._exit(0)\n"
  )
  return subprocess.run(
    [sys.executable, "-c", snippet],
    env=environment,
    capture_output=True,
    text=True,
    check=True,
    timeout=_TIMEOUT_S,
  ).stdout


@pytest.mark.parametrize(
  ("value", "seen"),
  [(None, "1"), ("", "1"), (" ", "1"), ("true", "true"), ("0", "0")],
)
def test_onnxruntime_is_imported_with_the_variable_set_unless_it_was_already(
  tmp_path: Path, value: str | None, seen: str
) -> None:
  ensure_onnxruntime_or_skip()
  if value == "0" and _has_an_uploader_the_variable_stops():
    pytest.skip("0 would start ONNX Runtime's uploader")

  printed = _import_onnxruntime(tmp_path, value, first=_REPORT_THE_VARIABLE)

  assert printed.split() == [seen]


class _DirectImports(ast.NodeVisitor):
  """The lines that import onnxruntime at run time, outside the function allowed to."""

  def __init__(self, allowed_in: str | None) -> None:
    self.lines: list[int] = []
    self._allowed_in = allowed_in

  def visit_If(self, node: ast.If) -> None:
    if ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
      for child in node.orelse:
        self.visit(child)
    else:
      self.generic_visit(node)

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    if node.name != self._allowed_in:
      self.generic_visit(node)

  def visit_Import(self, node: ast.Import) -> None:
    if any(alias.name.partition(".")[0] == "onnxruntime" for alias in node.names):
      self.lines.append(node.lineno)

  def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
    if node.level == 0 and (node.module or "").partition(".")[0] == "onnxruntime":
      self.lines.append(node.lineno)

  def visit_Call(self, node: ast.Call) -> None:
    name = getattr(node.func, "attr", getattr(node.func, "id", None))
    if (
      name in ("import_module", "__import__")
      and node.args
      and isinstance(node.args[0], ast.Constant)
      and str(node.args[0].value).partition(".")[0] == "onnxruntime"
    ):
      self.lines.append(node.lineno)
    self.generic_visit(node)


def test_the_library_imports_onnxruntime_through_import_onnxruntime_only() -> None:
  package = Path(birdnet.__file__).parent
  direct = []
  for source in sorted(package.rglob("*.py")):
    allowed_in = (
      "import_onnxruntime" if source == package / "core" / "backends.py" else None
    )
    visitor = _DirectImports(allowed_in)
    visitor.visit(ast.parse(source.read_bytes()))
    direct += [f"{source.relative_to(package).as_posix()}:{n}" for n in visitor.lines]

  assert direct == []


def _binaries_naming(text: bytes) -> list[Path]:
  """ONNX Runtime's binaries that contain `text`."""
  spec = importlib.util.find_spec("onnxruntime")
  assert spec is not None
  assert spec.origin is not None
  capi = Path(spec.origin).parent / "capi"
  patterns = (
    "onnxruntime_pybind11_state*",
    "libonnxruntime.so*",
    "libonnxruntime.*.dylib",
    "onnxruntime.dll",
  )
  return [
    binary
    for pattern in patterns
    for binary in capi.glob(pattern)
    if text in binary.read_bytes()
  ]


def _has_an_uploader_the_variable_stops() -> bool:
  return _binaries_naming(b"ORT_DISABLE_TELEMETRY") != []


@pytest.mark.skipif(sys.platform != "linux", reason="measured on Linux only")
@pytest.mark.parametrize("value", [None, "", " "])
def test_the_import_leaves_no_device_id(tmp_path: Path, value: str | None) -> None:
  ensure_onnxruntime_or_skip()
  if not _has_an_uploader_the_variable_stops():
    pytest.skip("this ONNX Runtime build has no uploader that the variable stops")
  # The uploader keeps its device id under ~/.cache, inside the home looked at here.
  assert _binaries_naming(b"DeveloperTools/.onnxruntime") != []

  _import_onnxruntime(tmp_path, value)

  assert [*(tmp_path / "home").rglob("*"), *(tmp_path / "temp").rglob("*")] == []
