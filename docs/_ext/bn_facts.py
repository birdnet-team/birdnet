"""Tables and values read from the code of the version being built.

The directives render birdnet's own tables, classes and dependency markers, and the
``bn-const`` role renders one value, so every published version shows its own. A
source that is gone or has changed shape is a warning, and nothing is rendered.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
import numbers
import re
import textwrap
import tomllib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import ClassVar
from urllib.parse import urlsplit

from docutils import nodes
from docutils.parsers.rst import directives
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective, SphinxRole

import birdnet

logger = logging.getLogger(__name__)

Inline = list[nodes.Node]
_OptionSpec = dict[str, Callable[[str], object]]

_DASH = "–"
# Keeps a number on the line of its unit.
_UNIT_SPACE = "\N{NO-BREAK SPACE}"
_BYTE_UNITS = {"MB": 10**6, "MiB": 2**20, "GiB": 2**30}
_CONST_FORMATS = ("int", *_BYTE_UNITS, "duration", "list", "code", "name")
# Largest first: a duration takes the first unit that divides it.
_DURATION_UNITS = (("h", 3600), ("min", 60), ("s", 1))
_CONST_ROOTS = ("birdnet", "birdnet_benchmark")
# Keyed by library for the tf backend, by backend otherwise.
_RUNTIMES = {
  "tflite": "TensorFlow",
  "litert": "LiteRT",
  "pb": "TensorFlow",
  "pt": "PyTorch",
  "onnx": "ONNX Runtime",
}
_LOADERS = {"official": "load", "custom": "load_custom", "perch": "load_perch_v2"}
_LANGUAGE_NAMES = {
  "af": "Afrikaans",
  "ar": "Arabic",
  "bg": "Bulgarian",
  "ca": "Catalan",
  "cs": "Czech",
  "cy": "Welsh",
  "da": "Danish",
  "de": "German",
  "en_uk": "English (UK)",
  "en_us": "English (US)",
  "es": "Spanish",
  "es_ec": "Spanish (Ecuador)",
  "es_es": "Spanish (Spain)",
  "es_mx": "Spanish (Mexico)",
  "fa": "Persian",
  "fi": "Finnish",
  "fr": "French",
  "hr": "Croatian",
  "hu": "Hungarian",
  "it": "Italian",
  "ja": "Japanese",
  "ko": "Korean",
  "lt": "Lithuanian",
  "nl": "Dutch",
  "no": "Norwegian",
  "pl": "Polish",
  "pt": "Portuguese",
  "pt_pt": "Portuguese (Portugal)",
  "ro": "Romanian",
  "ru": "Russian",
  "sk": "Slovak",
  "sl": "Slovenian",
  "sr": "Serbian",
  "sv": "Swedish",
  "th": "Thai",
  "tr": "Turkish",
  "uk": "Ukrainian",
  "zh": "Chinese",
}
# Column, marker values, and the _WHEEL_MINORS row model_loader picks there.
_PLATFORMS = (
  ("Linux x86_64", "linux", "x86_64", "linux"),
  ("Linux aarch64", "linux", "aarch64", "linux"),
  ("macOS arm64", "darwin", "arm64", "macos-arm64"),
  ("macOS x86_64", "darwin", "x86_64", "macos-x86_64"),
  ("Windows x86_64", "win32", "AMD64", "windows-amd64"),
)
_SYSTEMS = {
  "linux": ("Linux", "posix"),
  "darwin": ("Darwin", "posix"),
  "win32": ("Windows", "nt"),
}
# Runtime, distribution, extra (None: the base install), and an extra the
# requirement itself must carry.
_WHEEL_ROWS = (
  ("ONNX Runtime", "onnxruntime", None, None),
  ("LiteRT", "ai-edge-litert", None, None),
  ("TensorFlow", "tensorflow", "tf", None),
  ("TensorFlow with CUDA", "tensorflow", "and-cuda", "and-cuda"),
  ("PyTorch", "torch", "pt", None),
)
_OPERATOR_ORDER = {"==": 0, "===": 0, "~=": 1, ">=": 2, ">": 3, "<=": 4, "<": 5}
_URL = re.compile(r"https://\S+")
# An f-string names its host only when the literal part ends the host.
_LITERAL_HOST = re.compile(r"https://[^/?#\s]+[/?#]")
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


class _FactError(Exception):
  """A source is missing or has changed shape, or the page names something unknown."""


def _module(name: str) -> ModuleType:
  try:
    return importlib.import_module(name)
  except ImportError as err:
    raise _FactError(f"cannot import {name} ({err})") from None


def _get(owner: object, name: str) -> object:
  try:
    return getattr(owner, name)
  except AttributeError:
    label = getattr(owner, "__name__", type(owner).__name__)
    raise _FactError(f"{label}.{name} does not exist") from None


def _mapping(module: ModuleType, name: str) -> dict:
  table = _get(module, name)
  if not isinstance(table, dict) or not table:
    raise _FactError(f"{module.__name__}.{name} is not a non-empty dict")
  return table


def _constant(name: str) -> object:
  return _get(_module("birdnet.globals"), name)


def _split(argument: str | None) -> list[str]:
  return [part.strip() for part in (argument or "").split(",") if part.strip()]


def _text(text: str) -> nodes.Text:
  return nodes.Text(text)


def _code(text: str) -> nodes.literal:
  return nodes.literal(text, text)


def _joined(parts: Iterable[Inline], separator: str = ", ") -> Inline:
  out: Inline = []
  for part in parts:
    if out:
      out.append(_text(separator))
    out.extend(part)
  return out


def _codes(texts: Iterable[str]) -> Inline:
  return _joined([_code(text)] for text in texts)


def _nowrap(*parts: nodes.Node) -> nodes.inline:
  """One value made of several parts, kept on one line (class ``bn-nowrap``)."""
  return nodes.inline("", "", *parts, classes=["bn-nowrap"])


def _xref(docname: str, kind: str, target: str, text: str) -> addnodes.pending_xref:
  ref = addnodes.pending_xref(
    "",
    refdomain="py",
    reftype=kind,
    reftarget=target,
    refexplicit=True,
    refwarn=True,
    refdoc=docname,
  )
  ref["py:module"] = None
  ref["py:class"] = None
  ref += nodes.literal(text, text, classes=["xref", "py", f"py-{kind}"])
  return ref


def _class_ref(docname: str, cls: type) -> Inline:
  # Only a public name has an API entry to link to.
  if getattr(birdnet, cls.__name__, None) is cls:
    return [_xref(docname, "class", f"birdnet.{cls.__name__}", cls.__name__)]
  return [_code(cls.__name__)]


def _number(value: float) -> str:
  return f"{value:,g}" if isinstance(value, float) else f"{value:,}"


def _hertz(value: float) -> str:
  if value >= 1000:
    return f"{_number(value / 1000)}{_UNIT_SPACE}kHz"
  return f"{_number(value)}{_UNIT_SPACE}Hz"


def _seconds(value: float) -> str:
  return f"{float(value):g}{_UNIT_SPACE}s"


def _size(value: float, unit: str) -> str:
  amount = value / _BYTE_UNITS[unit]
  if amount >= 10:
    shown = f"{amount:,.0f}"
  elif amount >= 1:
    shown = f"{amount:.1f}".removesuffix(".0")
  else:
    shown = f"{amount:.2g}"
  return f"{shown}{_UNIT_SPACE}{unit}"


def _duration(seconds: float) -> str:
  """Seconds in the largest unit that gives a whole number: 24 h, 30 min, 90 s."""
  if not math.isfinite(seconds):
    raise _FactError(f"{seconds!r} is not a finite number of seconds")
  for unit, size in _DURATION_UNITS:
    if seconds and seconds % size == 0:
      return f"{int(seconds // size):,}{_UNIT_SPACE}{unit}"
  shown = f"{int(seconds):,}" if seconds == int(seconds) else f"{seconds:,}"
  return f"{shown}{_UNIT_SPACE}s"


def _table(
  head: list[Inline],
  body: list[list[Inline]],
  *,
  stub: bool = False,
  title: Inline | None = None,
  classes: Iterable[str] = (),
) -> nodes.table:
  """The node tree a ``list-table`` without widths builds."""
  table = nodes.table(classes=list(classes))
  if title:
    table += nodes.title("", "", *title)
  group = nodes.tgroup(cols=len(head))
  table += group
  for index in range(len(head)):
    colspec = nodes.colspec(colwidth=1)
    if stub and index == 0:
      colspec["stub"] = 1
    group += colspec
  thead = nodes.thead()
  thead += _row(head)
  tbody = nodes.tbody()
  tbody.extend(_row(cells) for cells in body)
  group += [thead, tbody]
  return table


def _row(cells: list[Inline]) -> nodes.row:
  row = nodes.row()
  for cell in cells:
    entry = nodes.entry()
    if cell:
      entry += nodes.paragraph("", "", *cell)
    row += entry
  return row


def _source_files(obj: object) -> Iterator[str]:
  """The file of obj's module and, for a class, those of its birdnet base classes."""
  for item in obj.__mro__ if isinstance(obj, type) else [obj]:
    module = item if isinstance(item, ModuleType) else inspect.getmodule(item)
    if module is None or module.__name__.partition(".")[0] not in _CONST_ROOTS:
      continue
    if (path := getattr(module, "__file__", None)) is not None:
      yield path


class _FactDirective(SphinxDirective):
  """Turns a missing or changed source into a warning that names it."""

  option_spec: ClassVar[_OptionSpec] = {}

  def run(self) -> list[nodes.Node]:
    try:
      return self.build()
    except _FactError as err:
      self.warn(str(err))
    except Exception as err:
      # Code that changed under the directive: a warning, not a traceback.
      self.warn(f"cannot read the code: {type(err).__name__}: {err}")
    return []

  def build(self) -> list[nodes.Node]:
    raise NotImplementedError

  def warn(self, message: str) -> None:
    logger.warning(
      "%s: %s",
      self.name,
      message,
      location=self.get_location(),
      type="bn_facts",
      subtype=self.name,
    )

  def depend(self, *objects: object) -> None:
    for path in {path for obj in objects for path in _source_files(obj)}:
      self.env.note_dependency(path)

  def caption(self) -> Inline | None:
    if "caption" not in self.options:
      return None
    parsed, messages = self.state.inline_text(self.options["caption"], self.lineno)
    return [*parsed, *messages]

  def chosen(self, option: str, known: Iterable[str]) -> list[str]:
    known = list(known)
    chosen = _split(self.options.get(option))
    if unknown := [value for value in chosen if value not in known]:
      raise _FactError(
        f"unknown :{option}: {', '.join(unknown)}; known: {', '.join(known)}"
      )
    return chosen


# Support matrix


@dataclass
class _Row:
  kind: str
  model_type: str
  version: str
  backend: str
  model: type
  arguments: list[str]
  libraries: list[str]
  runtime: str
  # (precision, backend class); several per precision when the file decides.
  variants: list[tuple[str, type]]
  version_text: str | None = None
  is_raven: bool | None = None
  is_raven_default: bool = False

  @property
  def acoustic(self) -> bool:
    return self.model_type == _constant("MODEL_TYPE_ACOUSTIC")

  @property
  def precisions(self) -> list[str]:
    order = list(reversed(_constant("VALID_MODEL_PRECISIONS")))
    found = {precision for precision, _ in self.variants}
    return sorted(found, key=lambda p: order.index(p) if p in order else len(order))


def _keyed_specs(module: ModuleType, name: str) -> Iterator[tuple[tuple, object]]:
  for key, spec in _mapping(module, name).items():
    if not (isinstance(key, tuple) and len(key) == 3):
      raise _FactError(
        f"{module.__name__}.{name} has a key {key!r}, not "
        "(model_type, version, backend)"
      )
    yield key, spec


def _official_arguments(ml: ModuleType, backend: str) -> list[str]:
  """The keyword arguments `_load_official` lets through, read from its source."""
  tree = ast.parse(textwrap.dedent(inspect.getsource(_get(ml, "_load_official"))))
  calls = [
    node
    for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Name)
    and node.func.id == "_validate_kwargs_allowed"
    and len(node.args) == 2
  ]
  if len(calls) != 1:
    raise _FactError(
      "birdnet.model_loader._load_official no longer calls "
      "_validate_kwargs_allowed(model_kwargs, allowed) once"
    )
  allowed = eval(
    compile(ast.Expression(calls[0].args[1]), "<_load_official>", "eval"),
    vars(ml),
    {"backend": backend},
  )
  return sorted(allowed or ())


def _libraries(arguments: list[str], checks_v3_0_tf_runtime: bool) -> list[str]:
  if _constant("LIBRARY_TF_PARAM") not in arguments:
    return []
  libraries = list(_constant("VALID_LIBRARY_TYPES"))
  if not checks_v3_0_tf_runtime:
    return libraries
  check = _get(_module("birdnet.geo.models.v3_0.tf"), "check_tf_library_for_v3_0")
  accepted = []
  for library in libraries:
    try:
      check(library)
    except (RuntimeError, ValueError):
      continue
    accepted.append(library)
  return accepted


def _runtime(backend: str, libraries: list[str], tf_versions: str | None) -> str:
  names = []
  for key in libraries or [backend]:
    if key not in _RUNTIMES:
      raise _FactError(f"no runtime is known for {key!r}: add it to _RUNTIMES")
    name = _RUNTIMES[key]
    names.append(
      f"{name} {tf_versions}" if tf_versions and name == "TensorFlow" else name
    )
  return " or ".join(names)


def _spec_fields(kind: str, key: tuple, spec: object, arguments: list[str]) -> dict:
  model_type, version, backend = key
  checks = bool(_get(spec, "checks_v3_0_tf_runtime"))
  libraries = _libraries(arguments, checks)
  tf_versions = None
  if checks:
    geo_tf = _module("birdnet.geo.models.v3_0.tf")
    versions = _get(geo_tf, "supported_tf_versions_for_v3_0")()
    last = int(_get(geo_tf, "_SUPPORTED_TF_LAST_PYTHON_MINOR"))
    tf_versions = f"{versions} (up to Python 3.{last})"
  return {
    "kind": kind,
    "model_type": model_type,
    "version": version,
    "backend": backend,
    "model": _get(spec, "model"),
    "arguments": arguments,
    "libraries": libraries,
    "runtime": _runtime(backend, libraries, tf_versions),
  }


def _official_rows() -> list[_Row]:
  ml = _module("birdnet.model_loader")
  rows = []
  for key, spec in _keyed_specs(ml, "_OFFICIAL_MODELS"):
    fields = _spec_fields("official", key, spec, _official_arguments(ml, key[2]))
    rows.append(_Row(**fields, variants=list(dict(_get(spec, "backends")).items())))
  return rows


def _custom_rows() -> list[_Row]:
  ml = _module("birdnet.model_loader")
  inspected = _mapping(ml, "_CUSTOM_TFLITE_BACKENDS")
  rows = []
  for key, spec in _keyed_specs(ml, "_CUSTOM_MODELS"):
    arguments = sorted(_get(spec, "allowed_kwargs") or ())
    fields = _spec_fields("custom", key, spec, arguments)
    backends = list(dict(_get(spec, "backends")).items())
    resolve = _get(spec, "resolve")
    if resolve is None:
      rows.append(_Row(**fields, variants=backends))
    elif resolve is _get(ml, "_resolve_custom_tflite"):
      # A file in a precision without a fixed backend is inspected and picks one of
      # these by what it exposes.
      fixed = {precision for precision, _ in backends}
      from_file = [
        (p, cls)
        for (v, p, *_), cls in inspected.items()
        if v == key[1] and p not in fixed
      ]
      rows.append(_Row(**fields, variants=backends + from_file))
    elif resolve is _get(ml, "_resolve_custom_pb"):
      default = bool(_get(spec, "is_raven_default"))
      # The precision is checked against `backends` before the flag picks a class.
      raven = [(precision, _get(spec, "raven_backend")) for precision, _ in backends]
      for flag, variants in ((False, backends), (True, raven)):
        row = _Row(**fields, variants=variants, is_raven=flag, is_raven_default=default)
        rows.append(row)
    else:
      name = getattr(resolve, "__name__", repr(resolve))
      raise _FactError(
        f"_CUSTOM_MODELS[{key!r}] picks its backend with {name}, which this "
        "directive does not know"
      )
  return rows


def _perch_backend(ml: ModuleType) -> type:
  """The class `load_perch_v2` passes as backend_type, read from its source."""
  tree = ast.parse(textwrap.dedent(inspect.getsource(_get(ml, "load_perch_v2"))))
  values = []
  for node in ast.walk(tree):
    if isinstance(node, ast.keyword) and node.arg == "backend_type":
      values.append(node.value)
    elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      if any(isinstance(t, ast.Name) and t.id == "backend_type" for t in targets):
        values.append(node.value)
  names = {value.id for value in values if isinstance(value, ast.Name)}
  names.discard("backend_type")
  if len(names) != 1 or not all(isinstance(value, ast.Name) for value in values):
    raise _FactError(
      "birdnet.model_loader.load_perch_v2 no longer passes one named class as "
      "backend_type"
    )
  backend_class = _get(ml, names.pop())
  if not isinstance(backend_class, type):
    raise _FactError(f"load_perch_v2's backend_type {backend_class!r} is not a class")
  return backend_class


def _perch_rows() -> list[_Row]:
  ml = _module("birdnet.model_loader")
  signature = inspect.signature(_get(ml, "load_perch_v2"))
  model = signature.return_annotation
  acoustic = _get(_module("birdnet.acoustic.models.base"), "AcousticModelBase")
  if not (isinstance(model, type) and issubclass(model, acoustic)):
    raise _FactError("load_perch_v2 is not annotated to return an acoustic model")
  backend_class = _perch_backend(ml)
  pb = _module("birdnet.acoustic.models.perch_v2.pb")
  minimum = ".".join(map(str, _get(pb, "_MIN_TF_VERSION_PERCH_V2")))
  backend = backend_class.name()
  version = str(model.get_version())
  common = inspect.signature(_get(ml, "load")).parameters
  row = _Row(
    kind="perch",
    model_type=str(_constant("MODEL_TYPE_ACOUSTIC")),
    version=version,
    backend=backend,
    model=model,
    arguments=[name for name in signature.parameters if name not in common],
    libraries=[],
    runtime=_runtime(backend, [], f"{minimum} or newer"),
    variants=[(backend_class.precision(), backend_class)],
    version_text=f"Perch {version}",
  )
  return [row]


def _rows(kind: str) -> list[_Row]:
  builders = {"official": _official_rows, "custom": _custom_rows, "perch": _perch_rows}
  kinds = list(builders) if kind == "all" else [kind]
  return [row for name in kinds for row in builders[name]()]


def _configs(row: _Row) -> ModuleType:
  domain = "acoustic" if row.acoustic else "geo"
  return _module(f"birdnet.{domain}.inference.configs")


def _gpu_allowed(row: _Row, cls: type) -> bool:
  config = _get(_configs(row), "ProcessingConfig")
  try:
    _get(config, "validate_device_for_backend")("GPU", cls)
  except ValueError:
    return False
  return True


def _devices(row: _Row, cls: type) -> list[str]:
  devices = ["CPU", "GPU"] if _gpu_allowed(row, cls) else ["CPU"]
  onnx = _get(_module("birdnet.core.backends"), "OnnxBackend")
  # ProcessingConfig.validate_mac_gpu refuses every custom model.
  custom = row.kind == "custom"
  if not custom and issubclass(cls, onnx) and _get(cls, "coreml_input_samples")():
    devices.append("Mac GPU")
  return devices


def _segment_default(model: type) -> float | None:
  parameters = inspect.signature(_get(model, "predict")).parameters
  parameter = parameters.get("segment_size_s")
  if parameter is None or parameter.default is inspect.Parameter.empty:
    return None
  return float(parameter.default)


def _check_segment(row: _Row) -> None:
  """A backend with a fixed input belongs to a model whose segment length is free."""
  if not row.acoustic or _segment_default(row.model) is not None:
    return
  for _, cls in row.variants:
    if cls.fixed_input_samples() is not None:
      raise _FactError(
        f"{row.model.__name__}.predict has no parameter segment_size_s with a "
        f"default, but {cls.__name__} takes a fixed input"
      )


def _segment(row: _Row, cls: type) -> str:
  fixed = cls.fixed_input_samples()
  if fixed is not None:
    return f"{_seconds(fixed / row.model.get_sample_rate())} only"
  default = _segment_default(row.model)
  if default is not None:
    return f"any (default {_seconds(default)})"
  return _seconds(row.model.get_segment_size_s())


def _limits(row: _Row, cls: type) -> list[tuple[str, Inline]]:
  items: list[tuple[str, Inline]] = []
  if not _gpu_allowed(row, cls):
    items.append(("cpu", [_text("CPU only")]))
  if row.acoustic:
    largest = cls.max_batch_size()
    if largest is not None:
      size = "batch size 1" if largest == 1 else f"batch size up to {largest}"
      items.append(("batch", [_text(size)]))
    fixed = cls.fixed_input_samples()
    if fixed is not None and _segment_default(row.model) is not None:
      length = _seconds(fixed / row.model.get_sample_rate())
      items.append(("segment", [_text(f"{length} segments only")]))
    if not cls.supports_encoding():
      items.append(("embeddings", [_text("no embeddings")]))
  if row.libraries and set(row.libraries) != set(_constant("VALID_LIBRARY_TYPES")):
    library = [_text("library "), *_codes(row.libraries), _text(" only")]
    items.append(("library", library))
  return items


_BY_FILE = ", depending on the file"


def _by_precision(row: _Row) -> dict[str, list[type]]:
  """The classes of each precision, fp32 first; several where the file decides."""
  classes: dict[str, list[type]] = {precision: [] for precision in row.precisions}
  for precision, cls in row.variants:
    classes[precision].append(cls)
  return classes


def _with(precisions: list[str]) -> Inline:
  return [_text(" with "), *_codes(precisions)]


def _per_variant(row: _Row, value: Callable[[type], str]) -> Inline:
  """One value, or each value with the precisions (or the file) it depends on."""
  if not row.acoustic:
    return [_text(_DASH)]
  classes = _by_precision(row)
  groups: dict[tuple[str, ...], list[str]] = {}
  for precision, group in classes.items():
    shown = tuple(dict.fromkeys(value(cls) for cls in group))
    groups.setdefault(shown, []).append(precision)
  parts = []
  for shown, precisions in groups.items():
    part: Inline = [_text(" or ".join(shown))]
    if len(groups) > 1:
      part += _with(precisions)
    if len(shown) > 1:
      part.append(_text(_BY_FILE))
    parts.append(part)
  return _joined(parts, "; ")


def _items_per_variant(
  row: _Row, items: Callable[[type], list[tuple[str, Inline]]], separator: str
) -> Inline:
  """The items every variant has, then each other one with what it depends on."""
  classes = _by_precision(row)
  found: dict[str, Inline] = {}
  counts: dict[str, Counter[str]] = {}
  for precision, group in classes.items():
    for cls in group:
      for key, inline in items(cls):
        found.setdefault(key, inline)
        counts.setdefault(key, Counter())[precision] += 1
  parts = []
  for key, inline in found.items():
    have = counts[key]
    always = [p for p in classes if have[p] == len(classes[p])]
    sometimes = [p for p in classes if 0 < have[p] < len(classes[p])]
    part = [*inline]
    if always and len(always) < len(classes):
      part += _with(always)
    if sometimes:
      if always:
        part.append(_text(", and"))
      if always or len(sometimes) < len(classes):
        part += _with(sometimes)
      part.append(_text(_BY_FILE))
    parts.append(part)
  return _joined(parts, separator) if parts else [_text(_DASH)]


def _yes(flag: bool) -> str:
  return "yes" if flag else "no"


def _function_cell(row: _Row, doc: str) -> Inline:
  name = _LOADERS[row.kind]
  return [_xref(doc, "func", f"birdnet.{name}", f"{name}()")]


def _version_cell(row: _Row, doc: str) -> Inline:
  return [_text(row.version_text)] if row.version_text else [_code(row.version)]


def _backend_cell(row: _Row, doc: str) -> Inline:
  cell: Inline = [_code(row.backend)]
  if row.is_raven is not None:
    name = _get(_module("birdnet.model_loader"), "CUSTOM_PB_IS_RAVEN_PARAM")
    cell = [_nowrap(*cell, _text(" with "), _code(f"{name}={row.is_raven}"))]
    if row.is_raven == row.is_raven_default:
      cell.append(_text(" (default)"))
  return cell


def _batch_cell(row: _Row, doc: str) -> Inline:
  def largest(cls: type) -> str:
    size = cls.max_batch_size()
    return "any" if size is None else str(size)

  return _per_variant(row, largest)


def _list(parts: Inline) -> Inline:
  """A short list of values (class ``bn-list``): the theme keeps it on one line where
  the table still fits and gets no taller."""
  return [nodes.inline("", "", *parts, classes=["bn-list"])]


def _devices_cell(row: _Row, doc: str) -> Inline:
  def devices(cls: type) -> list[tuple[str, Inline]]:
    return [(device, [_text(device)]) for device in _devices(row, cls)]

  return _list(_items_per_variant(row, devices, ", "))


def _listed(values: list[str]) -> Inline:
  return _list(_codes(values)) if values else [_text(_DASH)]


_MATRIX_COLUMNS: dict[str, tuple[str, Callable[[_Row, str], Inline]]] = {
  "function": ("Function", _function_cell),
  "model-type": ("Model", lambda row, doc: [_code(row.model_type)]),
  "version": ("Version", _version_cell),
  "backend": ("Backend", _backend_cell),
  "precisions": ("Precision", lambda row, doc: _list(_codes(row.precisions))),
  "library": ("Library", lambda row, doc: _listed(row.libraries)),
  "runtime": ("Runtime", lambda row, doc: [_text(row.runtime)]),
  "returns": ("Returns", lambda row, doc: _class_ref(doc, row.model)),
  "batch": ("Batch size", _batch_cell),
  "segment": (
    "Segment",
    lambda row, doc: _per_variant(row, lambda cls: _segment(row, cls)),
  ),
  "embeddings": (
    "Embeddings",
    lambda row, doc: _per_variant(row, lambda cls: _yes(cls.supports_encoding())),
  ),
  "sigmoid": (
    "Sigmoid in model",
    lambda row, doc: _per_variant(row, lambda cls: _yes(cls.applies_sigmoid())),
  ),
  "devices": ("Devices", _devices_cell),
  "arguments": ("Extra arguments", lambda row, doc: _listed(row.arguments)),
  "limits": (
    "Limits",
    lambda row, doc: _items_per_variant(row, lambda cls: _limits(row, cls), "; "),
  ),
}
_MATRIX_DEFAULT = [
  "model-type",
  "version",
  "backend",
  "precisions",
  "runtime",
  "limits",
]


class SupportMatrix(_FactDirective):
  """``bn-support-matrix``: every combination the loaders accept."""

  option_spec: ClassVar[_OptionSpec] = {
    "kind": lambda arg: directives.choice(arg, ("official", "custom", "perch", "all")),
    "model-type": directives.unchanged,
    "version": directives.unchanged,
    "backend": directives.unchanged,
    "columns": directives.unchanged,
    "caption": directives.unchanged,
  }

  def build(self) -> list[nodes.Node]:
    kind = self.options.get("kind", "official")
    columns = (
      self.chosen("columns", _MATRIX_COLUMNS)
      or (["function"] if kind == "all" else []) + _MATRIX_DEFAULT
    )
    every = _rows(kind)
    if {"segment", "limits"} & set(columns):
      for row in every:
        _check_segment(row)
    rows = every
    for option in ("model-type", "version", "backend"):
      attribute = option.replace("-", "_")
      known = dict.fromkeys(getattr(row, attribute) for row in every)
      if wanted := self.chosen(option, known):
        rows = [row for row in rows if getattr(row, attribute) in wanted]
    if not rows:
      raise _FactError("no combination matches the filters")
    self.depend(
      _module("birdnet.model_loader"),
      _module("birdnet.globals"),
      *{_configs(row) for row in rows},
    )
    self.depend(*(cls for row in rows for _, cls in row.variants))
    self.depend(*(row.model for row in rows))
    doc = self.env.docname
    head = [[_text(_MATRIX_COLUMNS[name][0])] for name in columns]
    body = [[_MATRIX_COLUMNS[name][1](row, doc) for name in columns] for row in rows]
    classes = ["bn-support-matrix"]
    # A view of a few columns is as wide as its content; a single row is read as one.
    if len(columns) <= 3:
      classes.append("bn-fit")
    if len(rows) == 1:
      classes.append("bn-stack")
    return [_table(head, body, title=self.caption(), classes=classes)]


# Model facts and parameter defaults


def _model_classes() -> list[type]:
  base = _get(_module("birdnet.core.base"), "ModelBase")
  found = []
  for name in birdnet.__all__:
    obj = getattr(birdnet, name, None)
    if isinstance(obj, type) and issubclass(obj, base):
      found.append(obj)
  if not found:
    raise _FactError("birdnet.__all__ names no model class")
  return found


def _chosen_classes(names: list[str], default: list[type]) -> list[type]:
  if not names:
    return default
  public = {cls.__name__: cls for cls in _model_classes()}
  if unknown := [name for name in names if name not in public]:
    raise _FactError(
      f"{', '.join(unknown)}: not a public model class; known: {', '.join(public)}"
    )
  return [public[name] for name in names]


_FACTS: dict[str, tuple[str, str, Callable[[float], str]]] = {
  "version": ("Version", "get_version", str),
  "classes": ("Classes", "get_n_classes", _number),
  "sample-rate": ("Sample rate", "get_sample_rate", _hertz),
  "segment": ("Segment length", "get_segment_size_s", _seconds),
  "segment-samples": ("Samples per segment", "get_segment_size_samples", _number),
  "embeddings": ("Embedding size", "get_embeddings_dim", _number),
  "fmin": ("Lowest bandpass frequency", "get_sig_fmin", _hertz),
  "fmax": ("Highest bandpass frequency", "get_sig_fmax", _hertz),
}


class ModelFacts(_FactDirective):
  """``bn-model-facts``: what each model class states about itself."""

  option_spec: ClassVar[_OptionSpec] = {
    "models": directives.unchanged,
    "rows": directives.unchanged,
    "caption": directives.unchanged,
  }

  def build(self) -> list[nodes.Node]:
    models = _chosen_classes(_split(self.options.get("models")), _model_classes())
    keys = self.chosen("rows", _FACTS) or [
      key
      for key, (_, method, _) in _FACTS.items()
      if any(hasattr(model, method) for model in models)
    ]
    if not keys:
      methods = ", ".join(f"{method}()" for _, method, _ in _FACTS.values())
      raise _FactError(f"none of the classes has any of {methods}")
    self.depend(*models)
    doc = self.env.docname
    head = [[], *(_class_ref(doc, model) for model in models)]
    body = []
    for key in keys:
      label, method, shown = _FACTS[key]
      if not any(hasattr(model, method) for model in models):
        raise _FactError(f"none of the classes has a method {method}()")
      cells = [
        [_text(shown(getattr(model, method)()) if hasattr(model, method) else _DASH)]
        for model in models
      ]
      body.append([[_text(label)], *cells])
    return [_table(head, body, stub=True, title=self.caption())]


def _parameters(cls: type, method: str) -> dict[str, inspect.Parameter] | None:
  if not hasattr(cls, method):
    return None
  parameters = list(inspect.signature(getattr(cls, method)).parameters.values())
  variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
  return {
    p.name: p
    for index, p in enumerate(parameters)
    if p.kind not in variadic and not (index == 0 and p.name in ("self", "cls"))
  }


def _default(parameters: dict[str, inspect.Parameter] | None, name: str) -> str | None:
  """The default as code, "" for a required parameter, None for a missing one."""
  parameter = (parameters or {}).get(name)
  if parameter is None:
    return None
  if parameter.default is inspect.Parameter.empty:
    return ""
  return repr(parameter.default)


def _default_cell(default: str | None) -> Inline:
  if default is None:
    return [_text(_DASH)]
  return [_code(default)] if default else [_text("required")]


class ParameterDefaults(_FactDirective):
  """``bn-parameter-defaults``: the defaults of methods, one column per class."""

  option_spec: ClassVar[_OptionSpec] = {
    "methods": directives.unchanged,
    "classes": directives.unchanged,
    "parameters": directives.unchanged,
    "differing": directives.flag,
    "caption": directives.unchanged,
  }

  def build(self) -> list[nodes.Node]:
    methods = _split(self.options.get("methods")) or ["predict"]
    having = [c for c in _model_classes() if any(hasattr(c, m) for m in methods)]
    classes = _chosen_classes(_split(self.options.get("classes")), having)
    wanted = _split(self.options.get("parameters"))
    lead = len(methods) > 1
    body = []
    seen: set[str] = set()
    for method in methods:
      signatures = {cls: _parameters(cls, method) for cls in classes}
      if not any(signatures.values()):
        raise _FactError(f"none of the classes has a method {method}()")
      names = list(dict.fromkeys(n for s in signatures.values() if s for n in s))
      seen.update(names)
      for name in [n for n in wanted if n in names] if wanted else names:
        defaults = [_default(signatures[cls], name) for cls in classes]
        if not wanted and not any(defaults):
          continue
        if "differing" in self.options and len(set(defaults)) == 1:
          continue
        cells = [_default_cell(default) for default in defaults]
        # May wrap after "_" where the classes' columns leave too little room.
        row = [[nodes.literal(name, name, classes=["bn-break"])], *cells]
        body.append([[_code(f"{method}()")], *row] if lead else row)
    if unknown := [name for name in wanted if name not in seen]:
      raise _FactError(f"no class has a parameter {', '.join(unknown)}")
    if not body:
      raise _FactError("no parameter is left to show")
    self.depend(*classes)
    doc = self.env.docname
    head = [[_text("Parameter")], *(_class_ref(doc, cls) for cls in classes)]
    if lead:
      head.insert(0, [_text("Method")])
    # A table of names and one column of values is as wide as its content.
    fit = ["bn-fit"] if len(head) == 2 else []
    return [_table(head, body, title=self.caption(), classes=fit)]


# Languages, audio formats, worker costs


class Languages(_FactDirective):
  """``bn-languages``: the label languages of each model version."""

  option_spec: ClassVar[_OptionSpec] = {
    "versions": directives.unchanged,
    "caption": directives.unchanged,
  }

  def build(self) -> list[nodes.Node]:
    constants = _module("birdnet.globals")
    pattern = re.compile(r"VALID_MODEL_LANGUAGES_V(\d+)_(\d+)")
    lists = {
      f"{match[1]}.{match[2]}": list(value)
      for name, value in vars(constants).items()
      if (match := pattern.fullmatch(name))
    }
    if not lists:
      raise _FactError("birdnet.globals has no VALID_MODEL_LANGUAGES_V<x>_<y> list")
    versions = self.chosen("versions", lists) or list(lists)
    codes = sorted({code for version in versions for code in lists[version]})
    if unknown := [code for code in codes if code not in _LANGUAGE_NAMES]:
      self.warn(f"no language name for {', '.join(unknown)}: add it to _LANGUAGE_NAMES")
    self.depend(constants)
    head = [[_text("Code")], [_text("Language")], *([_text(v)] for v in versions)]
    body = [
      [
        [_code(code)],
        [_text(_LANGUAGE_NAMES.get(code, _DASH))],
        *([_text("✓" if code in lists[v] else _DASH)] for v in versions),
      ]
      for code in codes
    ]
    return [_table(head, body, title=self.caption())]


class AudioFormats(_FactDirective):
  """``bn-audio-formats``: the file suffixes birdnet reads, as an inline list."""

  def build(self) -> list[nodes.Node]:
    module = _module("birdnet.utils.audio_files")
    formats = _get(module, "SF_FORMATS")
    if not isinstance(formats, set | frozenset | list | tuple) or not formats:
      raise _FactError("birdnet.utils.audio_files.SF_FORMATS is not a non-empty set")
    self.depend(module)
    suffixes = sorted({str(suffix).lower() for suffix in formats})
    return [nodes.paragraph("", "", *_codes(suffixes))]


class WorkerCosts(_FactDirective):
  """``bn-worker-costs``: the memory one inference worker is planned with."""

  option_spec: ClassVar[_OptionSpec] = {"caption": directives.unchanged}

  def build(self) -> list[nodes.Node]:
    memory = _module("birdnet.acoustic.inference.memory")
    library_arg = _get(_module("birdnet.core.backends"), "TF_BACKEND_LIB_ARG")
    cost_key = _get(memory, "cost_key")
    # The backends and libraries each cost applies to, as memory.cost_key decides.
    served: dict[str, list[tuple[str, str | None]]] = {}
    for row in _rows("all"):
      if not row.acoustic:
        continue
      for _, cls in row.variants:
        for library in row.libraries or [None]:
          kwargs = {} if library is None else {library_arg: library}
          pairs = served.setdefault(cost_key(cls, kwargs), [])
          if (row.backend, library) not in pairs:
            pairs.append((row.backend, library))
    body = []
    for table, where in (
      ("_WORKER_COSTS", None),
      ("_MAC_GPU_WORKER_COSTS", " on a Mac's GPU"),
    ):
      for key, cost in _mapping(memory, table).items():
        for backend, library in served.get(key, []):
          cell: Inline = [_code(backend)]
          if library is not None:
            cell += [_text(" with "), _code(library)]
          if where:
            cell.append(_text(where))
          base = _size(_get(cost, "runtime_bytes"), "MiB")
          segment = _size(_get(cost, "per_segment_bytes"), "MiB")
          factor = f"{_get(cost, 'model_factor'):g}"
          body.append([cell, [_text(base)], [_text(factor)], [_text(segment)]])
    if not body:
      raise _FactError("no backend of the support matrix has a worker cost")
    self.depend(memory)
    labels = ("Backend", "Base", "Model size factor", "Per segment")
    return [_table([[_text(label)] for label in labels], body, title=self.caption())]


# Runtime wheels


def _find_pyproject(*starts: Path) -> tuple[Path, dict]:
  for start in starts:
    for folder in [start, *start.parents]:
      path = folder / "pyproject.toml"
      if not path.is_file():
        continue
      data = tomllib.loads(path.read_text(encoding="utf-8"))
      if data.get("project", {}).get("name") == "birdnet":
        return path, data
  raise _FactError("found no pyproject.toml of birdnet above the docs or the package")


def _marker_environment(sys_platform: str, machine: str, minor: int) -> dict[str, str]:
  system, os_name = _SYSTEMS[sys_platform]
  version = f"3.{minor}"
  # Every key, so nothing falls back to the machine that builds the docs.
  return {
    "implementation_name": "cpython",
    "implementation_version": f"{version}.0",
    "os_name": os_name,
    "platform_machine": machine,
    "platform_python_implementation": "CPython",
    "platform_release": "",
    "platform_system": system,
    "platform_version": "",
    "python_full_version": f"{version}.0",
    "python_version": version,
    "sys_platform": sys_platform,
    "extra": "",
  }


def _specifier(specifier: SpecifierSet) -> str:
  ordered = sorted(
    specifier, key=lambda s: (_OPERATOR_ORDER.get(s.operator, 9), s.version)
  )
  return ",".join(str(s) for s in ordered)


def _python_minors(project: dict) -> list[int]:
  pattern = re.compile(r"Programming Language :: Python :: 3\.(\d+)")
  classifiers = project.get("classifiers", [])
  found = {int(match[1]) for c in classifiers if (match := pattern.fullmatch(c))}
  if not found:
    raise _FactError("pyproject.toml lists no 'Programming Language :: Python :: 3.N'")
  return sorted(found)


def _requirements(project: dict, extra: str | None, package: str) -> list[Requirement]:
  if extra is None:
    lines = project.get("dependencies", [])
  elif extra in project.get("optional-dependencies", {}):
    lines = project["optional-dependencies"][extra]
  else:
    raise _FactError(f"pyproject.toml has no extra [{extra}]")
  return [r for r in map(Requirement, lines) if canonicalize_name(r.name) == package]


def _requested(
  requirements: list[Requirement], minors: list[int], wheels: dict | None
) -> list[dict[int, str]]:
  """Per platform, each Python minor the install asks for, with the specifier."""
  unmarked = all(r.marker is None for r in requirements)
  found: list[dict[int, str]] = []
  for _, sys_platform, machine, wheel_platform in _PLATFORMS:
    cells: dict[int, str] = {}
    for minor in minors:
      if unmarked:
        # A requirement without a marker asks everywhere; the wheels decide.
        if wheels is None or wheel_platform not in wheels:
          raise _FactError(f"_WHEEL_MINORS has no {wheel_platform!r} row")
        if minor in wheels[wheel_platform]:
          cells[minor] = ""
        continue
      environment = _marker_environment(sys_platform, machine, minor)
      specs = [
        _specifier(r.specifier)
        for r in requirements
        if r.marker is None or r.marker.evaluate(environment)
      ]
      if specs:
        cells[minor] = "; ".join(specs)
    found.append(cells)
  return found


def _python_ranges(cells: dict[int, str], usual: str) -> Inline:
  runs: list[tuple[list[int], str]] = []
  for minor in sorted(cells):
    if runs and runs[-1][0][-1] == minor - 1 and runs[-1][1] == cells[minor]:
      runs[-1][0].append(minor)
    else:
      runs.append(([minor], cells[minor]))
  if not runs:
    return [_text(_DASH)]
  parts = []
  for minors, spec in runs:
    first, last = minors[0], minors[-1]
    shown = f"3.{first}" if first == last else f"3.{first} to 3.{last}"
    part: Inline = [_nowrap(_text(shown))]
    if spec and spec != usual:
      part += [_text(" "), _nowrap(_text("("), _code(spec), _text(")"))]
    parts.append(part)
  return _joined(parts)


class RuntimeWheels(_FactDirective):
  """``bn-runtime-wheels``: the Python versions each install requests a runtime for."""

  def build(self) -> list[nodes.Node]:
    package_dir = Path(birdnet.__file__).resolve().parent
    path, pyproject = _find_pyproject(Path(self.env.srcdir), package_dir)
    project = pyproject.get("project", {})
    minors = _python_minors(project)
    ml = _module("birdnet.model_loader")
    wheel_minors = _mapping(ml, "_WHEEL_MINORS")
    body = []
    unmarked = []
    for runtime, package, extra, requirement_extra in _WHEEL_ROWS:
      requirements = [
        r
        for r in _requirements(project, extra, package)
        if requirement_extra is None or requirement_extra in r.extras
      ]
      if not requirements:
        where = "the base install" if extra is None else f"[{extra}]"
        raise _FactError(f"pyproject.toml does not request {package} in {where}")
      if all(r.marker is None for r in requirements):
        unmarked.append((extra, package))
      found = _requested(requirements, minors, wheel_minors.get(package))
      counts = Counter(spec for cells in found for spec in cells.values())
      usual = counts.most_common(1)[0][0] if counts else ""
      install = _text("base install") if extra is None else _code(f"birdnet[{extra}]")
      # Below the name: a column of its own leaves no room for the ranges at 1440 px.
      line = nodes.inline("", "", install, classes=["bn-line"])
      ranges = [_python_ranges(cells, usual) for cells in found]
      body.append([[_text(runtime), _text(" "), line], *ranges])
    self.env.note_dependency(str(path))
    self.depend(ml)
    head = [[_text("Runtime and install")], *([_text(p[0])] for p in _PLATFORMS)]
    title: Inline = [
      _text(
        "The Python versions for which each install requests the runtime, from the "
        "dependency markers of this release: what pip is asked for, not what it "
        "resolves."
      )
    ]
    for extra, package in unmarked:
      title += [
        _text(" "),
        _code(f"birdnet[{extra}]"),
        _text(
          f" sets no marker; its row shows the Python versions with {package} "
          "wheels, as this release records them."
        ),
      ]
    return [_table(head, body, title=title)]


# Download hosts


def _url_literals(tree: ast.AST) -> Iterator[tuple[int, str, bool]]:
  """URL strings outside docstrings and raises, and whether the host is literal."""
  # A whole string or an f-string's head; prose that quotes a URL, as an error
  # message does, is neither.
  skipped: set[int] = set()
  scopes = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
  for node in ast.walk(tree):
    body = getattr(node, "body", None)
    if (
      isinstance(node, scopes)
      and body
      and isinstance(body[0], ast.Expr)
      and isinstance(body[0].value, ast.Constant)
    ):
      skipped.add(id(body[0].value))
    if isinstance(node, ast.Raise):
      skipped.update(id(inner) for inner in ast.walk(node))
    if isinstance(node, ast.JoinedStr):
      skipped.update(id(part) for part in node.values)
  for node in ast.walk(tree):
    if id(node) in skipped:
      continue
    if isinstance(node, ast.JoinedStr) and node.values:
      head = node.values[0]
      if isinstance(head, ast.Constant) and str(head.value).startswith("https://"):
        yield head.lineno, head.value, bool(_LITERAL_HOST.match(head.value))
    elif isinstance(node, ast.Constant) and _URL.fullmatch(str(node.value)):
      yield node.lineno, node.value, True


def _download_hosts(root: Path) -> tuple[dict[str, list[str]], list[Path]]:
  """Each host with the places that name it, and the files read."""
  hosts: dict[str, list[str]] = {}
  files = sorted(root.rglob("*.py"))
  for path in files:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for lineno, url, literal in _url_literals(tree):
      host = urlsplit(url).hostname
      if not literal or host is None:
        raise _FactError(f"{path}:{lineno}: the host of {url!r}... is not a literal")
      hosts.setdefault(host, []).append(f"{path.relative_to(root)}:{lineno}")
  return hosts, files


class DownloadHosts(_FactDirective):
  """``bn-download-hosts``: the hosts the code downloads from."""

  def build(self) -> list[nodes.Node]:
    root = Path(birdnet.__file__).resolve().parent
    hosts, files = _download_hosts(root)
    if not hosts:
      raise _FactError(f"found no https:// literal in {root}")
    for path in files:
      self.env.note_dependency(str(path))
    items = nodes.bullet_list()
    for host in sorted(hosts):
      items += nodes.list_item("", nodes.paragraph("", "", _code(host)))
    return [items]


# The bn-const role


def _resolve(expression: str) -> tuple[object, ModuleType]:
  """The value of a dotted path with subscripts, and the module that holds it."""
  try:
    node = ast.parse(expression, mode="eval").body
  except SyntaxError:
    raise _FactError(f"{expression!r} is not a dotted path") from None
  steps: list[tuple[str, object]] = []
  while not isinstance(node, ast.Name):
    if isinstance(node, ast.Attribute):
      steps.append(("attribute", node.attr))
      node = node.value
    elif isinstance(node, ast.Subscript):
      try:
        steps.append(("item", ast.literal_eval(node.slice)))
      except ValueError:
        raise _FactError(f"{expression!r}: a subscript must be a literal") from None
      node = node.value
    else:
      raise _FactError(f"{expression!r} is not a dotted path with subscripts")
  if node.id not in _CONST_ROOTS:
    raise _FactError(f"{expression!r} is outside {' and '.join(_CONST_ROOTS)}")
  value: object = _module(node.id)
  module = value
  for kind, key in reversed(steps):
    if kind == "item":
      try:
        value = value[key]
      except (KeyError, IndexError, TypeError):
        raise _FactError(f"{expression!r}: no item {key!r}") from None
    elif isinstance(value, ModuleType) and not hasattr(value, str(key)):
      try:
        value = importlib.import_module(f"{value.__name__}.{key}")
      except ModuleNotFoundError:
        raise _FactError(f"{value.__name__}.{key} does not exist") from None
    else:
      value = _get(value, str(key))
    if isinstance(value, ModuleType):
      # A module birdnet imports would show the build machine's values.
      if value.__name__.partition(".")[0] not in _CONST_ROOTS:
        raise _FactError(f"{expression!r} leaves birdnet through {value.__name__}")
      module = value
  if isinstance(value, ModuleType) or callable(value):
    raise _FactError(f"{expression!r} names a module, class or function, not a value")
  return value, module


def _printable(text: str) -> str:
  if _ADDRESS.search(text):
    raise _FactError(f"{text!r} is an object without a printable value")
  return text


def _formatted(value: object, form: str) -> Inline:
  if not form:
    return [_text(_printable(str(value)))]
  if form == "code":
    return [_code(_printable(repr(value)))]
  if form == "name":
    # A name the code uses (a column, a key), shown as the prose writes it.
    if not isinstance(value, str):
      raise _FactError(f"{value!r} is not a string; a value takes the format code")
    return [_code(value)]
  if form == "list":
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
      raise _FactError(f"{value!r} is not a collection")
    items = [str(item) for item in value]
    return _codes(sorted(items) if isinstance(value, set | frozenset) else items)
  if form not in ("int", "duration", *_BYTE_UNITS):
    raise _FactError(f"unknown format {form!r}; known: {', '.join(_CONST_FORMATS)}")
  if not isinstance(value, numbers.Real) or isinstance(value, bool):
    raise _FactError(f"{value!r} is not a number")
  if form == "int":
    if value != int(value):
      raise _FactError(f"{value!r} is not a whole number")
    return [_text(f"{int(value):,}")]
  if form == "duration":
    return [_text(_duration(value))]
  return [_text(_size(float(value), form))]


class Const(SphinxRole):
  """``:bn-const:`path | format```: one value from the code, inline."""

  def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
    expression, _, form = self.text.partition("|")
    try:
      value, module = _resolve(expression.strip())
      rendered = _formatted(value, form.strip())
    except Exception as err:
      message = (
        str(err) if isinstance(err, _FactError) else f"{type(err).__name__}: {err}"
      )
      logger.warning(
        "bn-const: %s",
        message,
        location=self.get_location(),
        type="bn_facts",
        subtype="bn-const",
      )
      return [], []
    for path in _source_files(module):
      self.env.note_dependency(path)
    return rendered, []


def setup(app: Sphinx) -> dict[str, bool]:
  app.add_directive("bn-support-matrix", SupportMatrix)
  app.add_directive("bn-model-facts", ModelFacts)
  app.add_directive("bn-parameter-defaults", ParameterDefaults)
  app.add_directive("bn-languages", Languages)
  app.add_directive("bn-audio-formats", AudioFormats)
  app.add_directive("bn-worker-costs", WorkerCosts)
  app.add_directive("bn-runtime-wheels", RuntimeWheels)
  app.add_directive("bn-download-hosts", DownloadHosts)
  app.add_role("bn-const", Const())
  return {"parallel_read_safe": True, "parallel_write_safe": True}
