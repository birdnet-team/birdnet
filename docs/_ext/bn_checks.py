"""Roles for quoted messages, and build checks that tie the pages to the code.

``:errmsg:`` is checked against the strings of the source, ``next`` in a version note
follows CHANGELOG.md, and every build checks the environment variables, the coverage
of ``birdnet.__all__`` and the relative links of the written HTML pages.
"""

import ast
import difflib
import html
import inspect
import os
import re
import typing
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.domains.changeset import versionlabels
from sphinx.environment import BuildEnvironment
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective, SphinxRole

import birdnet

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
SOURCES = (REPO / "src" / "birdnet", REPO / "src" / "birdnet_benchmark")
CHANGELOG = REPO / "CHANGELOG.md"
ENV_PAGE = "reference/environment"

_ELLIPSIS = "\u2026"
# Stands for a formatted value of an f-string; removed from the literal text.
_HOLE = "\ue000"
_ENV_VAR = re.compile(r"BIRDNET_[A-Z0-9_]+")
_UNRELEASED = re.compile(r"^## \[Unreleased\].*?\n(.*?)(?=^## |\Z)", re.M | re.S | re.I)
_ENTRY = re.compile(r"^\s*[-*+]\s+\S", re.M)
_NEWEST = re.compile(r"^## \[(\d[^\]]*)\]", re.M)
_DEV_LABELS = {
  "versionadded": "Added in the development version",
  "versionchanged": "Changed in the development version",
  "deprecated": "Deprecated in the development version",
  "versionremoved": "Removed in the development version",
}
_KINDS = {
  "functions": "Functions",
  "classes": "Classes",
  "aliases": "Type aliases",
  "constants": "Constants",
}
# Quoted values only: an unquoted pattern would also match prose ("set href=x"),
# whose quotes Sphinx curls or escapes.
_ATTR = re.compile(
  r"""\s(xlink:href|href|src|id)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I
)
_EXTERNAL = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)

_Page = tuple[list[str], set[str]]


def _store(env: BuildEnvironment, kind: str) -> dict[str, list[Any]]:
  """Records of one kind per document, kept in the pickled environment."""
  return vars(env).setdefault("bn_checks", {}).setdefault(kind, {})


def _record(env: BuildEnvironment, kind: str, item: object) -> None:
  _store(env, kind).setdefault(env.docname, []).append(item)


def _purge(app: Sphinx, env: BuildEnvironment, docname: str) -> None:
  for records in vars(env).get("bn_checks", {}).values():
    records.pop(docname, None)


def _merge(
  app: Sphinx, env: BuildEnvironment, docnames: set[str], other: BuildEnvironment
) -> None:
  for kind, records in vars(other).get("bn_checks", {}).items():
    _store(env, kind).update({d: records[d] for d in docnames if d in records})


def _warn(message: str, *args: object, subtype: str, location: object = None) -> None:
  logger.warning(
    "bn_checks: " + message, *args, location=location, type="bn_checks", subtype=subtype
  )


# Quoted messages


class _Quote(SphinxRole):
  """A message in code font; a checked one is recorded for the check after reading."""

  def __init__(self, kind: str, checked: bool) -> None:
    self.kind = kind
    self.checked = checked

  def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
    if self.checked:
      _record(self.env, "errmsg", (self.get_location(), self.text))
    return [nodes.literal(self.rawtext, self.text, classes=[f"bn-{self.kind}"])], []


def _is_str(node: ast.AST) -> bool:
  if isinstance(node, ast.BinOp):
    return isinstance(node.op, ast.Add) and _is_str(node.left) and _is_str(node.right)
  if isinstance(node, ast.Constant):
    return isinstance(node.value, str)
  return isinstance(node, ast.JoinedStr)


def _text(node: ast.AST) -> str:
  if isinstance(node, ast.BinOp):
    return _text(node.left) + _text(node.right)
  if isinstance(node, ast.JoinedStr):
    parts = node.values
    return "".join(_text(v) if isinstance(v, ast.Constant) else _HOLE for v in parts)
  return str(getattr(node, "value", "")).replace(_HOLE, "")


class _Strings(ast.NodeVisitor):
  def __init__(self, path: Path) -> None:
    self.path = path
    self.found: dict[str, str] = {}

  def visit(self, node: ast.AST) -> None:
    # A string statement is a docstring, never a message.
    if isinstance(node, ast.Expr) and _is_str(node.value):
      return
    if not _is_str(node):
      self.generic_visit(node)
      return
    text = " ".join(_text(node).split())
    self.found.setdefault(text, f"{self.path}:{getattr(node, 'lineno', 0)}")


def collect_strings(root: Path) -> dict[str, str]:
  """The strings of the code under ``root``, each with the place it first occurs.

  Every string constant, f-string (each formatted value a hole) and ``+`` of two
  strings, with whitespace runs as one space; docstrings are left out. Raises
  ``OSError`` for a missing root or a file that cannot be read, ``SyntaxError`` for
  one that does not parse.
  """
  if not root.is_dir():
    raise FileNotFoundError(root)
  found: dict[str, str] = {}
  for path in sorted(root.rglob("*.py")):
    visitor = _Strings(path.relative_to(REPO) if path.is_relative_to(REPO) else path)
    visitor.visit(ast.parse(path.read_bytes(), str(path)))
    for text, where in visitor.found.items():
      found.setdefault(text, where)
  return found


def quote_pattern(quote: str) -> re.Pattern[str] | None:
  """What a quote matches in the strings, one per line; None without fixed text."""
  parts = " ".join(quote.replace(_HOLE, "").split()).split(_ELLIPSIS)
  # A quote may start and end anywhere in a string, so outer ellipses add nothing.
  while parts and not parts[0].strip():
    parts.pop(0)
  while parts and not parts[-1].strip():
    parts.pop()
  if not parts:
    return None
  return re.compile("[^\n]*?".join(re.escape(part) for part in parts))


def _source_strings(
  user: str, roots: tuple[Path, ...], location: object
) -> dict[str, str] | None:
  found: dict[str, str] = {}
  for root in roots:
    try:
      strings = collect_strings(root)
    except SyntaxError as error:
      problem = f"{error.filename} does not parse: {error.msg}"
    except OSError as error:
      problem = (
        f"cannot read {error.filename}: {error.strerror}"
        if root.is_dir()
        else f"there is no folder {root}"
      )
    else:
      for text, where in strings.items():
        found.setdefault(text, where)
      continue
    _warn("cannot check %s: %s", user, problem, subtype="source", location=location)
    return None
  return found


def _check_quotes(quotes: list[tuple[str, str]], strings: dict[str, str]) -> None:
  lines = "\n".join(strings)
  shown = {text.replace(_HOLE, _ELLIPSIS): where for text, where in strings.items()}
  for location, quote in quotes:
    pattern = quote_pattern(quote)
    if pattern is None:
      _warn(
        ":errmsg:`%s` has no fixed text to check",
        quote,
        subtype="errmsg",
        location=location,
      )
    elif not pattern.search(lines):
      close = difflib.get_close_matches(" ".join(quote.split()), shown, 1, 0.6)
      hint = f"; closest: {close[0]!r} ({shown[close[0]]})" if close else ""
      _warn(
        ":errmsg:`%s` is in no string of the source: copy the message and write %s"
        " for each part the code fills in%s",
        quote,
        _ELLIPSIS,
        hint,
        subtype="errmsg",
        location=location,
      )


# Version notes


def unreleased_entries(changelog: Path) -> int | None:
  """The number of list items under ``## [Unreleased]``; None without the file."""
  try:
    text = changelog.read_text(encoding="utf-8")
  except FileNotFoundError:
    return None
  section = _UNRELEASED.search(text)
  return len(_ENTRY.findall(section.group(1))) if section else 0


def _release(app: Sphinx) -> str:
  """``release``, or the newest version of CHANGELOG.md where it is no number."""
  # The docs workflow builds main with release=dev, a release commit included.
  if re.match(r"\d", app.config.release):
    return app.config.release
  try:
    newest = _NEWEST.search(CHANGELOG.read_text(encoding="utf-8"))
  except OSError:
    newest = None
  return newest.group(1) if newest else app.config.release


def _mark_next(app: Sphinx, doctree: nodes.document) -> None:
  env = app.env
  notes = [
    n for n in doctree.findall(addnodes.versionmodified) if n.get("version") == "next"
  ]
  if not notes:
    return
  if CHANGELOG.is_file():
    env.note_dependency(CHANGELOG)
  release = _release(app) if unreleased_entries(CHANGELOG) == 0 else None
  for note in notes:
    source = note.source or str(env.doc2path(env.docname))
    _record(env, "next", source.partition(":docstring of ")[0])
    old = versionlabels[note["type"]] % "next"
    if release:
      new = versionlabels[note["type"]] % release
      note["version"] = release
    else:
      new = _DEV_LABELS[note["type"]]
    for label in note.findall(nodes.inline):
      text = label.astext()
      if "versionmodified" in label["classes"] and text.startswith(old):
        label.replace(label[0], nodes.Text(new + text[len(old) :]))
        break


def _check_next(app: Sphinx, env: BuildEnvironment) -> None:
  files = {Path(f) for per_doc in _store(env, "next").values() for f in per_doc}
  if not files:
    return
  shown = ", ".join(
    sorted(str(f.relative_to(REPO) if f.is_relative_to(REPO) else f) for f in files)
  )
  entries = unreleased_entries(CHANGELOG)
  if entries is None:
    _warn(
      "version notes say 'next', but there is no %s to tell the development version"
      " from a release: %s",
      CHANGELOG,
      shown,
      subtype="next",
    )
  elif entries == 0:
    release = _release(app)
    _warn(
      "%s has no entries under [Unreleased], so this build is release %s: replace"
      " 'next' with %s in the version notes of %s",
      CHANGELOG.name,
      release,
      release,
      shown,
      subtype="next",
    )


# Public API


def _kind(obj: object) -> str:
  if inspect.isclass(obj):
    return "classes"
  if inspect.isroutine(obj):
    return "functions"
  alias = getattr(typing, "TypeAliasType", ())
  if typing.get_origin(obj) is not None or isinstance(obj, alias):
    return "aliases"
  return "constants"


def first_sentence(obj: object) -> str:
  """The first sentence of the docstring of a function or class, or ``""``."""
  if inspect.isclass(obj):
    doc = vars(obj).get("__doc__")
  elif inspect.isroutine(obj):
    doc = obj.__doc__
  else:
    return ""
  # A dataclass without a docstring gets its signature as one.
  if not isinstance(doc, str) or doc.startswith(f"{obj.__name__}("):
    return ""
  paragraph = " ".join(inspect.cleandoc(doc).split("\n\n", 1)[0].split())
  sentence = re.match(r"(.*?[.!?])(?:\s+(?=[A-Z])|$)", paragraph)
  return sentence.group(1) if sentence else paragraph


def _note_api(env: BuildEnvironment, doctree: nodes.document) -> None:
  public = {f"birdnet.{name}" for name in birdnet.__all__}
  for desc in doctree.findall(addnodes.desc):
    if desc.get("domain") != "py" or desc.get("no-index"):
      continue
    for signature in desc.children:
      if isinstance(signature, addnodes.desc_signature):
        module, name = signature.get("module"), signature.get("fullname", "")
        name = f"{module}.{name}" if module else name
        if name in public:
          _record(env, "api", name)


def _row(*cells: list[nodes.Node]) -> nodes.row:
  row = nodes.row()
  for cell in cells:
    row += nodes.entry("", *([nodes.paragraph("", "", *cell)] if cell else []))
  return row


class _ApiIndex(SphinxDirective):
  """The names of ``birdnet.__all__`` by kind; using it turns the coverage check on."""

  option_spec: ClassVar[dict[str, Any]] = {"kinds": directives.unchanged}

  def run(self) -> list[nodes.Node]:
    _record(self.env, "api_index", self.get_location())
    kinds = self.options.get("kinds", ",".join(_KINDS)).split(",")
    kinds = [kind.strip() for kind in kinds if kind.strip()]
    if unknown := [kind for kind in kinds if kind not in _KINDS]:
      _warn(
        "bn-api-index: unknown kind %s; the kinds are %s",
        ", ".join(map(repr, unknown)),
        ", ".join(_KINDS),
        subtype="api",
        location=self.get_location(),
      )
      return []
    groups: dict[str, list[str]] = {kind: [] for kind in _KINDS}
    for name in sorted(birdnet.__all__, key=str.lower):
      if hasattr(birdnet, name):
        groups[_kind(getattr(birdnet, name))].append(name)
      else:
        _warn(
          "bn-api-index: birdnet.__all__ names %r, which birdnet does not define",
          name,
          subtype="api",
          location=self.get_location(),
        )
    result: list[nodes.Node] = []
    for kind in kinds:
      if groups[kind] and len(kinds) > 1:
        result.append(nodes.rubric("", _KINDS[kind]))
      if groups[kind]:
        result.append(self._group(groups[kind]))
    return result

  def _group(self, names: list[str]) -> nodes.Element:
    summaries = [self._summary(getattr(birdnet, name)) for name in names]
    if not any(summaries):
      # Constants and aliases have no docstrings: a line of names, not an empty column.
      line = nodes.paragraph()
      for index, name in enumerate(names):
        line += [nodes.Text(", ")] if index else []
        line += self._link(name)
      return line
    group = nodes.tgroup(cols=2)
    # On a wide screen 40 % holds the longest public name (30 characters) on one line.
    group += [nodes.colspec(colwidth=40), nodes.colspec(colwidth=60)]
    group += nodes.thead("", _row([nodes.Text("Name")], [nodes.Text("Description")]))
    body = nodes.tbody()
    for name, summary in zip(names, summaries, strict=True):
      body += _row([self._link(name)], summary)
    group += body
    # bn-api-index: the theme puts each name above its description on a phone.
    table = nodes.table("", group, classes=["colwidths-given", "bn-api-index"])
    self.set_source_info(table)
    return table

  def _link(self, name: str) -> addnodes.pending_xref:
    link = addnodes.pending_xref(
      "",
      nodes.literal(name, name, classes=["xref", "py", "py-obj"]),
      refdomain="py",
      reftype="obj",
      reftarget=f"birdnet.{name}",
      refdoc=self.env.docname,
      refexplicit=True,
      bn_api_index=True,
    )
    self.set_source_info(link)
    return link

  def _summary(self, obj: object) -> list[nodes.Node]:
    sentence = first_sentence(obj)
    if not sentence:
      return []
    context = self.env.ref_context
    module = context.get("py:module")
    # The roles of a docstring are relative to its module.
    context["py:module"] = "birdnet"
    try:
      parsed, _messages = self.parse_inline(sentence)
    finally:
      if module is None:
        context.pop("py:module", None)
      else:
        context["py:module"] = module
    return parsed


def _unlinked(
  app: Sphinx,
  env: BuildEnvironment,
  node: addnodes.pending_xref,
  contnode: nodes.Element,
) -> nodes.Element | None:
  # A name without an entry stays plain code; the coverage check reports it.
  return contnode if node.get("bn_api_index") else None


def _check_api(env: BuildEnvironment) -> None:
  indexes = sorted(_store(env, "api_index").items())
  if not indexes:
    return
  where: dict[str, list[str]] = {}
  for docname, names in sorted(_store(env, "api").items()):
    for name in names:
      where.setdefault(name, []).append(docname)
  for name in birdnet.__all__:
    pages = where.get(f"birdnet.{name}", [])
    if not pages:
      _warn(
        "birdnet.%s is in birdnet.__all__, but no page documents it: give it an entry"
        " (autofunction, autoclass, autodata) on its API page",
        name,
        subtype="api",
        location=indexes[0][1][0],
      )
    elif len(pages) > 1:
      _warn(
        "birdnet.%s is documented %d times (%s): add :no-index: to all entries but one",
        name,
        len(pages),
        ", ".join(pages),
        subtype="api",
        location=pages[-1],
      )


# After reading


def _read(app: Sphinx, doctree: nodes.document) -> None:
  env = app.env
  _mark_next(app, doctree)
  _note_api(env, doctree)
  if env.docname == ENV_PAGE:
    texts = doctree.findall(nodes.Text)
    text = " ".join(str(t) for t in texts if not isinstance(t.parent, nodes.comment))
    _store(env, "environment")[ENV_PAGE] = sorted(set(_ENV_VAR.findall(text)))


def _check_environment(env: BuildEnvironment, strings: dict[str, str]) -> None:
  mentioned = set(_store(env, "environment").get(ENV_PAGE, []))
  for name, where in sorted(strings.items()):
    if _ENV_VAR.fullmatch(name) and name not in mentioned:
      _warn(
        "%s does not mention %s, which is a string in %s",
        ENV_PAGE,
        name,
        where,
        subtype="environment",
        location=ENV_PAGE,
      )


def _check(app: Sphinx, env: BuildEnvironment) -> None:
  quotes = [q for _, per_doc in sorted(_store(env, "errmsg").items()) for q in per_doc]
  if quotes:
    strings = _source_strings("the :errmsg: quotes", SOURCES, quotes[0][0])
    if strings is not None:
      _check_quotes(quotes, strings)
  # Quiet until the page names a variable, so that it can be written page by page.
  if _store(env, "environment").get(ENV_PAGE):
    strings = _source_strings("the environment variables", SOURCES[:1], ENV_PAGE)
    if strings is not None:
      _check_environment(env, strings)
  _check_next(app, env)
  _check_api(env)


# After writing


def _parse(path: str, cache: dict[str, _Page | None]) -> _Page | None:
  if path not in cache:
    try:
      text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
      cache[path] = None
    else:
      links, ids = [], set()
      for name, double, single in _ATTR.findall(text):
        value = html.unescape(double or single)
        if name.lower() == "id":
          ids.add(value)
        else:
          links.append(value)
      cache[path] = (list(dict.fromkeys(links)), ids)
  return cache[path]


def _broken(
  link: str, page: str, outdir: str, skip: set[str], cache: dict[str, _Page | None]
) -> str | None:
  link = link.strip()
  if not link or _EXTERNAL.match(link):
    return None
  if link.startswith("/"):
    return "a root-relative link leaves the versioned site: write it relative"
  path, _, fragment = link.partition("#")
  path = unquote(path.partition("?")[0])
  target = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
  if os.path.isdir(target):
    target = os.path.join(target, "index.html")
  if target in skip:
    return None
  shown = os.path.relpath(target, outdir)
  if not os.path.isfile(target):
    return f"{shown} is not in the output"
  fragment = unquote(fragment)
  if fragment and target.endswith(".html"):
    parsed = _parse(target, cache)
    if parsed is None or fragment not in parsed[1]:
      return f"{shown} has no id {fragment!r}"
  return None


def _check_links(app: Sphinx, exception: Exception | None) -> None:
  if exception is not None or app.builder.name not in ("html", "dirhtml"):
    return
  outdir = os.path.normpath(app.outdir)
  builder = app.builder
  skip = {os.path.normpath(builder.get_outfilename(n)) for n in ("genindex", "search")}
  cache: dict[str, _Page | None] = {}
  for docname in sorted(app.env.found_docs):
    page = os.path.normpath(builder.get_outfilename(docname))
    parsed = _parse(page, cache)
    for link in parsed[0] if parsed else []:
      if problem := _broken(link, page, outdir, skip, cache):
        _warn(
          "broken link %r in %s: %s",
          link,
          os.path.relpath(page, outdir),
          problem,
          subtype="links",
          location=docname,
        )


def setup(app: Sphinx) -> dict[str, Any]:
  app.add_role("errmsg", _Quote("errmsg", checked=True))
  app.add_role("extmsg", _Quote("extmsg", checked=False))
  app.add_directive("bn-api-index", _ApiIndex)
  app.connect("doctree-read", _read)
  app.connect("env-purge-doc", _purge)
  app.connect("env-merge-info", _merge)
  app.connect("env-updated", _check)
  app.connect("missing-reference", _unlinked)
  # After bn_redirects, so that a link to one of its forwarding pages finds it.
  app.connect("build-finished", _check_links, priority=900)
  return {"env_version": 1, "parallel_read_safe": True, "parallel_write_safe": True}
