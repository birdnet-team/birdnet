"""Forwarding pages for documents that moved.

``bn_redirects`` maps an old docname to its new page, optionally with an anchor
(``{"setup": "get-started/installation"}``). A key ``old#fragment`` forwards the
visitors who arrive with that fragment; the others follow the entry for ``old``.
"""

import html
import json
import re
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.util import logging

logger = logging.getLogger(__name__)

# The refresh is for clients without JavaScript only, so it cannot compete with the
# script, which is what keeps the fragment.
_STUB = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="canonical" href="{href}">
<noscript><meta http-equiv="refresh" content="0; url={href}"></noscript>
<script>
var hash = location.hash.slice(1), moved = new Map({moved});
try {{ hash = decodeURIComponent(hash); }} catch (e) {{}}
location.replace(moved.get(hash) || {uri} + {keep});
</script>
</head>
<body>
<p>This page has moved to <a href="{href}">{title}</a>.</p>
</body>
</html>
"""
_ID = re.compile(r"""\sid\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)


def _warn(message: str, *args: object) -> None:
  logger.warning("bn_redirects: " + message, *args, type="bn_redirects")


def _js(value: object) -> str:
  return json.dumps(value).replace("<", "\\u003c")


def _ids(path: str) -> set[str]:
  try:
    text = Path(path).read_text(encoding="utf-8")
  except (OSError, UnicodeDecodeError):
    return set()
  return {html.unescape(double or single) for double, single in _ID.findall(text)}


def _target(app: Sphinx, key: str, old: str, target: str) -> tuple[str, str] | None:
  """The URI of ``target`` relative to ``old``, and its page's title."""
  new, _, anchor = target.partition("#")
  if new not in app.env.found_docs:
    _warn("%r forwards to %r, which is not a page", key, target)
    return None
  uri = app.builder.get_relative_uri(old, new)
  if anchor:
    if anchor not in _ids(app.builder.get_outfilename(new)):
      _warn("%r forwards to %r, but %s has no id %r", key, target, new, anchor)
      return None
    uri += f"#{anchor}"
  return uri, app.env.titles[new].astext()


def _write_stubs(app: Sphinx, exception: Exception | None) -> None:
  if exception is not None or app.builder.name not in ("html", "dirhtml"):
    return
  # Pages Sphinx writes itself; a stub would replace them.
  reserved = {"genindex", "search", *app.config.html_additional_pages}
  reserved.update(entry[0] for entry in getattr(app.builder, "domain_indices", ()))
  bare: dict[str, tuple[str, str, bool] | None] = {}
  moved: dict[str, dict[str, str]] = {}
  for key, target in app.config.bn_redirects.items():
    old, hashmark, fragment = key.partition("#")
    if old in reserved:
      _warn("%r would replace the page Sphinx writes for %r", key, old)
    elif old in app.env.found_docs:
      if hashmark:
        _warn("%r: %s is a page, so no stub can forward its fragments", key, old)
    elif hashmark and not fragment:
      _warn("%r has an empty fragment", key)
    elif hashmark:
      fragments = moved.setdefault(old, {})
      if found := _target(app, key, old, target):
        fragments[fragment] = found[0]
    elif found := _target(app, key, old, target):
      bare[old] = (*found, "#" not in target)
    else:
      bare.setdefault(old, None)
  for old in sorted(moved.keys() - bare.keys()):
    _warn("%r has fragment entries, but no entry for visitors without them", old)
  for old, found in bare.items():
    if found is None:
      continue
    uri, title, keep = found
    stub = _STUB.format(
      title=html.escape(title),
      href=html.escape(uri),
      uri=_js(uri),
      keep="location.hash" if keep else '""',
      moved=_js(sorted(moved.get(old, {}).items())),
    )
    path = Path(app.builder.get_outfilename(old))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stub, encoding="utf-8")


def setup(app: Sphinx) -> dict[str, bool]:
  # The stubs are rewritten after every build, so a changed mapping needs no rebuild.
  app.add_config_value("bn_redirects", {}, "", types=dict)
  app.connect("build-finished", _write_stubs)
  return {"parallel_read_safe": True, "parallel_write_safe": True}
