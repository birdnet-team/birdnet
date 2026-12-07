import inspect
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import get_origin

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.transforms import SphinxTransform

import birdnet

_docs = Path(__file__).resolve().parent
sys.path.insert(0, str(_docs / "_ext"))
_pyproject = (_docs.parent / "pyproject.toml").read_text(encoding="utf-8")
_repo = "https://github.com/birdnet-team/birdnet"

project = "birdnet"
copyright = "%Y, BirdNET-Team"
author = "BirdNET-Team"
# The docs workflow overrides both with -D when it builds a release tag.
release = version = tomllib.loads(_pyproject)["project"]["version"]

extensions = [
  "sphinx.ext.autodoc",
  "sphinx.ext.napoleon",
  "sphinx.ext.intersphinx",
  "sphinx.ext.linkcode",
  "sphinx.ext.extlinks",
  "myst_parser",
  "sphinx_design",
  "sphinxarg.ext",
  "bn_nav",
  "bn_markup",
  "bn_api",
  "bn_redirects",
  "bn_facts",
  "bn_checks",
  "bn_units",
  "bn_reftitles",
]

exclude_patterns = [
  "_build",
  "_site",
  "_themes",
  "_ext",
  "_figures",
  "Thumbs.db",
  ".DS_Store",
]
# Quotes and ellipses only: a converted "--" turns option names into dashes.
smartquotes_action = "qe"

autodoc_member_order = "bysource"
# The public classes come from factory functions, so their constructors stay hidden.
autodoc_class_signature = "separated"
autodoc_default_options = {"exclude-members": "__init__, __new__"}
autodoc_typehints = "description"
autodoc_typehints_description_target = "all"
# Shown by name and linked; works only for annotations in modules with
# `from __future__ import annotations`, where Sphinx sees the alias's name.
autodoc_type_aliases = {
  # Mapped to themselves: napoleon evaluates these values in the annotating module.
  **{n: n for n in birdnet.__all__ if get_origin(getattr(birdnet, n))},
  # Imported under TYPE_CHECKING only; one unresolved name drops every type of a call.
  "pa.ChunkedArray": "pyarrow.ChunkedArray",
  "pa.Table": "pyarrow.Table",
  "pd.DataFrame": "pandas.DataFrame",
}
add_module_names = False
python_use_unqualified_type_names = True
python_display_short_literal_types = True
python_maximum_signature_line_length = 72
toc_object_entries_show_parents = "hide"

napoleon_google_docstring = True
napoleon_numpy_docstring = False

nitpicky = True
nitpick_ignore = [
  # The runtime return annotation of load() and load_custom(); model_loader.pyi
  # names the concrete classes, but autodoc reads the runtime signature.
  ("py:class", "birdnet.core.base.ModelBase"),
  # The type of species_list; ordered-set publishes no inventory to link to.
  ("py:class", "ordered_set.OrderedSet"),
]
nitpick_ignore_regex = [
  # Values of a Literal type ('fp32' | 'fp16'), not classes.
  ("py:class", r"'[^']*'"),
]

intersphinx_mapping = {
  "python": ("https://docs.python.org/3", None),
  "numpy": ("https://numpy.org/doc/stable/", None),
  "pandas": ("https://pandas.pydata.org/docs/", None),
  "pyarrow": ("https://arrow.apache.org/docs/", None),
}
intersphinx_timeout = 30
# The docs workflow refreshes copies there, or keeps the last ones when a site is down:
# with -W, an inventory that cannot be read fails the build.
if _inventories := os.environ.get("BIRDNET_DOCS_INVENTORIES"):
  intersphinx_mapping = {
    name: (url, (os.path.join(_inventories, f"{name}.inv"), None))
    for name, (url, _) in intersphinx_mapping.items()
  }

_source_ref = os.environ.get("BIRDNET_DOCS_SOURCE_REF") or "main"
# Files at the documented ref, :repo:`example/soundscape.wav`, and :issue:`192`.
extlinks = {
  "repo": (f"{_repo}/blob/{_source_ref}/%s", "%s"),
  "repo-raw": (f"{_repo}/raw/{_source_ref}/%s", "%s"),
  "issue": (f"{_repo}/issues/%s", "#%s"),
  "pr": (f"{_repo}/pull/%s", "#%s"),
}
extlinks_detect_hardcoded_links = False
# Relative to the installed package, so a non-editable install links the same lines.
_package_root = Path(birdnet.__file__).resolve().parent.parent


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
  if domain != "py" or info.get("module", "").partition(".")[0] != "birdnet":
    return None
  obj = sys.modules.get(info["module"])
  for part in info["fullname"].split("."):
    obj = getattr(obj, part, None)
  obj = inspect.unwrap(getattr(obj, "fget", None) or obj)
  try:
    path = Path(inspect.getsourcefile(obj)).resolve().relative_to(_package_root)
    lines, start = inspect.getsourcelines(obj)
  except (TypeError, OSError, ValueError):
    return None
  end = start + len(lines) - 1
  return f"{_repo}/blob/{_source_ref}/src/{path.as_posix()}#L{start}-L{end}"


html_theme = "birdnet"
html_theme_path = ["_themes"]
html_title = "birdnet documentation"
html_favicon = "_static/birdnet-icon.ico"
html_static_path = ["_static"]
html_css_files = ["birdnet-figures.css"]
# One copy at the gh-pages root serves every published version; it shows nothing
# on pages outside the published site.
html_js_files = ["https://birdnet-team.github.io/birdnet/switcher.js"]
html_permalinks_icon = "#"
html_show_sourcelink = False
html_show_sphinx = False
# Old docname -> new docname; an old page that is gone forwards to its replacement.
bn_redirects: dict[str, str] = {
  "quick_start": "get-started/quickstart",
  "setup": "get-started/installation",
  "general": "apps/processes",
  "models": "reference/models",
  "benchmarking": "deployment/benchmarking",
  "benchmarking_results": "deployment/benchmarking",
  "changelog": "reference/changelog",
  "birdnet": "reference/api",
  "birdnet.acoustic.models": "reference/api/acoustic-models",
  "birdnet.acoustic.models.v2_4": "reference/api/acoustic-model-v2-4",
  "birdnet.acoustic.models.v3_0": "reference/api/acoustic-model-v3-0",
  "birdnet.acoustic.models.perch_v2": "reference/api/acoustic-model-perch-v2",
  "birdnet.acoustic.inference": "reference/api/sessions",
  "birdnet.acoustic.inference.core": "reference/pipeline",
  "birdnet.acoustic.inference.core.prediction": "reference/api/results",
  "birdnet.acoustic.inference.core.encoding": "reference/api/results",
  "birdnet.geo.models": "reference/api/geo",
  "birdnet.geo.models.v2_4": "reference/api/geo",
  "birdnet.geo.models.v3_0": "reference/api/geo",
  "birdnet.geo.inference": "reference/api/geo",
  "py-modindex": "reference/api",
}
# "old#anchor" -> "new" or "new#anchor", for links into a section of an old page.
_anchors = (_docs / "redirect_anchors.json").read_text(encoding="utf-8")
bn_redirects |= json.loads(_anchors)

html_context = {
  "bn_site": {
    "brand": "birdnet",
    "repo": _repo,
    "about": (
      "birdnet is the open-source Python library for running the BirdNET models on"
      " audio recordings and for predicting species by location and week. It is"
      " developed by the K. Lisa Yang Center for Conservation Bioacoustics at the"
      " Cornell Lab of Ornithology and Chemnitz University of Technology."
    ),
    "footer_columns": [
      {"heading": "Documentation", "sections": True},
      {
        "heading": "Get help",
        "links": [
          {"title": "Report a problem", "doc": "help/report-a-problem"},
          {"title": "Contact", "url": "mailto:ccb-birdnet@cornell.edu"},
        ],
      },
      {
        "heading": "BirdNET",
        "links": [
          {"title": "birdnet.cornell.edu", "url": "https://birdnet.cornell.edu"},
          {
            "title": "BirdNET-Analyzer",
            "url": "https://birdnet-team.github.io/BirdNET-Analyzer/",
          },
          {"title": "birdnetR", "url": "https://birdnet-team.github.io/birdnetR/"},
          {"title": "Source code", "url": _repo},
        ],
      },
    ],
  },
}


class _ReleaseAnchors(SphinxTransform):
  """Gives the changelog's releases ids that stay the same, such as v1-6-0-added.

  Each is also a label for :ref:, with the prefix "changelog-".
  """

  default_priority = 500

  def apply(self, **kwargs: object) -> None:
    if self.env.docname != "reference/changelog":
      return
    for release in self.document.findall(nodes.section):
      match = re.match(r"\[?(Unreleased|\d[\w.]*)", release[0].astext())
      if not match:
        continue
      label = match[1].lower()
      anchor = label if label == "unreleased" else "v" + label.replace(".", "-")
      self._rename(release, anchor)
      for part in release.findall(nodes.section, include_self=False):
        self._rename(part, f"{anchor}-{nodes.make_id(part[0].astext())}")

  def _rename(self, section: nodes.section, anchor: str) -> None:
    for old in section["ids"]:
      self.document.ids.pop(old, None)
    section["ids"] = [anchor]
    self.document.ids[anchor] = section
    label = f"changelog-{anchor}"
    section["names"].append(label)
    self.document.nameids[label] = anchor
    self.document.nametypes[label] = True


def setup(app: Sphinx) -> None:
  app.add_transform(_ReleaseAnchors)
