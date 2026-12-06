"""Keeps the inline markup of a section title in the links that name the section.

A ``:ref:`` without its own text shows the title of the section it links to. Sphinx
shows that title as plain text; this extension shows it with its code and emphasis.
Links inside the title lose their link, so that no link sits inside another. A ``:ref:``
with its own text, a label that is not on a section (a table, a code block, a
paragraph), ``:doc:``, the "On this page" list and the sidebar are left alone.
"""

from __future__ import annotations

from typing import Any

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import docname_join
from sphinx.util.nodes import clean_astext, find_pending_xref_condition

# Label -> (docname, title of its section).
_Titles = dict[str, tuple[str, nodes.title]]
_KEY = "bn_reftitles"
_MARK = "bn-reftitle"
_DROPPED = (
  nodes.target,
  nodes.footnote_reference,
  nodes.raw,
  nodes.image,
  addnodes.index,
)


def _titles(env: BuildEnvironment) -> _Titles:
  if not hasattr(env, _KEY):
    setattr(env, _KEY, {})
  return getattr(env, _KEY)


def _detached(title: nodes.title) -> nodes.title:
  copy = title.deepcopy()
  # A copy keeps a reference to its document, which the pickled environment would hold.
  for node in copy.findall():
    node.document = None
  return copy


def _collect(app: Sphinx, doctree: nodes.document) -> None:
  """Records the title of each labelled section, found as StandardDomain finds them."""
  titles = _titles(app.env)
  for name, explicit in doctree.nametypes.items():
    labelid = doctree.nameids.get(name)
    if not explicit or labelid is None:
      continue
    node = doctree.ids.get(labelid)
    if isinstance(node, nodes.target) and "refid" in node:
      node = doctree.ids.get(node["refid"])
    if isinstance(node, nodes.section) and isinstance(node[0], nodes.title):
      titles[name] = (app.env.docname, _detached(node[0]))


def _purge(app: Sphinx, env: BuildEnvironment, docname: str) -> None:
  titles = _titles(env)
  for name in [name for name, (doc, _) in titles.items() if doc == docname]:
    del titles[name]


def _merge(
  app: Sphinx, env: BuildEnvironment, docnames: set[str], other: BuildEnvironment
) -> None:
  titles = _titles(env)
  for name, entry in _titles(other).items():
    if entry[0] in docnames:
      titles[name] = entry


def _replace(node: nodes.Element, new: list[nodes.Node]) -> None:
  # Not replace_self, which would move the node's classes to the first new node.
  node.parent.replace(node, new)


class MarkSectionRefs(SphinxPostTransform):
  """Before the references are resolved: marks each ``:ref:`` to a section."""

  default_priority = 9

  def run(self, **kwargs: object) -> None:
    titles = _titles(self.env)
    labels = self.env.domains.standard_domain.labels
    for node in list(self.document.findall(addnodes.pending_xref)):
      if (node.get("refdomain"), node.get("reftype")) != ("std", "ref"):
        continue
      label = node["reftarget"]
      entry = titles.get(label)
      if node.get("refexplicit") or not entry:
        continue
      # A label defined twice resolves to one place only.
      if labels.get(label, ("",))[0] != entry[0]:
        continue
      mark = nodes.inline(classes=[_MARK], bn_label=label)
      _replace(node, [mark])
      mark += node


class ShowSectionTitles(SphinxPostTransform):
  """After they are resolved: puts the title into each marked link, drops the mark."""

  default_priority = 11

  def run(self, **kwargs: object) -> None:
    titles = _titles(self.env)
    for mark in list(self.document.findall(nodes.inline)):
      if _MARK not in mark["classes"]:
        continue
      link = mark[0] if len(mark) == 1 else None
      text = link[0] if isinstance(link, nodes.reference) and len(link) == 1 else None
      entry = titles.get(mark["bn_label"])
      if isinstance(text, nodes.inline) and "std-ref" in text["classes"] and entry:
        text.children = []
        text.extend(self.shown(entry[1]))
      _replace(mark, list(mark.children))

  def shown(self, title: nodes.title) -> list[nodes.Node]:
    """The title's content without links, targets and ids."""
    copy = title.deepcopy()
    for node in list(copy.findall(nodes.Element, include_self=False)):
      if node.parent is None:
        continue
      if isinstance(node, _DROPPED):
        node.parent.remove(node)
      elif isinstance(node, addnodes.pending_xref):
        _replace(node, self.unlinked(node))
      elif isinstance(node, nodes.reference):
        _replace(node, list(node.children))
    domains = {domain.name for domain in self.env.domains.sorted()}
    for node in copy.findall(nodes.Element):
      node["ids"] = []
      node["names"] = []
      # Code that looked like a link of its own shows as code.
      node["classes"] = [
        name
        for name in node["classes"]
        if name != "xref" and name.partition("-")[0] not in domains
      ]
    return list(copy.children)

  def unlinked(self, node: addnodes.pending_xref) -> list[nodes.Node]:
    """What a link inside the title shows, without the link."""
    if node.get("refdomain") == "std" and not node.get("refexplicit"):
      target = node["reftarget"]
      if node.get("reftype") == "ref":
        label = self.env.domains.standard_domain.labels.get(target)
        if label:
          return [nodes.Text(label[2])]
      if node.get("reftype") == "doc":
        docname = docname_join(node.get("refdoc", self.env.docname), target)
        if docname in self.env.titles:
          return [nodes.Text(clean_astext(self.env.titles[docname]))]
    shown = find_pending_xref_condition(node, "*")
    return list((node if shown is None else shown).children)


def setup(app: Sphinx) -> dict[str, Any]:
  app.connect("doctree-read", _collect, priority=900)
  app.connect("env-purge-doc", _purge)
  app.connect("env-merge-info", _merge)
  app.add_post_transform(MarkSectionRefs)
  app.add_post_transform(ShowSectionTitles)
  return {"env_version": 1, "parallel_read_safe": True, "parallel_write_safe": True}
