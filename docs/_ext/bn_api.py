"""The API reference: cross-references from types, and markup the theme styles.

Sphinx links a type with the ``class`` role, which finds classes only, by the name the
type is printed with. These fail that way and are looked up again here, by exact name
and as any kind of object:

- a public birdnet name printed with its private module
  (``birdnet.acoustic.models.v3_0.model.AcousticModelV3_0``), if that is the same
  object as ``birdnet.AcousticModelV3_0``;
- a type alias, which is a data entry (``birdnet.DownloadStatus``);
- a type written with an import alias (``np.ndarray`` in a docstring);
- numpy's ``NDArray``, which Sphinx prints without its module.

In the field lists of an object (Parameters, Raises, ...), each entry's name, type and
description get a class each, in place of the ``name (type) -- description`` text; the
return type joins the "Returns" field, or is dropped when it is a bare ``None``; the
type of an attribute from a napoleon ``Attributes:`` section moves into its signature;
the source link reads "Source". A constant shows no docstring of its type, and a type
alias its definition as code, in a paragraph of its own. Attributes and properties stay
out of "On this page". The label of a version note loses its trailing punctuation, and
a note without a text is marked ``bn-version-bare``.
"""

import re
import sys

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.ext.intersphinx import missing_reference
from sphinx.util.docstrings import prepare_docstring

import birdnet

_IMPORT_ALIASES = {
  "np": "numpy",
  "npt": "numpy.typing",
  "pa": "pyarrow",
  "pd": "pandas",
}
_BARE = {"NDArray": "numpy.typing.NDArray"}
_ALIAS_OF = "alias of "
# autodoc appends its line to the last paragraph written under the entry.
_ALIAS_LINE = re.compile(r"(?:^|\n)alias of ")
_NOT_IN_TOC = ("attribute", "property")
# Smart quotes only ever turn straight quotes into these.
_STRAIGHT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _target(name: str) -> str:
  module, _, attr = name.rpartition(".")
  if attr in birdnet.__all__ and (
    # A bare name comes from an annotation Sphinx could not evaluate.
    module in ("", "birdnet")
    or getattr(sys.modules.get(module), attr, None) is getattr(birdnet, attr)
  ):
    return f"birdnet.{attr}"
  head, dot, rest = name.partition(".")
  if dot and head in _IMPORT_ALIASES:
    return f"{_IMPORT_ALIASES[head]}.{rest}"
  return _BARE.get(name, name)


def _resolve(
  app: Sphinx,
  env: BuildEnvironment,
  node: addnodes.pending_xref,
  contnode: nodes.Element,
) -> nodes.Element | None:
  if node.get("refdomain") != "py" or node.get("reftype") != "class":
    return None
  retry = node.deepcopy()
  retry["reftype"] = "obj"
  retry["reftarget"] = _target(node["reftarget"])
  # Without it the domain falls back to a fuzzy search.
  retry.attributes.pop("refspecific", None)
  found = env.domains["py"].resolve_xref(
    env, node["refdoc"], app.builder, "obj", retry["reftarget"], retry, contnode
  )
  return found or missing_reference(app, env, retry, contnode)


def _is_text(node: nodes.Node, text: str) -> bool:
  return isinstance(node, nodes.Text) and str(node) == text


def _shown(node: nodes.Node) -> str:
  """The text of node; a cross-reference holds it twice, once per condition."""
  copy = node.deepcopy()
  for condition in list(copy.findall(addnodes.pending_xref_condition)):
    if condition.get("condition") != "*":
      condition.parent.remove(condition)
  return copy.astext()


def _split_entry(paragraph: nodes.paragraph) -> None:
  """Wraps ``name (type) -- description``, as sphinx.util.docfields builds it."""
  children = list(paragraph.children)
  sep = next((i for i, c in enumerate(children) if _is_text(c, " -- ")), None)
  head = children if sep is None else children[:sep]
  paren = next((i for i, c in enumerate(head) if _is_text(c, " (")), None)
  typed = paren is not None and paren > 0 and len(head) > paren + 2
  typed = typed and _is_text(head[-1], ")")
  if sep is None and not typed:
    return
  name = head[:paren] if typed else head
  parts = [nodes.inline("", "", *name, classes=["bn-field-name"])]
  # Real spaces between the parts, for copied text and screen readers.
  if typed:
    kind = nodes.inline("", "", *head[paren + 1 : -1], classes=["bn-field-type"])
    parts += [nodes.Text(" "), kind]
  if sep is not None:
    desc = nodes.inline("", "", *children[sep + 1 :], classes=["bn-field-desc"])
    parts += [nodes.Text(" "), desc]
  paragraph.clear()
  paragraph.extend(parts)


def _merge_return_type(field_list: nodes.field_list) -> None:
  """Puts "Return type" into "Returns" as its type, and drops a bare ``None``."""
  fields = {f[0].astext(): f for f in field_list.children if isinstance(f, nodes.field)}
  rtype, returns = fields.get("Return type"), fields.get("Returns")
  if rtype is None or not len(rtype[1]) or not isinstance(rtype[1][0], nodes.paragraph):
    return
  kind = nodes.inline("", "", *rtype[1][0].children, classes=["bn-field-type"])
  if returns is None:
    if _shown(kind) == "None":
      field_list.remove(rtype)
      if not len(field_list):
        field_list.parent.remove(field_list)
    else:
      rtype[0].replace_self(nodes.field_name("", "Returns"))
      rtype[1][0].clear()
      rtype[1][0] += kind
    return
  if len(returns[1]) and isinstance(returns[1][0], nodes.paragraph):
    description = returns[1][0]
    text = nodes.inline("", "", *description.children, classes=["bn-field-desc"])
    description.clear()
    description.extend([kind, nodes.Text(" "), text])
    field_list.remove(rtype)


def _attribute_type_to_signature(desc: addnodes.desc) -> None:
  """Moves the "Type" field napoleon writes for an attribute into its signature,
  where autodoc puts the type of an attribute it documents itself."""
  signature, content = desc[0], desc[-1]
  name = next(signature.findall(addnodes.desc_name), None)
  if name is None or next(signature.findall(addnodes.desc_annotation), None):
    return
  for field_list in content.children:
    if not isinstance(field_list, nodes.field_list):
      continue
    for field in field_list.children:
      body = field[1] if len(field) == 2 else []
      if field[0].astext() != "Type" or not len(body):
        continue
      if not isinstance(body[0], nodes.paragraph):
        continue
      # The field's text went through smart quotes; a type has straight ones.
      for text in list(body[0].findall(nodes.Text)):
        text.parent.replace(text, nodes.Text(str(text).translate(_STRAIGHT)))
      annotation = addnodes.desc_annotation("", "")
      annotation += [addnodes.desc_sig_punctuation("", ":"), addnodes.desc_sig_space()]
      annotation += body[0].children
      name.parent.insert(name.parent.index(name) + 1, annotation)
      field_list.remove(field)
      if not len(field_list):
        content.remove(field_list)
      return


def _alias_as_code(content: addnodes.desc_content) -> None:
  """Shows autodoc's "alias of Literal['a', 'b']" as code, with its straight quotes,
  in a paragraph of its own."""
  for paragraph in list(content.children):
    if not isinstance(paragraph, nodes.paragraph):
      continue
    for index, child in enumerate(paragraph.children):
      match = _ALIAS_LINE.search(str(child)) if isinstance(child, nodes.Text) else None
      if match is None or (index > 0 and not match.group().startswith("\n")):
        continue
      rest = [nodes.Text(str(child)[match.end() :]), *paragraph.children[index + 1 :]]
      alias = "".join(_shown(node) for node in rest).translate(_STRAIGHT)
      head = str(child)[: match.start()]
      del paragraph[index:]
      if head:
        paragraph += nodes.Text(head)
      line = nodes.paragraph("", "", nodes.Text(_ALIAS_OF), nodes.literal(alias, alias))
      if len(paragraph):
        content.insert(content.index(paragraph) + 1, line)
      else:
        paragraph.replace_self(line)
      break


def _drop_type_docstring(
  app: Sphinx,
  what: str,
  name: str,
  obj: object,
  options: object,
  lines: list[str],
) -> None:
  # A constant has no docstring; autodoc would show its type's (list's, str's).
  if what in ("data", "attribute") and lines == prepare_docstring(
    type(obj).__doc__ or ""
  ):
    lines.clear()


def _mark(app: Sphinx, doctree: nodes.document) -> None:
  # "Added in version 1.4: " becomes a label, which needs no punctuation; the space
  # moves out of it.
  for label in list(doctree.findall(nodes.inline)):
    if "versionmodified" in label["classes"] and len(label) == 1:
      text = label.astext().rstrip(" :.")
      label.clear()
      label += nodes.Text(text)
      if label.parent is not None and label is not label.parent[-1]:
        label.parent.insert(label.parent.index(label) + 1, nodes.Text(" "))
      note = label.parent.parent if label.parent is not None else None
      if (
        isinstance(note, addnodes.versionmodified)
        and len(note) == len(label.parent) == 1
      ):
        note["classes"].append("bn-version-bare")
  for desc in doctree.findall(addnodes.desc):
    if desc.get("objtype") in ("data", "attribute") and isinstance(
      desc[-1], addnodes.desc_content
    ):
      _alias_as_code(desc[-1])
      _attribute_type_to_signature(desc)
  for signature in doctree.findall(addnodes.desc_signature):
    for link in signature.findall(nodes.inline):
      if "viewcode-link" in link["classes"]:
        link.clear()
        link += nodes.Text("Source")
  for field_list in list(doctree.findall(nodes.field_list)):
    if isinstance(field_list.parent, addnodes.desc_content):
      _merge_return_type(field_list)
  for body in doctree.findall(nodes.field_body):
    if not isinstance(body.parent.parent.parent, addnodes.desc_content):
      continue
    # One entry is a paragraph, several are a bullet list of paragraphs.
    first = body.children[0] if len(body) else None
    if isinstance(first, nodes.paragraph):
      _split_entry(first)
    elif isinstance(first, nodes.bullet_list):
      for item in first.children:
        if len(item) and isinstance(item[0], nodes.paragraph):
          _split_entry(item[0])


def _leave_out_of_toc(app: Sphinx, doctree: nodes.document) -> None:
  for desc in doctree.findall(addnodes.desc):
    if desc.get("domain") == "py" and desc.get("objtype") in _NOT_IN_TOC:
      desc["no-contents-entry"] = True


def setup(app: Sphinx) -> dict[str, bool]:
  app.connect("missing-reference", _resolve)
  # Before napoleon rewrites the docstring.
  app.connect("autodoc-process-docstring", _drop_type_docstring, priority=400)
  # Before the collector that builds "On this page" (priority 500).
  app.connect("doctree-read", _leave_out_of_toc, priority=450)
  # After sphinx.ext.linkcode has added the source links.
  app.connect("doctree-read", _mark, priority=600)
  return {"parallel_read_safe": True, "parallel_write_safe": True}
