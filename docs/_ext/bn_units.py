"""Keeps a number on the line of its unit, in the text of every page and docstring.

The space between a number and one of ``_UNITS`` becomes a no-break space, also when
the number comes from a role (``:bn-const:``) and the unit follows it. Code is left as
it is: literals, code blocks, signatures, raw HTML and math, the nodes Sphinx keeps
its smart quotes out of.
"""

import re

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.transforms import SphinxTransform
from sphinx.util.nodes import is_smartquotable

_UNITS = ("s", "ms", "min", "h", "Hz", "kHz", "MB", "MiB", "GB", "GiB", "px", "%")
_NUMBER = r"(?<![\w.])\d+(?:[.,]\d+)*"
_UNIT = rf"(?:{'|'.join(map(re.escape, _UNITS))})(?!\w)"
_BETWEEN = re.compile(rf"({_NUMBER})\s+(?={_UNIT})")
_LEADING = re.compile(rf"^\s+(?={_UNIT})")
_ENDS_IN_NUMBER = re.compile(rf"{_NUMBER}$")
_NBSP = "\N{NO-BREAK SPACE}"


def _is_prose(text: nodes.Text) -> bool:
  if not is_smartquotable(text):
    return False
  parent = text.parent
  while parent is not None:
    if isinstance(parent, addnodes.desc_signature):
      return False
    parent = parent.parent
  return True


class BindUnits(SphinxTransform):
  """Replaces the space between a number and its unit with a no-break space."""

  default_priority = 760

  def apply(self, **kwargs: object) -> None:
    for text in list(self.document.findall(nodes.Text)):
      if text.parent is None or not _is_prose(text):
        continue
      parent = text.parent
      # By identity: Text nodes compare as strings.
      index = next(i for i, child in enumerate(parent.children) if child is text)
      old = str(text)
      new = _BETWEEN.sub(lambda match: match[1] + _NBSP, old)
      before = parent[index - 1] if index else None
      if isinstance(before, nodes.Text) and _ENDS_IN_NUMBER.search(str(before)):
        new = _LEADING.sub(_NBSP, new)
      if new != old:
        parent[index] = nodes.Text(new)


def setup(app: Sphinx) -> dict[str, bool]:
  app.add_transform(BindUnits)
  return {"parallel_read_safe": True, "parallel_write_safe": True}
