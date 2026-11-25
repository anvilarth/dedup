"""Image copy detection: one gallery index, one query call.

    from dedup import Index
    index = Index.build({"a": "a.jpg", "b": "b.png"}, clusters={"a": "x", "b": "x"})
    index.save("gallery.dedup")
    answer = Index.load("gallery.dedup").query("q.jpg")
    answer.sources, answer.steps, answer.ms

A query returns the gallery clusters it was copied from; an empty list means no source.
Thresholds are in `dedup.rules`, the branches in `dedup.branches`, their order in `Index.query`.
"""

from importlib.metadata import PackageNotFoundError, version

from .index import Answer, Index
from .rules import RULES, Rules

try:
    __version__ = version("image-dedup")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0+unknown"

__all__ = ["RULES", "Answer", "Index", "Rules", "__version__"]
