"""tikzscene -- TikZ Studio. This is its deterministic core;
the editor starts with  python3 -m tikzscene.server

    to_tikz(scene)  -> str      E, the serializer (pure)
    from_tikz(text) -> scene    D, its exact inverse on our own dialect
    validate(scene)             raises SceneError with every problem found
"""
from .model import SCHEMA_PATH, SceneError, validate
from .parse import NotOurDialect, from_tikz
from .serialize import to_document, to_tikz, wrap_document

__all__ = ["to_tikz", "to_document", "wrap_document", "from_tikz", "validate",
           "SceneError", "NotOurDialect", "SCHEMA_PATH"]
