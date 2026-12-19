"""Shared helpers for the Urdu-English Qwen2.5-0.5B project.

- ``urdullm.normalize``: Unicode and Urdu text normalisation (``normalize_text``).
- ``urdullm.chat``: ChatML prompt helpers.

Import from the submodules, e.g. ``from urdullm.normalize import normalize_text``.
``from urdullm import normalize_text`` also works; it is resolved lazily so that
``python -m urdullm.normalize`` does not import the module twice.
"""

__all__ = ["normalize_text"]


def __getattr__(name):
    if name == "normalize_text":
        from urdullm.normalize import normalize_text

        return normalize_text
    raise AttributeError(f"module 'urdullm' has no attribute {name!r}")
