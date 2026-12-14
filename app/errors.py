"""Errors the web layer turns into Arabic messages instead of tracebacks."""

from __future__ import annotations


class ImageInputError(ValueError):
    """The uploaded bytes are not a usable image (empty, too large, unreadable)."""
