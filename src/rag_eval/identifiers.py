"""Shared corpus/identifier validation patterns.

``configs/corpus.yaml`` entries and canonical parsed documents both use the
same lowercase slug and SHA-256 formats.  Keeping one definition prevents the
two validators from drifting apart.
"""

from __future__ import annotations

import re

DOC_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_DOC_ID_ERROR = "doc_id must be a lowercase slug such as 'fda-ai-ml-action-plan'"


def normalize_doc_id(value: str) -> str:
    """Strip and validate a lowercase slug, raising ``ValueError`` if invalid."""
    cleaned = value.strip()
    if not DOC_ID_PATTERN.match(cleaned):
        raise ValueError(_DOC_ID_ERROR)
    return cleaned


def normalize_sha256(value: str, *, field: str = "sha256") -> str:
    """Strip/lowercase and validate 64 hex characters."""
    cleaned = value.strip().lower()
    if not SHA256_PATTERN.match(cleaned):
        raise ValueError(f"{field} must be 64 hexadecimal characters")
    return cleaned


__all__ = [
    "DOC_ID_PATTERN",
    "SHA256_PATTERN",
    "normalize_doc_id",
    "normalize_sha256",
]
