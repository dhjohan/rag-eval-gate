"""AGENTS.md guardrail: no local ML weights or heavy inference dependencies."""

from __future__ import annotations

import importlib.util

BANNED_MODULES = (
    "torch",
    "onnxruntime",
    "transformers",
    "sentence_transformers",
    "spacy",
    "docling",
    "marker",
    "unstructured",
    "easyocr",
    "ollama",
    "ragas",
    "deepeval",
    "fastembed",
)


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def test_no_banned_heavy_ml_dependencies_installed() -> None:
    installed = [name for name in BANNED_MODULES if _installed(name)]
    assert installed == [], (
        "AGENTS.md forbids local ML weights/heavy inference; found: "
        + ", ".join(installed)
    )
