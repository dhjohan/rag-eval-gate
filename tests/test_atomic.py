"""Tests for the shared atomic-write helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_eval.atomic import atomic_temp_path, atomic_write_text, unique_temp_path


def test_atomic_write_text_replaces_and_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "out" / "file.txt"

    atomic_write_text(target, "one\n")
    atomic_write_text(target, "two\n")

    assert target.read_text(encoding="utf-8") == "two\n"
    assert not list(target.parent.glob("*.tmp"))


def test_atomic_temp_path_publishes_on_success(tmp_path: Path) -> None:
    target = tmp_path / "vectors.npy"

    with atomic_temp_path(target) as tmp:
        tmp.write_bytes(b"payload")

    assert target.read_bytes() == b"payload"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_temp_path_cleans_up_on_error(tmp_path: Path) -> None:
    target = tmp_path / "out.bin"

    with pytest.raises(RuntimeError, match="boom"), atomic_temp_path(target) as tmp:
        tmp.write_bytes(b"partial")
        raise RuntimeError("boom")

    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_unique_temp_paths_are_unique(tmp_path: Path) -> None:
    target = tmp_path / "file.json"
    first = unique_temp_path(target)
    second = unique_temp_path(target)
    try:
        assert first != second
        assert first.parent == tmp_path
        assert first.name.startswith("file.json.")
        assert first.name.endswith(".tmp")
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)
