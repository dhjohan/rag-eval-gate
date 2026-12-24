"""Tests for the shared atomic-write helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_eval.atomic import (
    atomic_temp_path,
    atomic_write_text,
    replace_dir_with_retry,
    replace_with_retry,
    unique_temp_path,
)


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


def test_replace_with_retry_absorbs_transient_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("new", encoding="utf-8")
    real_replace = os.replace
    calls: list[int] = []

    def flaky(source: os.PathLike[str] | str, target: os.PathLike[str] | str) -> None:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked by another process")
        real_replace(source, target)

    sleeps: list[float] = []
    monkeypatch.setattr("rag_eval.atomic.os.replace", flaky)
    monkeypatch.setattr("rag_eval.atomic.time.sleep", sleeps.append)

    replace_with_retry(src, dst)

    assert dst.read_text(encoding="utf-8") == "new"
    assert len(calls) == 3
    assert sleeps == [0.05, 0.1]


def test_replace_with_retry_gives_up_and_cleans_up_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "file.txt"
    attempts: list[int] = []

    def always_locked(source: os.PathLike[str] | str, dest: os.PathLike[str] | str) -> None:
        attempts.append(1)
        raise PermissionError("still locked")

    monkeypatch.setattr("rag_eval.atomic.os.replace", always_locked)
    monkeypatch.setattr("rag_eval.atomic.time.sleep", lambda _seconds: None)

    with pytest.raises(PermissionError, match="still locked"):
        atomic_write_text(target, "payload")

    assert len(attempts) == 5
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_replace_with_retry_rejects_non_positive_attempts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        replace_with_retry(tmp_path / "a", tmp_path / "b", attempts=0)
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        replace_dir_with_retry(tmp_path / "a", tmp_path / "b", attempts=0)


def test_replace_dir_with_retry_absorbs_transient_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "staging"
    dst = tmp_path / "published"
    src.mkdir()
    (src / "marker.txt").write_text("ok", encoding="utf-8")
    real_replace = os.replace
    calls: list[int] = []

    def flaky(source: os.PathLike[str] | str, target: os.PathLike[str] | str) -> None:
        calls.append(1)
        if len(calls) < 2:
            raise PermissionError("locked by another process")
        real_replace(source, target)

    sleeps: list[float] = []
    monkeypatch.setattr("rag_eval.atomic.os.replace", flaky)
    monkeypatch.setattr("rag_eval.atomic.time.sleep", sleeps.append)

    replace_dir_with_retry(src, dst)

    assert (dst / "marker.txt").read_text(encoding="utf-8") == "ok"
    assert not src.exists()
    assert len(calls) == 2
    assert sleeps == [0.05]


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
