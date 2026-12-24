"""Atomic same-directory file replacement helpers.

A fixed ``<name>.tmp`` path is unsafe when two processes write the same target
concurrently: one writer can clobber the other's partial file.  These helpers
use ``tempfile.mkstemp`` for a unique sibling and publish with ``os.replace``,
so readers only ever see the previous complete file or the new complete file.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


def replace_with_retry(src: Path, dst: Path, *, attempts: int = 5) -> None:
    """Publish ``src`` to ``dst``, retrying transient Windows locks.

    Windows keeps the target open briefly after a reader touches it (AV scans,
    console processes), so ``os.replace`` can fail with ``PermissionError`` on
    the first attempt. A short linear retry absorbs the usual case; if every
    attempt fails, the last ``PermissionError`` propagates. Nothing is cleaned
    up here: ``src`` (a staged file or directory) is left in place and the
    caller decides whether to unlink it.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def replace_dir_with_retry(src: Path, dst: Path, *, attempts: int = 5) -> None:
    """Publish a staged directory to ``dst``, retrying transient Windows locks."""
    replace_with_retry(src, dst, attempts=attempts)


def unique_temp_path(target: str | Path) -> Path:
    """Create and close a unique temp file beside ``target``.

    The caller owns the returned path and must either pass it to
    ``os.replace`` or unlink it.
    """
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    os.close(fd)
    return Path(tmp_name)


@contextmanager
def atomic_temp_path(target: str | Path) -> Iterator[Path]:
    """Yield a unique temp path and publish it to ``target`` on success."""
    path = Path(target)
    tmp = unique_temp_path(path)
    try:
        yield tmp
        replace_with_retry(tmp, path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def atomic_write_text(
    target: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = "\n",
) -> Path:
    """Atomically replace ``target`` with ``text``."""
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as handle:
            handle.write(text)
        replace_with_retry(tmp, path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
    return path


__all__ = [
    "atomic_temp_path",
    "atomic_write_text",
    "replace_dir_with_retry",
    "replace_with_retry",
    "unique_temp_path",
]
