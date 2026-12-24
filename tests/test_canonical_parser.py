"""Offline tests for the canonical PDF parser and its CLI commands.

Every PDF is generated in ``tmp_path`` with pymupdf, and token counting is an
injected offline function, so nothing here touches the network or tiktoken's
blob cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_eval.cli import app
from rag_eval.ingest.canonical_parser import (
    CanonicalParseError,
    parse_pdf,
    write_canonical_document,
)
from rag_eval.ingest.manifest import CorpusDocument, sha256_file, write_corpus_config
from rag_eval.ingest.models import CanonicalDocument, CanonicalPage

SHA = "0" * 64


def offline_counter(text: str) -> int:
    return len(text.split())


def _parse(
    path: Path,
    *,
    doc_id: str = "test-doc",
    title: str = "Test doc",
    sha256: str = SHA,
) -> CanonicalDocument:
    return parse_pdf(
        path,
        doc_id=doc_id,
        title=title,
        sha256=sha256,
        token_counter=offline_counter,
    )


def _grid(
    page: fitz.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rows: int,
    cols: int,
) -> None:
    page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=(0, 0, 0), width=1)
    for col in range(1, cols):
        x = x0 + (x1 - x0) * col / cols
        page.draw_line(fitz.Point(x, y0), fitz.Point(x, y1), color=(0, 0, 0), width=1)
    for row in range(1, rows):
        y = y0 + (y1 - y0) * row / rows
        page.draw_line(fitz.Point(x0, y), fitz.Point(x1, y), color=(0, 0, 0), width=1)


def _two_by_two_table(page: fitz.Page, x0: float, y0: float) -> None:
    x1, y1 = x0 + 200, y0 + 100
    _grid(page, x0, y0, x1, y1, rows=2, cols=2)
    page.insert_text(fitz.Point(x0 + 10, y0 + 30), "A|B", fontsize=11)
    page.insert_text(fitz.Point(x0 + 110, y0 + 30), "C", fontsize=11)
    page.insert_text(fitz.Point(x0 + 110, y0 + 45), "D", fontsize=11)
    page.insert_text(fitz.Point(x0 + 10, y0 + 80), "E", fontsize=11)
    page.insert_text(fitz.Point(x0 + 110, y0 + 80), "F", fontsize=11)


# -- header / footer --------------------------------------------------------


def test_repeating_header_and_footer_are_removed(tmp_path: Path) -> None:
    path = tmp_path / "header.pdf"
    doc = fitz.open()
    for index in range(1, 5):
        page = doc.new_page(width=612, height=792)
        page.insert_text(fitz.Point(72, 30), f"Page {index} of 4", fontsize=11)
        page.insert_text(fitz.Point(72, 120), f"Body page {index}", fontsize=11)
        page.insert_text(fitz.Point(72, 760), "Confidential", fontsize=11)
    doc.save(path)
    doc.close()

    document = _parse(path)

    assert document.page_count == 4
    for canonical_page in document.pages:
        assert "Page" not in canonical_page.text
        assert "Confidential" not in canonical_page.text
        assert "Body page" in canonical_page.text


# -- reading order ----------------------------------------------------------


def test_full_width_heading_then_two_columns(tmp_path: Path) -> None:
    path = tmp_path / "two-column.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(fitz.Point(72, 60), "Full width heading spanning the page", fontsize=16)
    for index, text in enumerate(["L1", "L2", "L3"]):
        page.insert_text(fitz.Point(72, 130 + index * 22), text, fontsize=11)
    for index, text in enumerate(["R1", "R2", "R3"]):
        page.insert_text(fitz.Point(330, 130 + index * 22), text, fontsize=11)
    doc.save(path)
    doc.close()

    text = _parse(path).pages[0].text

    assert text.index("Full width heading") < text.index("L1")
    assert text.index("L3") < text.index("R1")
    assert text.index("L1") < text.index("L2") < text.index("L3")
    assert text.index("R1") < text.index("R2") < text.index("R3")


def test_indented_bullets_are_not_split_into_columns(tmp_path: Path) -> None:
    path = tmp_path / "bullets.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for index, text in enumerate(
        ["- First bullet", "- Second bullet", "- Third bullet", "- Fourth bullet"]
    ):
        page.insert_text(fitz.Point(100, 130 + index * 24), text, fontsize=11)
    doc.save(path)
    doc.close()

    text = _parse(path).pages[0].text

    positions = [text.index(word) for word in ["First", "Second", "Third", "Fourth"]]
    assert positions == sorted(positions)


def test_order_items_emits_each_item_once_when_full_width_midpoints_cross() -> None:
    # Tall two-column items plus a full-width TABLE (midpoint 250) and a
    # full-width HEADING (midpoint 120) overlap. Sorting the band boundaries by
    # top edge (y0) put TABLE first; the non-monotonic midpoints then made the
    # tail re-emit L1/R1. Sorting by midpoint partitions the page cleanly.
    from rag_eval.ingest.canonical_parser import _LayoutItem, _order_items

    def item(x0: float, y0: float, x1: float, y1: float, text: str) -> _LayoutItem:
        return _LayoutItem(x0, y0, x1, y1, text, "text")

    items = [
        item(0, 0, 100, 300, "L1"),
        item(0, 310, 100, 320, "L2"),
        item(300, 0, 400, 300, "R1"),
        item(300, 310, 400, 320, "R2"),
        item(0, 100, 600, 400, "TABLE"),
        item(0, 110, 600, 130, "HEADING"),
    ]
    ordered = [entry.text for entry in _order_items(items, 612)]

    assert len(ordered) == len(items)
    assert len(set(ordered)) == len(items)
    assert set(ordered) == {"L1", "L2", "R1", "R2", "TABLE", "HEADING"}


def test_order_band_emits_zero_width_item_at_gutter_once() -> None:
    from rag_eval.ingest.canonical_parser import _LayoutItem, _order_band

    items = [
        _LayoutItem(50, 10, 50, 20, "BOUNDARY", "text"),
        _LayoutItem(0, 10, 40, 20, "LEFT", "text"),
        _LayoutItem(60, 10, 100, 20, "RIGHT", "text"),
    ]

    ordered = [entry.text for entry in _order_band(items, 50.0)]

    assert sorted(ordered) == ["BOUNDARY", "LEFT", "RIGHT"]
    assert len(ordered) == len(items)


def test_parse_wraps_token_counter_failure(tmp_path: Path) -> None:
    # A token counter that fails (e.g. a cold cl100k_base cache with no network)
    # must surface as a clean CanonicalParseError, not a raw exception escaping
    # the CLI's error guard.
    path = tmp_path / "counter.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text(fitz.Point(72, 100), "Hello", fontsize=11)
    doc.save(path)
    doc.close()

    def boom(_text: str) -> int:
        raise RuntimeError("tiktoken cache miss")

    with pytest.raises(CanonicalParseError, match="failed to count tokens"):
        parse_pdf(
            path,
            doc_id="test-doc",
            title="Test",
            sha256=SHA,
            token_counter=boom,
        )


# -- tables -----------------------------------------------------------------


def test_table_is_markdown_and_not_duplicated(tmp_path: Path) -> None:
    path = tmp_path / "table.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    _two_by_two_table(page, 100, 100)
    page.insert_text(fitz.Point(72, 300), "Caption below the table", fontsize=11)
    doc.save(path)
    doc.close()

    document = _parse(path)
    text = document.pages[0].text

    assert document.table_count == 1
    assert "| --- | --- |" in text
    assert text.count("A\\|B") == 1
    # The two-line cell is collapsed to a single space.
    assert "C D" in text
    assert "Caption below the table" in text


def test_1x1_callout_stays_prose(tmp_path: Path) -> None:
    path = tmp_path / "callout.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(100, 100, 300, 160), color=(0, 0, 0), width=1)
    page.insert_text(fitz.Point(110, 130), "Important note", fontsize=11)
    doc.save(path)
    doc.close()

    document = _parse(path)

    assert document.table_count == 0
    assert "Important note" in document.pages[0].text


# -- coordinate alignment ---------------------------------------------------


def test_cropbox_offset_alignment(tmp_path: Path) -> None:
    path = tmp_path / "crop.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    _two_by_two_table(page, 100, 100)
    page.set_cropbox(fitz.Rect(50, 50, 350, 550))
    doc.save(path)
    doc.close()

    document = _parse(path)
    text = document.pages[0].text

    assert document.table_count == 1
    assert "| A\\|B | C D |" in text
    assert "| E | F |" in text


def test_rotated_page_table_alignment(tmp_path: Path) -> None:
    # pdfplumber's rotated-page table extraction garbles cell text for
    # 180°/270° pages (reverses it, and permutes row order), so the parser
    # skips table extraction on any non-zero rotation: text lines from pymupdf
    # (which reads rotated text correctly) are kept instead. Citation text
    # stays exact either way.
    for rotation in (90, 180, 270):
        path = tmp_path / f"rotated{rotation}.pdf"
        doc = fitz.open()
        page = doc.new_page(width=400, height=600)
        _two_by_two_table(page, 100, 100)
        page.set_rotation(rotation)
        doc.save(path)
        doc.close()

        document = _parse(path)
        text = document.pages[0].text

        assert document.table_count == 0
        for word in ["A|B", "C", "D", "E", "F"]:
            assert text.count(word) == 1


# -- offsets ----------------------------------------------------------------


def test_empty_page_and_offsets(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    doc = fitz.open()
    first = doc.new_page(width=400, height=600)
    first.insert_text(fitz.Point(72, 100), "First page", fontsize=11)
    doc.new_page(width=400, height=600)
    third = doc.new_page(width=400, height=600)
    third.insert_text(fitz.Point(72, 100), "Third page", fontsize=11)
    doc.save(path)
    doc.close()

    document = _parse(path)

    assert document.page_count == 3
    assert document.pages[1].text == ""
    for page in document.pages:
        assert document.full_text[page.start_char : page.end_char] == page.text


def test_write_canonical_document_is_atomic(tmp_path: Path) -> None:
    document = CanonicalDocument(
        doc_id="atomic-doc",
        title="Atomic",
        sha256=SHA,
        page_count=1,
        table_count=0,
        token_count=2,
        full_text="hello",
        pages=[
            CanonicalPage(
                page_num=1, start_char=0, end_char=5, text="hello", table_count=0
            )
        ],
    )

    target = write_canonical_document(document, tmp_path / "docs")

    assert target.is_file()
    assert not list((tmp_path / "docs").glob("*.tmp"))
    assert json.loads(target.read_text(encoding="utf-8"))["doc_id"] == "atomic-doc"


# -- model invariants -------------------------------------------------------


def _document(**overrides: Any) -> CanonicalDocument:
    payload: dict[str, Any] = {
        "doc_id": "doc",
        "title": "Doc",
        "sha256": SHA,
        "page_count": 1,
        "table_count": 0,
        "token_count": 1,
        "full_text": "hello",
        "pages": [
            CanonicalPage(
                page_num=1, start_char=0, end_char=5, text="hello", table_count=0
            )
        ],
    }
    payload.update(overrides)
    return CanonicalDocument.model_validate(payload)


def test_model_rejects_broken_offsets() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        _document(
            pages=[
                CanonicalPage(
                    page_num=1, start_char=0, end_char=5, text="wrong", table_count=0
                )
            ]
        )


def test_model_rejects_non_contiguous_pages() -> None:
    with pytest.raises(ValidationError, match="contiguously"):
        _document(
            page_count=1,
            pages=[
                CanonicalPage(
                    page_num=2, start_char=0, end_char=5, text="hello", table_count=0
                )
            ],
        )


def test_model_rejects_table_count_mismatch() -> None:
    with pytest.raises(ValidationError, match="table_count"):
        _document(table_count=3)


def _tiled_payload() -> dict[str, Any]:
    """A valid two-page document: pages tile full_text with the '\n\n' join."""
    full_text = "alpha\n\nomega"
    pages = [
        {
            "page_num": 1,
            "start_char": 0,
            "end_char": 5,
            "text": "alpha",
            "table_count": 0,
        },
        {
            "page_num": 2,
            "start_char": 7,
            "end_char": 12,
            "text": "omega",
            "table_count": 0,
        },
    ]
    return {
        "doc_id": "doc",
        "title": "Doc",
        "sha256": SHA,
        "page_count": 2,
        "table_count": 0,
        "token_count": 2,
        "full_text": full_text,
        "pages": pages,
    }


def test_model_accepts_gap_free_page_tiling() -> None:
    document = CanonicalDocument.model_validate(_tiled_payload())

    assert document.page_count == 2
    assert document.pages[0].start_char == 0
    assert document.pages[1].start_char == document.pages[0].end_char + 2
    assert document.pages[-1].end_char == len(document.full_text)


def test_model_accepts_empty_full_text_with_zero_pages() -> None:
    payload = _tiled_payload()
    payload.update(full_text="", pages=[], page_count=0, token_count=0)

    document = CanonicalDocument.model_validate(payload)

    assert document.full_text == ""
    assert document.pages == []


def test_model_rejects_nonempty_full_text_without_pages() -> None:
    payload = _tiled_payload()
    payload.update(pages=[], page_count=0)

    with pytest.raises(ValidationError, match="nonempty full_text"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_page_gap() -> None:
    payload = _tiled_payload()
    # Keep the slice text consistent but start one char too late.
    payload["pages"][1].update(start_char=8, text="mega")

    with pytest.raises(ValidationError, match="separator"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_page_overlap() -> None:
    payload = _tiled_payload()
    # Start one char too early: overlaps the '\n\n' separator.
    payload["pages"][1].update(start_char=6, text="\nomega")

    with pytest.raises(ValidationError, match="separator"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_uncovered_suffix() -> None:
    payload = _tiled_payload()
    # Last page stops two chars short of the end of full_text.
    payload["pages"][1].update(end_char=10, text="ome")

    with pytest.raises(ValidationError, match="cover full_text"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_first_page_not_at_zero() -> None:
    payload = _tiled_payload()
    payload["pages"][0].update(start_char=1, text="lpha")

    with pytest.raises(ValidationError, match="first page must start at char 0"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_two_char_separator_that_is_not_newlines() -> None:
    # The gap is two characters (so the old "+2" check passed) but not '\n\n';
    # consumers that rebuild text by joining the page slices would get a
    # different string than full_text.
    payload = _tiled_payload()
    payload["full_text"] = "alphaXYomega"
    payload["pages"][1].update(start_char=7, end_char=12, text="omega")

    with pytest.raises(ValidationError, match="separator"):
        CanonicalDocument.model_validate(payload)


def test_model_rejects_lone_surrogate_in_full_text() -> None:
    # A lone surrogate is a legal Python str but fails .encode("utf-8"), which
    # corpus_digest and the tokenizer rely on; it must be a validation error.
    payload = _tiled_payload()
    payload["full_text"] = "alpha\ud800omega"

    with pytest.raises(ValidationError, match="UTF-8 encodable"):
        CanonicalDocument.model_validate(payload)


# -- CLI --------------------------------------------------------------------


def _write_manifest(manifest: Path, pdf: Path, digest: str) -> None:
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-11-24T00:00:00+00:00",
                "raw_dir": str(pdf.parent),
                "documents": [
                    {
                        "doc_id": "fda-test",
                        "title": "Test doc",
                        "category": "fda_digital_health",
                        "effective_date": None,
                        "local_path": str(pdf),
                        "sha256": digest,
                        "bytes": pdf.stat().st_size,
                        "source_url": None,
                        "status": "local_verified",
                        "error": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _combined_output(result: Any) -> str:
    stderr = getattr(result, "stderr", "")
    return result.output + (stderr or "")


def test_cli_parse_writes_canonical_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    pdf = raw / "fda-test.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text(fitz.Point(72, 100), "Hello corpus", fontsize=11)
    doc.save(pdf)
    doc.close()
    digest = sha256_file(pdf)

    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, pdf, digest)
    config = tmp_path / "corpus.yaml"
    write_corpus_config(
        config,
        [
            CorpusDocument(
                doc_id="fda-test",
                title="Test doc",
                local_filename="fda-test.pdf",
                expected_sha256=digest,
            )
        ],
    )

    monkeypatch.setattr(
        "rag_eval.ingest.canonical_parser._default_token_counter",
        lambda: offline_counter,
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "removed-doc.json").write_text("stale", encoding="utf-8")
    (out_dir / "fda-test.json").write_text("stale", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "corpus",
            "parse",
            "--manifest",
            str(manifest),
            "--config",
            str(config),
            "--raw-dir",
            str(raw),
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, _combined_output(result)
    target = out_dir / "fda-test.json"
    assert target.is_file()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["doc_id"] == "fda-test"
    assert data["page_count"] == 1
    assert data["full_text"].strip() == "Hello corpus"
    assert not (out_dir / "removed-doc.json").exists()


def test_cli_parse_removes_stale_output_when_current_document_fails(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    pdf = raw / "fda-test.pdf"
    pdf.write_bytes(b"temporary")
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, pdf, "0" * 64)
    pdf.unlink()

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale = out_dir / "fda-test.json"
    stale.write_text("stale", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "corpus",
            "parse",
            "--manifest",
            str(manifest),
            "--config",
            str(tmp_path / "missing-corpus.yaml"),
            "--raw-dir",
            str(raw),
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 1
    assert "missing file" in _combined_output(result)
    assert not stale.exists()


def _prepare_cli_parse_case(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path]:
    """Create a raw PDF, manifest, config, and a stale canonical output."""
    raw = tmp_path / "raw"
    raw.mkdir()
    pdf = raw / "fda-test.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text(fitz.Point(72, 100), "Hello corpus", fontsize=11)
    doc.save(pdf)
    doc.close()
    digest = sha256_file(pdf)

    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, pdf, digest)
    config = tmp_path / "corpus.yaml"
    write_corpus_config(
        config,
        [
            CorpusDocument(
                doc_id="fda-test",
                title="Test doc",
                local_filename="fda-test.pdf",
                expected_sha256=digest,
            )
        ],
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "fda-test.json").write_text("stale", encoding="utf-8")
    return manifest, config, raw, out_dir


def test_cli_parse_unreadable_pdf_reports_row_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, config, raw, out_dir = _prepare_cli_parse_case(tmp_path)

    def locked(path: Path) -> str:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("rag_eval.cli.sha256_file", locked)

    result = CliRunner().invoke(
        app,
        [
            "corpus",
            "parse",
            "--manifest",
            str(manifest),
            "--config",
            str(config),
            "--raw-dir",
            str(raw),
            "--out-dir",
            str(out_dir),
        ],
    )

    output = _combined_output(result)
    assert result.exit_code == 1
    assert "unreadable file" in output
    assert "Traceback" not in output
    assert not (out_dir / "fda-test.json").exists()


def test_cli_parse_write_failure_removes_stale_output_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, config, raw, out_dir = _prepare_cli_parse_case(tmp_path)
    monkeypatch.setattr(
        "rag_eval.ingest.canonical_parser._default_token_counter",
        lambda: offline_counter,
    )

    def fail_write(document: CanonicalDocument, directory: Path) -> Path:
        raise PermissionError(13, "Permission denied", str(directory))

    monkeypatch.setattr("rag_eval.cli.write_canonical_document", fail_write)

    result = CliRunner().invoke(
        app,
        [
            "corpus",
            "parse",
            "--manifest",
            str(manifest),
            "--config",
            str(config),
            "--raw-dir",
            str(raw),
            "--out-dir",
            str(out_dir),
        ],
    )

    output = _combined_output(result)
    assert result.exit_code == 1
    assert "write failed" in output
    assert "Traceback" not in output
    assert not (out_dir / "fda-test.json").exists()


def test_cli_parse_fails_without_manifest(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "corpus",
            "parse",
            "--manifest",
            str(tmp_path / "missing.json"),
            "--out-dir",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 1
    assert "manifest not found" in _combined_output(result)


def test_cli_parse_rejects_non_object_manifest(tmp_path: Path) -> None:
    # Valid JSON that is not an object used to raise AttributeError from
    # payload.get, escaping the error guard as a traceback.
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[1, 2, 3]", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        ["corpus", "parse", "--manifest", str(manifest), "--out-dir", str(tmp_path / "out")],
    )

    assert result.exit_code == 1
    output = _combined_output(result)
    assert "invalid manifest" in output
    assert "AttributeError" not in output


def test_cli_parse_rejects_non_list_documents(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": {"a": 1}}), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        ["corpus", "parse", "--manifest", str(manifest), "--out-dir", str(tmp_path / "out")],
    )

    assert result.exit_code == 1
    assert "invalid manifest" in _combined_output(result)


def _write_canonical(directory: Path, doc_id: str, token_count: int) -> None:
    text = "hello"
    document = CanonicalDocument(
        doc_id=doc_id,
        title=doc_id,
        sha256=SHA,
        page_count=1,
        table_count=0,
        token_count=token_count,
        full_text=text,
        pages=[
            CanonicalPage(
                page_num=1, start_char=0, end_char=len(text), text=text, table_count=0
            )
        ],
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{doc_id}.json").write_text(
        json.dumps(document.model_dump(mode="json")), encoding="utf-8"
    )


def test_cli_stats_warning_and_alert(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _write_canonical(docs, "small", 100)

    result = CliRunner().invoke(app, ["corpus", "stats", "--docs-dir", str(docs)])
    assert result.exit_code == 0
    assert "documents 1" in result.output

    _write_canonical(docs, "big", 600_000)
    result = CliRunner().invoke(app, ["corpus", "stats", "--docs-dir", str(docs)])
    assert result.exit_code == 0
    assert "WARN" in _combined_output(result)

    _write_canonical(docs, "huge", 800_000)
    result = CliRunner().invoke(app, ["corpus", "stats", "--docs-dir", str(docs)])
    assert result.exit_code == 0
    assert "ALERT" in _combined_output(result)

    result = CliRunner().invoke(
        app, ["corpus", "stats", "--docs-dir", str(docs), "--strict"]
    )
    assert result.exit_code == 1

    result = CliRunner().invoke(
        app,
        ["corpus", "stats", "--docs-dir", str(docs), "--max-tokens", "700000"],
    )
    assert result.exit_code == 1


def test_cli_stats_skips_unreadable_canonical_file(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _write_canonical(docs, "small", 100)
    # A directory named *.json makes read_text raise OSError (IsADirectoryError
    # or PermissionError depending on platform); stats must warn and continue.
    (docs / "broken.json").mkdir()

    result = CliRunner().invoke(app, ["corpus", "stats", "--docs-dir", str(docs)])

    output = _combined_output(result)
    assert result.exit_code == 0
    assert "WARN  skipping broken.json" in output
    assert "documents 1" in result.output


def test_cli_stats_without_documents_warns(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["corpus", "stats", "--docs-dir", str(tmp_path / "empty")]
    )

    assert result.exit_code == 0
    assert "no parsed documents" in result.output
