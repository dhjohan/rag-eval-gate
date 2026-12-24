"""Offline tests for the span-anchored golden QA schema, validator, and CLI.

Every canonical document is built in memory (and, for CLI tests, written to
``tmp_path``), so nothing here touches the network or the real corpus.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_eval.cli import app
from rag_eval.evals.dataset import CATEGORY_VALUES, CitationAnchor, GoldenQAItem
from rag_eval.evals.dataset_validator import (
    CitationError,
    DatasetError,
    build_smoke_split,
    coverage_problems,
    dataset_statistics,
    load_documents,
    load_golden_qa,
    resolve_citation,
    validate_dataset,
    write_resolved,
    write_smoke,
)
from rag_eval.ingest.models import CanonicalDocument, CanonicalPage

FIXTURE = Path(__file__).parent / "fixtures" / "sample_golden_qa.jsonl"
SHA = "0" * 64

PAGE_1 = (
    "FDA Digital Health Guidance\n"
    "The device must include a cybersecurity  plan before marketing.\n"
    "Effective January 15, 2024, submissions require a premarket review."
)
PAGE_2 = (
    "Section 2. Labeling\n"
    "The label must state the intended use clearly.\n"
    "| Metric | Value |\n| --- | --- |\n| Recall | 0.95 |"
)
PAGE_3 = "Appendix A\nContact information is not provided in this document."


def _build_document(
    page_texts: list[str], doc_id: str = "synthetic-doc"
) -> CanonicalDocument:
    pages: list[CanonicalPage] = []
    cursor = 0
    for index, text in enumerate(page_texts):
        if index:
            cursor += 2
        start = cursor
        end = start + len(text)
        pages.append(
            CanonicalPage(
                page_num=index + 1,
                start_char=start,
                end_char=end,
                text=text,
                table_count=0,
            )
        )
        cursor = end
    full_text = "\n\n".join(page_texts)
    return CanonicalDocument(
        doc_id=doc_id,
        title="Synthetic document",
        sha256=SHA,
        page_count=len(pages),
        table_count=0,
        token_count=len(full_text.split()),
        full_text=full_text,
        pages=pages,
    )


def _write_document(docs_dir: Path, document: CanonicalDocument) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / f"{document.doc_id}.json"
    target.write_text(
        json.dumps(document.model_dump(mode="json")), encoding="utf-8"
    )
    return target


def _anchor(page_num: int, quote: str, doc_id: str = "synthetic-doc") -> CitationAnchor:
    return CitationAnchor(doc_id=doc_id, page_num=page_num, evidence_quote=quote)


def _item(qa_id: str, category: str) -> GoldenQAItem:
    if category == "unanswerable":
        return GoldenQAItem(
            qa_id=qa_id,
            question="question",
            reference_answer="answer",
            category=category,  # type: ignore[arg-type]
            unanswerable=True,
            difficulty="easy",
            citations=[],
        )
    return GoldenQAItem(
        qa_id=qa_id,
        question="question",
        reference_answer="answer",
        category=category,  # type: ignore[arg-type]
        unanswerable=False,
        difficulty="easy",
        citations=[_anchor(1, "quote")],
    )


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# -- offset correctness ------------------------------------------------------


def test_exact_quote_offsets_are_true_indices() -> None:
    document = _build_document([PAGE_1, PAGE_2, PAGE_3])
    anchor = _anchor(1, "must include a cybersecurity")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    assert (
        document.full_text[resolved.start_char : resolved.end_char]
        == "must include a cybersecurity"
    )
    assert resolved.page_end == 1
    assert resolved.doc_text_sha256 is not None


def test_whitespace_flexible_quote_uses_true_indices() -> None:
    document = _build_document([PAGE_1, PAGE_2, PAGE_3])
    # Doc has a double space between "cybersecurity" and "plan".
    anchor = _anchor(1, "cybersecurity plan before marketing")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    slice_text = document.full_text[resolved.start_char : resolved.end_char]
    assert slice_text == "cybersecurity  plan before marketing"
    assert _normalise(slice_text) == "cybersecurity plan before marketing"


def test_ambiguous_quote_on_same_page_is_rejected() -> None:
    document = _build_document(["The rule applies. The rule applies."])
    anchor = _anchor(1, "The rule applies.")

    with pytest.raises(CitationError, match="appears 2 times"):
        resolve_citation(anchor, {"synthetic-doc": document})


def test_overlapping_whitespace_flexible_matches_are_ambiguous() -> None:
    document = _build_document(["alpha  alpha  alpha"])
    anchor = _anchor(1, "alpha alpha")

    with pytest.raises(CitationError, match="appears 2 times"):
        resolve_citation(anchor, {"synthetic-doc": document})


def test_page_out_of_range_is_reported() -> None:
    document = _build_document(["only one page"])
    with pytest.raises(CitationError, match="out of range"):
        resolve_citation(_anchor(9, "one page"), {"synthetic-doc": document})


def test_missing_document_is_reported() -> None:
    with pytest.raises(CitationError, match="not parsed"):
        resolve_citation(_anchor(1, "x", doc_id="nope"), {})


def test_unicode_quote_fold_resolves_to_true_offsets() -> None:
    document = _build_document(['He said "define, document" plainly.'])
    anchor = _anchor(1, "He said \u201cdefine, document\u201d plainly.")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    assert (
        document.full_text[resolved.start_char : resolved.end_char]
        == 'He said "define, document" plainly.'
    )


def test_unicode_fold_and_whitespace_flexible_combine() -> None:
    document = _build_document(['The rule says "define,\ndocument" exactly.'])
    anchor = _anchor(1, "The rule says \u201cdefine, document\u201d exactly.")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    slice_text = document.full_text[resolved.start_char : resolved.end_char]
    assert _normalise(slice_text) == 'The rule says "define, document" exactly.'


def test_json_escaped_quote_with_line_wrap_resolves() -> None:
    document = _build_document(
        ['defines "establish" to mean "define,\ndocument, and implement."']
    )
    anchor = _anchor(
        1, 'defines \\"establish\\" to mean \\"define, document, and implement.\\"'
    )

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    slice_text = document.full_text[resolved.start_char : resolved.end_char]
    assert _normalise(slice_text) == (
        'defines "establish" to mean "define, document, and implement."'
    )


def test_zero_width_space_and_soft_hyphen_in_quote_are_ignored() -> None:
    document = _build_document(["alpha beta gamma"])
    anchor = _anchor(1, "alpha \u200bbeta\u00ad gamma")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.start_char is not None and resolved.end_char is not None
    assert document.full_text[resolved.start_char : resolved.end_char] == "alpha beta gamma"


def test_missing_quote_error_names_doc_id() -> None:
    document = _build_document(["The cybersecurity plan is documented here."])
    anchor = _anchor(1, "cybersecurity plan is mandatory", doc_id="other-doc")

    with pytest.raises(CitationError, match="not found in 'other-doc'"):
        resolve_citation(anchor, {"other-doc": document})


def test_wrong_page_error_names_doc_id() -> None:
    document = _build_document(["Unique alpha phrase here.", "Another beta phrase there."])
    anchor = _anchor(1, "beta phrase", doc_id="other-doc")

    with pytest.raises(CitationError, match="not found in 'other-doc' on page 1"):
        resolve_citation(anchor, {"other-doc": document})


# -- wrong page & cross page -------------------------------------------------


def test_wrong_page_suggests_the_real_page() -> None:
    document = _build_document(
        ["Unique alpha phrase here.", "Another beta phrase there."]
    )
    anchor = _anchor(1, "beta phrase")

    with pytest.raises(CitationError, match="found on page 2"):
        resolve_citation(anchor, {"synthetic-doc": document})


def test_cross_page_quote_resolves_and_sets_page_end() -> None:
    document = _build_document(
        ["This sentence continues across", "the page break clearly."]
    )
    anchor = _anchor(1, "continues across the page break")

    resolved = resolve_citation(anchor, {"synthetic-doc": document})

    assert resolved.page_end == 2
    assert resolved.start_char is not None and resolved.end_char is not None
    assert resolved.start_char < document.pages[0].end_char
    assert resolved.end_char > document.pages[0].end_char
    slice_text = document.full_text[resolved.start_char : resolved.end_char]
    assert _normalise(slice_text) == "continues across the page break"


# -- model invariants --------------------------------------------------------


def test_unanswerable_category_must_match_flag() -> None:
    with pytest.raises(ValidationError, match="must agree"):
        GoldenQAItem(
            qa_id="qa_x",
            question="q",
            reference_answer="a",
            category="unanswerable",
            unanswerable=False,
            difficulty="easy",
            citations=[_anchor(1, "quote")],
        )


def test_unanswerable_item_cannot_have_citations() -> None:
    with pytest.raises(ValidationError, match="must not have citations"):
        GoldenQAItem(
            qa_id="qa_x",
            question="q",
            reference_answer="a",
            category="unanswerable",
            unanswerable=True,
            difficulty="easy",
            citations=[_anchor(1, "quote")],
        )


def test_answerable_item_needs_a_citation() -> None:
    with pytest.raises(ValidationError, match="at least one citation"):
        GoldenQAItem(
            qa_id="qa_x",
            question="q",
            reference_answer="a",
            category="single_fact",
            unanswerable=False,
            difficulty="easy",
            citations=[],
        )


def test_whitespace_only_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldenQAItem(
            qa_id="qa_x",
            question="   ",
            reference_answer="a",
            category="single_fact",
            unanswerable=False,
            difficulty="easy",
            citations=[_anchor(1, "quote")],
        )
    with pytest.raises(ValidationError):
        CitationAnchor(doc_id="d", page_num=1, evidence_quote="   ")


def test_citation_offsets_must_be_set_together() -> None:
    with pytest.raises(ValidationError, match="set together"):
        CitationAnchor(doc_id="d", page_num=1, evidence_quote="quote", start_char=0)
    with pytest.raises(ValidationError, match="set together"):
        CitationAnchor(doc_id="d", page_num=1, evidence_quote="quote", end_char=5)


# -- loading -----------------------------------------------------------------


def test_load_reports_one_based_line_numbers(tmp_path: Path) -> None:
    valid = json.dumps(
        {
            "qa_id": "qa_001",
            "question": "q",
            "reference_answer": "a",
            "category": "single_fact",
            "unanswerable": False,
            "difficulty": "easy",
            "citations": [
                {"doc_id": "d", "page_num": 1, "evidence_quote": "quote"}
            ],
        }
    )
    path = tmp_path / "golden.jsonl"
    path.write_text(f"{valid}\n{{not json\n", encoding="utf-8")

    loaded, problems = load_golden_qa(path)

    assert len(loaded) == 1
    assert len(problems) == 1
    assert problems[0].line_number == 2
    assert "invalid JSON" in problems[0].message


def test_duplicate_qa_id_is_rejected(tmp_path: Path) -> None:
    line = json.dumps(
        {
            "qa_id": "qa_001",
            "question": "q",
            "reference_answer": "a",
            "category": "single_fact",
            "unanswerable": False,
            "difficulty": "easy",
            "citations": [
                {"doc_id": "d", "page_num": 1, "evidence_quote": "quote"}
            ],
        }
    )
    path = tmp_path / "golden.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    loaded, problems = load_golden_qa(path)

    assert len(loaded) == 1
    assert len(problems) == 1
    assert problems[0].line_number == 2
    assert "duplicate qa_id" in problems[0].message


def test_load_documents_rejects_duplicate_doc_id_naming_both_files(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    document = _build_document([PAGE_1])
    _write_document(docs_dir, document)
    duplicate = docs_dir / "zzz_duplicate.json"
    duplicate.write_text(
        json.dumps(document.model_dump(mode="json")), encoding="utf-8"
    )

    with pytest.raises(DatasetError, match="duplicate canonical doc_id") as caught:
        load_documents(docs_dir)

    message = str(caught.value)
    assert "synthetic-doc.json" in message
    assert "zzz_duplicate.json" in message


def test_resolve_citation_rejects_stale_document_digest() -> None:
    document = _build_document([PAGE_1])
    stale = CitationAnchor(
        doc_id="synthetic-doc",
        page_num=1,
        evidence_quote="cybersecurity plan",
        doc_text_sha256="f" * 64,
    )

    with pytest.raises(CitationError, match="document changed since the annotation was made"):
        resolve_citation(stale, {"synthetic-doc": document})


def test_resolve_citation_accepts_matching_document_digest() -> None:
    document = _build_document([PAGE_1])
    first = resolve_citation(_anchor(1, "cybersecurity plan"), {"synthetic-doc": document})
    again = resolve_citation(first, {"synthetic-doc": document})

    assert again == first


def test_load_golden_qa_wraps_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text('{"qa_id": "a"}\n', encoding="utf-8")

    def unreadable(self: Path, *args: Any, **kwargs: Any) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(DatasetError, match="cannot read dataset"):
        load_golden_qa(path)


def test_load_golden_qa_wraps_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_bytes(b"\xff\xfeinvalid")

    with pytest.raises(DatasetError, match="cannot read dataset"):
        load_golden_qa(path)


def test_citation_anchor_rejects_page_end_before_page_num() -> None:
    with pytest.raises(ValidationError, match="page_end must be >= page_num"):
        CitationAnchor(doc_id="d", page_num=3, evidence_quote="q", page_end=2)


def test_load_documents_wraps_os_error_on_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, _build_document([PAGE_1]))

    def unreadable(path: Path) -> Any:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(
        "rag_eval.evals.dataset_validator.load_canonical_document", unreadable
    )

    with pytest.raises(
        DatasetError, match=r"invalid canonical document synthetic-doc\.json"
    ):
        load_documents(docs_dir)


def test_load_documents_keys_documents_by_doc_id(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, _build_document([PAGE_1], doc_id="doc-a"))
    _write_document(docs_dir, _build_document([PAGE_2], doc_id="doc-b"))

    documents = load_documents(docs_dir)

    assert sorted(documents) == ["doc-a", "doc-b"]


def test_atomic_writes_use_unique_same_directory_tmp_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, str]] = []
    real_mkstemp = tempfile.mkstemp

    def spy(*args: Any, **kwargs: Any) -> tuple[int, str]:
        fd, name = real_mkstemp(*args, **kwargs)
        calls.append((Path(kwargs["dir"]), Path(name).name))
        return fd, name

    monkeypatch.setattr(tempfile, "mkstemp", spy)
    out_dir = tmp_path / "out"
    smoke = out_dir / "smoke.json"
    resolved = out_dir / "resolved.json"
    write_smoke(smoke, ["qa_001"])
    write_smoke(smoke, ["qa_001", "qa_002"])
    write_resolved(resolved, [])

    assert len(calls) == 3
    for directory, name in calls:
        assert directory == out_dir
        assert name.startswith(("smoke.json.", "resolved.json."))
        assert name.endswith(".tmp")
    # Every temp file got a unique name instead of a fixed '<name>.tmp'.
    assert len({name for _, name in calls}) == 3
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "resolved.json",
        "smoke.json",
    ]
    assert json.loads(smoke.read_text(encoding="utf-8"))["qa_ids"] == [
        "qa_001",
        "qa_002",
    ]


# -- smoke split -------------------------------------------------------------


def test_smoke_split_is_deterministic_and_stratified() -> None:
    items = [
        _item(f"qa_{category[:3]}_{index:02d}", category)
        for category in CATEGORY_VALUES
        for index in range(4)
    ]

    first = build_smoke_split(items, smoke_size=15, seed=42)
    second = build_smoke_split(items, smoke_size=15, seed=42)

    assert first == second
    assert first == sorted(first)
    assert len(first) == 15
    per_category: Counter[str] = Counter(
        str(next(item.category for item in items if item.qa_id == qa_id))
        for qa_id in first
    )
    assert all(per_category[category] == 3 for category in CATEGORY_VALUES)


def test_smoke_split_degrades_gracefully() -> None:
    items = [_item(f"qa_{index:03d}", "single_fact") for index in range(3)]

    smoke = build_smoke_split(items, smoke_size=15, seed=42)

    assert sorted(smoke) == ["qa_000", "qa_001", "qa_002"]


def test_coverage_problems_flag_small_datasets() -> None:
    items = [_item("qa_001", "single_fact")]

    problems = coverage_problems(items, min_items=100, min_per_category=3)

    assert any("at least 100" in problem for problem in problems)
    assert any("'unanswerable'" in problem for problem in problems)


def test_min_per_doc_is_part_of_the_public_api() -> None:
    module = importlib.import_module("rag_eval.evals.dataset_validator")

    assert "MIN_PER_DOC" in module.__all__
    assert module.MIN_PER_DOC == 3


def test_coverage_problems_enforce_primary_source_per_required_doc() -> None:
    items = [
        _item("qa_001", "single_fact").model_copy(
            update={
                "citations": [
                    _anchor(1, "quote", doc_id="doc-a"),
                    _anchor(1, "quote", doc_id="doc-b"),
                ]
            }
        ),
        _item("qa_002", "single_fact").model_copy(
            update={"citations": [_anchor(1, "quote", doc_id="doc-a")]}
        ),
        _item("qa_003", "single_fact").model_copy(
            update={"citations": [_anchor(1, "quote", doc_id="doc-a")]}
        ),
        _item("qa_004", "single_fact").model_copy(
            update={"citations": [_anchor(1, "quote", doc_id="doc-b")]}
        ),
        _item("qa_005", "unanswerable"),
    ]

    problems = coverage_problems(
        items,
        min_items=1,
        min_per_category=1,
        required_docs=["doc-a", "doc-b", "doc-c"],
        min_per_doc=3,
    )

    # doc-a has exactly 3 primary sources (the secondary doc-b citation does
    # not count); doc-b has 1; doc-c is required but has none.
    assert not any("'doc-a'" in problem for problem in problems)
    assert any(
        "document 'doc-b' has 1 primary-source item; at least 3" in problem
        for problem in problems
    )
    assert any(
        "document 'doc-c' has 0 primary-source items; at least 3" in problem
        for problem in problems
    )


def test_coverage_problems_skip_document_checks_without_required_docs() -> None:
    items = [_item("qa_001", "single_fact")]

    problems = coverage_problems(items, min_items=1, min_per_category=1)

    assert not any("primary-source" in problem for problem in problems)
    assert not any("document '" in problem for problem in problems)


def test_dataset_statistics_counts() -> None:
    items = [
        _item("qa_001", "single_fact"),
        _item("qa_002", "single_fact"),
        _item("qa_003", "unanswerable"),
    ]

    stats = dataset_statistics(items)

    assert stats.total == 3
    assert stats.by_category["single_fact"] == 2
    assert stats.by_category["unanswerable"] == 1
    assert stats.unanswerable == 1
    assert stats.citation_counts[0] == 1
    assert stats.citation_counts[1] == 2


# -- end-to-end validator ----------------------------------------------------


def test_validate_fixture_resolves_all_citations(tmp_path: Path) -> None:
    document = _build_document([PAGE_1, PAGE_2, PAGE_3])
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)

    result = validate_dataset(FIXTURE, docs_dir, smoke_size=5)

    assert len(result.items) == 5
    assert result.problems == []
    assert len(result.resolved) == 5
    assert len(result.smoke_ids) == 5
    assert result.doc_ids == ["synthetic-doc"]

    for item in result.resolved:
        for citation in item.citations:
            assert citation.start_char is not None
            assert citation.end_char is not None
            assert citation.doc_text_sha256 is not None
            slice_text = document.full_text[citation.start_char : citation.end_char]
            assert _normalise(slice_text) == _normalise(citation.evidence_quote)


def test_validate_reports_unresolvable_citation(tmp_path: Path) -> None:
    document = _build_document([PAGE_1])
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)

    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "qa_id": "qa_bad",
                "question": "q",
                "reference_answer": "a",
                "category": "single_fact",
                "unanswerable": False,
                "difficulty": "easy",
                "citations": [
                    {
                        "doc_id": "synthetic-doc",
                        "page_num": 1,
                        "evidence_quote": "text that is not present",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = validate_dataset(dataset, docs_dir)

    assert len(result.items) == 1
    assert len(result.problems) == 1
    assert result.problems[0].line_number == 1
    assert result.problems[0].qa_id == "qa_bad"
    assert result.resolved == []
    assert result.smoke_ids == []


def test_total_lines_counts_source_lines_not_problems(tmp_path: Path) -> None:
    # One source line carrying two failing citations must still report one
    # line; the old total_lines added every citation problem as an extra line.
    document = _build_document([PAGE_1])
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)

    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "qa_id": "qa_two_bad",
                "question": "q",
                "reference_answer": "a",
                "category": "single_fact",
                "unanswerable": False,
                "difficulty": "easy",
                "citations": [
                    {
                        "doc_id": "synthetic-doc",
                        "page_num": 1,
                        "evidence_quote": "missing one",
                    },
                    {
                        "doc_id": "synthetic-doc",
                        "page_num": 1,
                        "evidence_quote": "missing two",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = validate_dataset(dataset, docs_dir)

    assert result.total_lines == 1
    assert len(result.problems) == 2
    assert {problem.line_number for problem in result.problems} == {1}


def test_validate_smoke_ids_are_a_resolved_only_subset(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, _build_document(["quote"]))
    good = _item("qa_good", "single_fact")
    bad = _item("qa_bad", "single_fact").model_copy(
        update={"citations": [_anchor(1, "missing")]}
    )
    unanswerable = _item("qa_unanswerable", "unanswerable")
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(item.model_dump(mode="json"))
            for item in (good, bad, unanswerable)
        )
        + "\n",
        encoding="utf-8",
    )

    result = validate_dataset(dataset, docs_dir, smoke_size=1)

    resolved_ids = {item.qa_id for item in result.resolved}
    assert resolved_ids == {"qa_good", "qa_unanswerable"}
    assert len(result.smoke_ids) == 1
    assert set(result.smoke_ids) <= resolved_ids
    assert "qa_bad" not in result.smoke_ids


# -- CLI ---------------------------------------------------------------------


def _write_cli_docs(tmp_path: Path) -> Path:
    document = _build_document([PAGE_1, PAGE_2, PAGE_3])
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)
    return docs_dir


def _combined(result: Any) -> str:
    return result.output + (getattr(result, "stderr", "") or "")


def test_cli_validate_writes_resolved_and_smoke(tmp_path: Path) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    out = tmp_path / "eval" / "golden_qa.resolved.json"

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(FIXTURE),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, _combined(result)
    assert out.is_file()
    assert (out.parent / "smoke_qa_ids.json").is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload) == 5
    assert all(entry["citations"] or entry["unanswerable"] for entry in payload)


def test_cli_validate_smoke_out_writes_to_a_custom_path(tmp_path: Path) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    out = tmp_path / "eval" / "golden_qa.resolved.json"
    smoke = tmp_path / "elsewhere" / "smoke.json"

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(FIXTURE),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
            "--smoke-out",
            str(smoke),
        ],
    )

    assert result.exit_code == 0, _combined(result)
    assert out.is_file()
    assert smoke.is_file()
    assert not (out.parent / "smoke_qa_ids.json").exists()
    assert len(json.loads(smoke.read_text(encoding="utf-8"))["qa_ids"]) == 5


@pytest.mark.parametrize("spelling", ["identical", "dotdot"])
def test_cli_validate_smoke_out_equal_to_out_fails_without_writing(
    tmp_path: Path, spelling: str
) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    out = tmp_path / "eval" / "golden_qa.resolved.json"
    out.parent.mkdir(parents=True)
    out.write_text("keep resolved", encoding="utf-8")
    smoke_arg = (
        str(out) if spelling == "identical" else str(out.parent / "sub" / ".." / out.name)
    )

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(FIXTURE),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
            "--smoke-out",
            smoke_arg,
        ],
    )

    assert result.exit_code == 2
    combined = _combined(result)
    assert "--smoke-out" in combined
    assert "same file as --out" in combined
    assert out.read_text(encoding="utf-8") == "keep resolved"


def test_cli_validate_with_problems_warns_without_green_ok(tmp_path: Path) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    dataset = tmp_path / "golden.jsonl"
    good = _item("qa_good", "single_fact").model_copy(
        update={"citations": [_anchor(1, "cybersecurity plan")]}
    )
    bad = _item("qa_bad", "single_fact").model_copy(
        update={"citations": [_anchor(1, "missing")]}
    )
    dataset.write_text(
        "\n".join(
            json.dumps(item.model_dump(mode="json")) for item in (good, bad)
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "resolved.json"

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(dataset),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, _combined(result)
    assert "WARN  1 problem(s)" in result.output
    assert "OK    dataset validated" not in result.output
    assert out.is_file()


def test_cli_validate_strict_fails_on_small_dataset(tmp_path: Path) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    out = tmp_path / "resolved.json"
    smoke = tmp_path / "smoke_qa_ids.json"
    out.write_text("keep resolved", encoding="utf-8")
    smoke.write_text("keep smoke", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(FIXTURE),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
            "--strict",
        ],
    )

    assert result.exit_code == 1
    assert "at least 100" in _combined(result)
    assert out.read_text(encoding="utf-8") == "keep resolved"
    assert smoke.read_text(encoding="utf-8") == "keep smoke"


def test_cli_validate_strict_fails_when_a_document_lacks_coverage(
    tmp_path: Path,
) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    _write_document(docs_dir, _build_document([PAGE_1], doc_id="extra-doc"))
    out = tmp_path / "resolved.json"
    smoke = tmp_path / "smoke_qa_ids.json"

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(FIXTURE),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
            "--strict",
        ],
    )

    combined = _combined(result)
    assert result.exit_code == 1
    assert "document 'extra-doc' has 0 primary-source items" in combined
    assert "document 'synthetic-doc'" not in combined
    assert not out.exists()
    assert not smoke.exists()


def test_cli_validate_invalid_only_dataset_fails_without_writing(tmp_path: Path) -> None:
    docs_dir = _write_cli_docs(tmp_path)
    dataset = tmp_path / "golden.jsonl"
    invalid = _item("qa_bad", "single_fact")
    dataset.write_text(
        json.dumps(invalid.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    out = tmp_path / "resolved.json"
    smoke = tmp_path / "smoke_qa_ids.json"

    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(dataset),
            "--docs-dir",
            str(docs_dir),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 1
    assert "no items could be resolved" in _combined(result)
    assert not out.exists()
    assert not smoke.exists()


def test_cli_validate_missing_input_fails(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "dataset",
            "validate",
            "--input",
            str(tmp_path / "missing.jsonl"),
            "--docs-dir",
            str(tmp_path / "docs"),
        ],
    )

    assert result.exit_code == 1
    assert "dataset not found" in _combined(result)


def test_cli_stats_reads_jsonl_directly() -> None:
    result = CliRunner().invoke(
        app, ["dataset", "stats", "--input", str(FIXTURE)]
    )

    assert result.exit_code == 0, _combined(result)
    assert "single_fact" in result.output
    assert "unanswerable" in result.output
    assert "total 5" in result.output


def test_cli_stats_reports_unreadable_dataset_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_bytes(b"\xff\xfeinvalid")

    result = CliRunner().invoke(app, ["dataset", "stats", "--input", str(path)])

    assert result.exit_code == 1
    assert "FAIL  cannot read dataset" in result.output
    assert "Traceback" not in result.output


def test_annotator_module_imports_without_streamlit() -> None:
    module = importlib.import_module("rag_eval.tools.annotator_app")

    assert callable(module.main)


@pytest.mark.parametrize(
    ("bad_line", "message"),
    [
        ("{not json", "invalid JSON"),
        ("null", "expected a JSON object"),
        ("[]", "expected a JSON object"),
    ],
)
def test_annotator_rejects_invalid_jsonl_without_changing_source(
    tmp_path: Path, bad_line: str, message: str
) -> None:
    module = importlib.import_module("rag_eval.tools.annotator_app")
    path = tmp_path / "golden.jsonl"
    source = f'\n{{"qa_id": "kept"}}\n{bad_line}\n'
    path.write_text(source, encoding="utf-8")

    with pytest.raises(module.AnnotatorDataError) as caught:
        module._read_raw_items(path)

    assert message in str(caught.value)
    assert str(path) in str(caught.value)
    assert "line 3" in str(caught.value)
    assert path.read_text(encoding="utf-8") == source


class _StreamlitStop(RuntimeError):
    pass


class _SessionState(dict[str, Any]):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _Column:
    def __init__(self, streamlit: _FakeStreamlit) -> None:
        self.streamlit = streamlit

    def __enter__(self) -> _Column:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.streamlit, name)


class _FakeStreamlit(ModuleType):
    def __init__(self) -> None:
        super().__init__("streamlit")
        self.session_state = _SessionState()
        self.errors: list[str] = []
        self.callbacks: dict[str, Any] = {}
        self.sidebar = _Column(self)

    def __getattr__(self, _name: str) -> Any:
        return self._noop

    def _noop(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def cache_resource(self, **_kwargs: Any) -> Any:
        return lambda function: function

    def error(self, message: str) -> None:
        self.errors.append(message)

    def stop(self) -> None:
        raise _StreamlitStop

    def columns(self, spec: int | list[int]) -> list[_Column]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_Column(self) for _ in range(count)]

    def selectbox(
        self, _label: str, options: Any, *, index: int | None = 0, **_kwargs: Any
    ) -> Any:
        # Streamlit's index=None renders the placeholder (no selection).
        return None if index is None else options[index]

    def text_input(
        self, _label: str, *, value: str = "", **_kwargs: Any
    ) -> str:
        return value

    def text_area(
        self, _label: str, *, value: str = "", **_kwargs: Any
    ) -> str:
        return value

    def number_input(
        self, _label: str, *, value: int = 1, **_kwargs: Any
    ) -> int:
        return value

    def button(self, label: str, **kwargs: Any) -> bool:
        callback = kwargs.get("on_click")
        if callback is not None:
            args = kwargs.get("args", ())
            self.callbacks[label] = lambda: callback(*args)
        return False


def test_annotator_initial_load_displays_jsonl_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("rag_eval.tools.annotator_app")
    path = tmp_path / "golden.jsonl"
    source = '\n{"qa_id": "kept"}\nnull\n'
    path.write_text(source, encoding="utf-8")
    streamlit = _FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setattr(module, "DEFAULT_DATASET", path)
    monkeypatch.setattr(module, "load_documents", lambda _path: {})

    with pytest.raises(_StreamlitStop):
        module.main()

    assert len(streamlit.errors) == 1
    assert str(path) in streamlit.errors[0]
    assert "line 3" in streamlit.errors[0]
    assert path.read_text(encoding="utf-8") == source


def test_annotator_save_displays_jsonl_error_and_preserves_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("rag_eval.tools.annotator_app")
    path = tmp_path / "golden.jsonl"
    path.write_text('{"qa_id": "existing"}\n', encoding="utf-8")
    document = _build_document(["quote"])
    streamlit = _FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setattr(module, "DEFAULT_DATASET", path)
    monkeypatch.setattr(
        module, "load_documents", lambda _path: {"synthetic-doc": document}
    )
    module.main()
    assert "Save item" in streamlit.callbacks

    corrupted = '\n{"qa_id": "existing"}\n[]\n'
    path.write_text(corrupted, encoding="utf-8")
    streamlit.session_state.draft = {
        "qa_id": "qa_new",
        "question": "q",
        "reference_answer": "a",
        "category": "unanswerable",
        "difficulty": "easy",
        "notes": "",
        "doc_id": "synthetic-doc",
    }
    streamlit.session_state.citations = []
    streamlit.callbacks["Save item"]()

    assert len(streamlit.errors) == 1
    assert str(path) in streamlit.errors[0]
    assert "line 3" in streamlit.errors[0]
    assert path.read_text(encoding="utf-8") == corrupted
