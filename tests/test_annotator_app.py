"""Offline tests for the annotator workbench.

The pure helpers never import streamlit, so they run in the default (offline)
CI job. The ``streamlit.testing.v1.AppTest`` smoke tests additionally need the
optional ``ui`` extra and are skipped when streamlit is not installed (the CI
``ui`` job runs this file with ``uv sync --frozen --extra ui``).
"""

from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from rag_eval.ingest.models import CanonicalDocument, CanonicalPage

SHA = "0" * 64
PAGE_TEXT = "The device must include a cybersecurity plan before marketing."


def _module() -> Any:
    return importlib.import_module("rag_eval.tools.annotator_app")


@pytest.fixture(autouse=True)
def _clear_streamlit_cache() -> Any:
    """streamlit's cache storage is process-global; isolate every test."""
    import importlib.util

    if importlib.util.find_spec("streamlit") is not None:
        import streamlit as st

        st.cache_resource.clear()
    yield


def _document(doc_id: str = "synthetic-doc") -> CanonicalDocument:
    page = CanonicalPage(
        page_num=1, start_char=0, end_char=len(PAGE_TEXT), text=PAGE_TEXT, table_count=0
    )
    return CanonicalDocument(
        doc_id=doc_id,
        title="Synthetic document",
        sha256=SHA,
        page_count=1,
        table_count=0,
        token_count=len(PAGE_TEXT.split()),
        full_text=PAGE_TEXT,
        pages=[page],
    )


def _write_doc(docs_dir: Path, doc_id: str = "synthetic-doc") -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / f"{doc_id}.json").write_text(
        json.dumps(_document(doc_id).model_dump(mode="json")), encoding="utf-8"
    )


def _valid_item(qa_id: str = "qa_001") -> dict[str, Any]:
    return {
        "qa_id": qa_id,
        "question": f"question for {qa_id}",
        "reference_answer": "answer",
        "category": "unanswerable",
        "unanswerable": True,
        "difficulty": "easy",
        "citations": [],
        "notes": "",
    }


# -- pure helpers (no streamlit required) --------------------------------------


def test_atomic_write_jsonl_uses_unique_same_dir_tmp_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module()
    calls: list[tuple[Path, str]] = []
    real_mkstemp = tempfile.mkstemp

    def spy(*args: Any, **kwargs: Any) -> tuple[int, str]:
        fd, name = real_mkstemp(*args, **kwargs)
        calls.append((Path(kwargs["dir"]), Path(name).name))
        return fd, name

    monkeypatch.setattr(tempfile, "mkstemp", spy)
    target = tmp_path / "nested" / "golden.jsonl"
    module._atomic_write_jsonl(target, [{"qa_id": "qa_001"}])
    module._atomic_write_jsonl(target, [{"qa_id": "qa_002"}, {"qa_id": "qa_003"}])

    assert len(calls) == 2
    for directory, name in calls:
        assert directory == tmp_path / "nested"
        assert name.startswith("golden.jsonl.")
        assert name.endswith(".tmp")
    # Unique temp names instead of a fixed '<name>.tmp'.
    assert calls[0][1] != calls[1][1]
    # No temp file is left behind next to the target.
    assert sorted(path.name for path in (tmp_path / "nested").iterdir()) == [
        "golden.jsonl"
    ]
    lines = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"qa_id": "qa_002"}, {"qa_id": "qa_003"}]


def test_next_qa_id_skips_ids_already_used() -> None:
    module = _module()
    items = [
        {"qa_id": "qa-rfw-001"},
        {"qa_id": "qa-rfw-002"},
        {"qa_id": "qa-rfw-004"},
        {"qa_id": "qa-other-001"},
    ]

    assert module._next_qa_id(items, "rfw") == "qa-rfw-003"
    assert module._next_qa_id([], "rfw") == "qa-rfw-001"
    assert module._next_qa_id(items, "fda-device-mdds") == "qa-fda-device-mdds-001"


def test_next_qa_id_ignores_non_string_and_unhashable_qa_ids() -> None:
    module = _module()
    items: list[dict[str, Any]] = [
        {"qa_id": ["not", "hashable"]},
        {"qa_id": {"nested": "dict"}},
        {"qa_id": 42},
        {"qa_id": None},
        {},
        {"qa_id": "qa-mdds-001"},
    ]

    assert module._next_qa_id(items, "mdds") == "qa-mdds-002"
    assert module._next_qa_id([{"qa_id": 7}], "mdds") == "qa-mdds-001"
    assert module._next_qa_id([], "") == "qa-001"


def test_read_raw_entries_keeps_line_numbers_and_skips_blank_lines(
    tmp_path: Path,
) -> None:
    module = _module()
    path = tmp_path / "golden.jsonl"
    path.write_text('\n{"qa_id": "a"}\n   \n{"qa_id": "b"}\n', encoding="utf-8")

    assert module._read_raw_entries(path) == [(2, {"qa_id": "a"}), (4, {"qa_id": "b"})]
    assert module._read_raw_items(path) == [{"qa_id": "a"}, {"qa_id": "b"}]
    assert module._read_raw_entries(tmp_path / "missing.jsonl") == []


def test_read_raw_entries_wraps_read_error(tmp_path: Path) -> None:
    module = _module()
    path = tmp_path / "golden.jsonl"
    path.write_bytes(b"\xff\xfeinvalid")

    with pytest.raises(module.AnnotatorDataError, match="cannot read dataset"):
        module._read_raw_entries(path)


def test_build_payload_copies_citations_for_answerable_items() -> None:
    module = _module()
    draft = {
        "qa_id": "qa_001",
        "question": "q",
        "reference_answer": "a",
        "category": "single_fact",
        "difficulty": "easy",
        "notes": "n",
    }
    citations = [{"doc_id": "synthetic-doc", "page_num": 1, "evidence_quote": "quote"}]

    payload = module._build_payload(draft, citations)

    assert payload == {
        "qa_id": "qa_001",
        "question": "q",
        "reference_answer": "a",
        "category": "single_fact",
        "unanswerable": False,
        "difficulty": "easy",
        "citations": [{"doc_id": "synthetic-doc", "page_num": 1, "evidence_quote": "quote"}],
        "notes": "n",
    }
    assert payload["citations"] is not citations
    assert payload["citations"][0] is not citations[0]


def test_build_payload_cleans_json_escaped_citation_quotes() -> None:
    module = _module()
    draft = {
        "qa_id": "qa_001",
        "question": "q",
        "reference_answer": "a",
        "category": "single_fact",
        "difficulty": "easy",
        "notes": "",
    }
    citations = [
        {
            "doc_id": "synthetic-doc",
            "page_num": 1,
            "evidence_quote": 'defines \\"establish\\" to mean \\"implement.\\"',
        }
    ]

    payload = module._build_payload(draft, citations)

    assert payload["citations"][0]["evidence_quote"] == (
        'defines "establish" to mean "implement."'
    )
    # The widget/session citation is not mutated in place.
    assert citations[0]["evidence_quote"] == 'defines \\"establish\\" to mean \\"implement.\\"'


def test_build_payload_drops_citations_for_unanswerable_items() -> None:
    module = _module()
    draft = {
        "qa_id": "qa_001",
        "question": "q",
        "reference_answer": "a",
        "category": "unanswerable",
        "difficulty": "hard",
        "notes": "",
    }
    citations = [{"doc_id": "synthetic-doc", "page_num": 1, "evidence_quote": "quote"}]

    payload = module._build_payload(draft, citations)

    assert payload["unanswerable"] is True
    assert payload["citations"] == []


# -- AppTest smoke tests (require the ui extra) --------------------------------


def _run_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset_source: str,
    *,
    doc_id: str = "synthetic-doc",
) -> tuple[Any, Path]:
    """Run the real app script from ``tmp_path`` (its default paths are relative)."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    module = _module()
    monkeypatch.chdir(tmp_path)
    _write_doc(tmp_path / "data" / "processed" / "docs", doc_id)
    dataset = tmp_path / "data" / "eval" / "golden_qa.jsonl"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_text(dataset_source, encoding="utf-8")
    at = AppTest.from_file(str(Path(module.__file__)), default_timeout=10)
    at.run()
    return at, dataset


def _fill_new_draft(at: Any, qa_id: str) -> None:
    qa_input = next(ti for ti in at.text_input if ti.label == "qa_id")
    qa_input.set_value(qa_id)
    question = next(ta for ta in at.text_area if ta.label == "Question")
    question.set_value("a brand new question")
    answer = next(ta for ta in at.text_area if ta.label == "Reference answer")
    answer.set_value("a brand new answer")
    category = next(sb for sb in at.selectbox if sb.label == "Category")
    category.set_value("unanswerable")
    at.run()


def test_apptest_default_new_qa_id_uses_document_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at, _ = _run_app(monkeypatch, tmp_path, "")

    assert not at.exception
    qa_input = next(ti for ti in at.text_input if ti.label == "qa_id")
    assert qa_input.value == "qa-synthetic-doc-001"


def test_apptest_unreadable_dataset_shows_error_and_leaves_file_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = '{"qa_id": "kept"}\nnull\n'
    at, dataset = _run_app(monkeypatch, tmp_path, source)

    assert not at.exception
    assert len(at.error) == 1
    assert "line 2" in at.error[0].value
    assert "golden_qa.jsonl" in at.error[0].value
    assert dataset.read_text(encoding="utf-8") == source


def test_apptest_schema_invalid_item_warns_and_is_excluded_from_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = json.dumps(_valid_item("qa_001")) + "\n" + '{"qa_id": "qa_999", "q": 1}\n'
    at, _ = _run_app(monkeypatch, tmp_path, source)

    assert not at.exception
    warnings = [warning.value for warning in at.warning]
    assert any("qa_999" in message and "line 2" in message for message in warnings)
    load = next(sb for sb in at.selectbox if sb.label == "Load existing item")
    assert "qa_001" in load.options
    assert "qa_999" not in load.options


def test_apptest_save_preserves_schema_invalid_lines_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    invalid_line = '{"qa_id": "qa_777", "question": "broken"}\n'
    at, dataset = _run_app(monkeypatch, tmp_path, invalid_line)
    assert not at.exception
    assert any("qa_777" in warning.value for warning in at.warning)

    _fill_new_draft(at, "qa_001")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert not at.error
    lines = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    # The schema-invalid line is still there, byte-for-byte semantics preserved.
    assert lines[0] == {"qa_id": "qa_777", "question": "broken"}
    assert lines[1]["qa_id"] == "qa_001"
    assert lines[1]["unanswerable"] is True


def test_apptest_new_draft_reusing_an_existing_qa_id_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = json.dumps(_valid_item("qa_001")) + "\n"
    at, dataset = _run_app(monkeypatch, tmp_path, source)
    assert not at.exception

    _fill_new_draft(at, "qa_001")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert any(
        "qa_001" in error.value and "load the existing item" in error.value
        for error in at.error
    )
    assert dataset.read_text(encoding="utf-8") == source


def test_apptest_document_cache_is_not_shared_between_app_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two AppTest runs with different corpora must each see their own docs."""
    pytest.importorskip("streamlit")

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first, _ = _run_app(
        monkeypatch, first_root, json.dumps(_valid_item()) + "\n", doc_id="doc-a"
    )
    second, _ = _run_app(
        monkeypatch, second_root, json.dumps(_valid_item()) + "\n", doc_id="doc-b"
    )

    def doc_options(at: Any) -> list[str]:
        return next(sb for sb in at.selectbox if sb.label == "Document").options

    assert doc_options(first) == ["Synthetic document (doc-a)"]
    assert doc_options(second) == ["Synthetic document (doc-b)"]


def test_apptest_document_dropdowns_show_names_filter_and_default_empty_citation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Doc pickers show `title (doc_id)`, filter by pasted ids, and start empty."""
    pytest.importorskip("streamlit")
    from streamlit.proto.SelectWidgetFilterMode_pb2 import SelectWidgetFilterMode

    long_id = "doc-" + "a" * 60
    item = {
        **_valid_item(),
        "category": "single_fact",
        "unanswerable": False,
        "citations": [{"doc_id": long_id, "page_num": 1, "evidence_quote": PAGE_TEXT}],
    }
    at, _ = _run_app(monkeypatch, tmp_path, json.dumps(item) + "\n", doc_id=long_id)

    doc_sb = next(sb for sb in at.selectbox if sb.label == "Document")
    cit_sb = next(sb for sb in at.selectbox if sb.label == "doc_id")
    contains = SelectWidgetFilterMode.Value("FILTER_MODE_CONTAINS")

    assert doc_sb.options == [f"Synthetic document ({long_id})"]
    assert cit_sb.options == [f"Synthetic document ({long_id})"]
    assert cit_sb.index is None
    assert cit_sb.placeholder == "Search or paste a doc_id…"
    assert doc_sb.proto.filter_mode == contains
    assert cit_sb.proto.filter_mode == contains
    assert doc_sb.format_func(long_id) == f"Synthetic document ({long_id})"
    assert cit_sb.format_func(long_id) == f"Synthetic document ({long_id})"
    assert cit_sb.format_func("") == "<select document>"


def test_apptest_answerable_save_requires_a_doc_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new answerable draft cannot save while the citation doc_id is empty."""
    pytest.importorskip("streamlit")

    at, dataset = _run_app(monkeypatch, tmp_path, "")
    next(ta for ta in at.text_area if ta.label == "Question").set_value("a question")
    next(ta for ta in at.text_area if ta.label == "Reference answer").set_value("an answer")
    at.run()

    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert any("doc_id is empty" in error.value for error in at.error)
    assert dataset.read_text(encoding="utf-8") == ""


def test_apptest_verify_alignment_consumes_scroll_to_top_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clicking Verify alignment requests a scroll-to-top and consumes the flag."""
    pytest.importorskip("streamlit")

    at, _ = _run_app(monkeypatch, tmp_path, json.dumps(_valid_item()) + "\n")
    assert "scroll_to_top" not in at.session_state

    verify = next(button for button in at.button if button.label == "Verify alignment")
    verify.click().run()

    assert not at.exception
    # The flag was set by the on_click callback and consumed during the rerun.
    assert "scroll_to_top" not in at.session_state
    # The fresh draft is answerable with an empty citation doc_id, so verify
    # reports that error (and still requested the scroll).
    assert any("doc_id is empty" in error.value for error in at.error)


def test_scroll_to_top_script_gates_retries_on_user_input() -> None:
    """The verify script retries only until the user scrolls or types.

    wheel/touchmove/keydown fire on real user input but never on a
    programmatic scrollTo, so once the user starts scrolling the pending
    retries become no-ops instead of yanking the page back to the top.
    """
    js = _module()._scroll_to_top_script(7)

    assert js.startswith("<script>/* 7 */")
    assert js.endswith("</script>")
    assert "addEventListener('wheel',mark" in js
    assert "addEventListener('touchmove',mark" in js
    assert "addEventListener('keydown',mark" in js
    assert "if(scrolled){return;}" in js
    assert "setTimeout(go,2500)" in js
    # Listeners are cleaned up after the retry window so repeated verifies
    # do not stack handlers.
    assert "removeEventListener('wheel',mark)" in js
    assert "},3000);" in js


def _load_first_item(at: Any) -> None:
    """Select the first loadable item and click Load, in one rerun."""
    load = next(sb for sb in at.selectbox if sb.label == "Load existing item")
    load.set_value(load.options[1])
    at.run()
    next(b for b in at.button if b.label == "Load selected item").click().run()


def test_apptest_save_uses_widget_value_edited_in_the_same_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit made in the same rerun as the Save click must be persisted.

    Regression: ``on_click`` runs before the script body syncs widgets into the
    session draft, so Save used to write the previous run's question text.
    """
    pytest.importorskip("streamlit")
    source = json.dumps(_valid_item("qa_001")) + "\n"
    at, dataset = _run_app(monkeypatch, tmp_path, source)
    _load_first_item(at)

    question = next(ta for ta in at.text_area if ta.label == "Question")
    question.set_value("edited in the same rerun")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert not at.error
    lines = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["question"] == "edited in the same rerun"


def test_apptest_verify_uses_widget_value_edited_in_the_same_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify must resolve the quote as edited, not the previous run's value."""
    pytest.importorskip("streamlit")
    item = {
        **_valid_item("qa_001"),
        "category": "single_fact",
        "unanswerable": False,
        "citations": [{"doc_id": "synthetic-doc", "page_num": 1, "evidence_quote": PAGE_TEXT}],
    }
    at, _ = _run_app(monkeypatch, tmp_path, json.dumps(item) + "\n")
    _load_first_item(at)

    # The stored quote resolves; confirm the happy path first.
    verify = next(button for button in at.button if button.label == "Verify alignment")
    verify.click().run()
    assert any("page_end" in success.value for success in at.success)

    # Same-rerun edit to a quote that does not exist must be caught.
    quote = next(ta for ta in at.text_area if ta.label == "evidence_quote")
    quote.set_value("this text is nowhere in the synthetic document")
    verify = next(button for button in at.button if button.label == "Verify alignment")
    verify.click().run()
    assert any("quote not found" in error.value for error in at.error)


def test_apptest_save_persists_citation_quote_edited_in_the_same_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edited citation quote must be what Save writes to the JSONL.

    Regression: ``on_click`` runs before the script body syncs widgets, so
    Save used to persist the previous run's quote.
    """
    pytest.importorskip("streamlit")
    item = {
        **_valid_item("qa_001"),
        "category": "single_fact",
        "unanswerable": False,
        "citations": [
            {"doc_id": "synthetic-doc", "page_num": 1, "evidence_quote": PAGE_TEXT}
        ],
    }
    at, dataset = _run_app(monkeypatch, tmp_path, json.dumps(item) + "\n")
    _load_first_item(at)

    quote = next(ta for ta in at.text_area if ta.label == "evidence_quote")
    quote.set_value("cybersecurity plan")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert not at.error
    lines = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["citations"][0]["evidence_quote"] == "cybersecurity plan"


def test_apptest_category_change_in_the_same_rerun_as_save_is_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching to unanswerable in the same rerun as Save must take effect."""
    pytest.importorskip("streamlit")
    at, dataset = _run_app(monkeypatch, tmp_path, "")

    next(ti for ti in at.text_input if ti.label == "qa_id").set_value("qa_001")
    next(ta for ta in at.text_area if ta.label == "Question").set_value("q")
    next(ta for ta in at.text_area if ta.label == "Reference answer").set_value("a")
    # Category is still the answerable default and the citation doc_id is empty;
    # flipping to unanswerable in the same rerun must drop the citation demand.
    category = next(sb for sb in at.selectbox if sb.label == "Category")
    category.set_value("unanswerable")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()

    assert not at.error
    lines = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["unanswerable"] is True
    assert lines[0]["citations"] == []


def test_apptest_first_load_without_edits_shows_no_discard_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading a pristine draft must not warn about discarding changes."""
    pytest.importorskip("streamlit")
    source = json.dumps(_valid_item("qa_001")) + "\n" + json.dumps(_valid_item("qa_002")) + "\n"
    at, _ = _run_app(monkeypatch, tmp_path, source)
    _load_first_item(at)

    assert not any("Discarded" in warning.value for warning in at.warning)


def test_apptest_consecutive_loads_show_no_discard_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading one item then another, with no edits, must stay warning-free."""
    pytest.importorskip("streamlit")
    source = json.dumps(_valid_item("qa_001")) + "\n" + json.dumps(_valid_item("qa_002")) + "\n"
    at, _ = _run_app(monkeypatch, tmp_path, source)
    _load_first_item(at)

    load = next(sb for sb in at.selectbox if sb.label == "Load existing item")
    load.set_value("qa_002")
    at.run()
    next(b for b in at.button if b.label == "Load selected item").click().run()

    assert not any("Discarded" in warning.value for warning in at.warning)


def test_apptest_save_then_load_shows_no_discard_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a successful save resets the draft, loading must not warn."""
    pytest.importorskip("streamlit")
    source = json.dumps(_valid_item("qa_001")) + "\n"
    at, dataset = _run_app(monkeypatch, tmp_path, source)

    _fill_new_draft(at, "qa_002")
    save = next(button for button in at.button if button.label == "Save item")
    save.click().run()
    assert not at.error
    saved_ids = [
        json.loads(line)["qa_id"]
        for line in dataset.read_text(encoding="utf-8").splitlines()
    ]
    assert "qa_002" in saved_ids

    load = next(sb for sb in at.selectbox if sb.label == "Load existing item")
    load.set_value("qa_001")
    at.run()
    next(b for b in at.button if b.label == "Load selected item").click().run()

    assert not any("Discarded" in warning.value for warning in at.warning)


def test_apptest_load_after_a_real_edit_still_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine unsaved edit must still trigger the discard warning."""
    pytest.importorskip("streamlit")
    source = json.dumps(_valid_item("qa_001")) + "\n" + json.dumps(_valid_item("qa_002")) + "\n"
    at, _ = _run_app(monkeypatch, tmp_path, source)
    _load_first_item(at)

    question = next(ta for ta in at.text_area if ta.label == "Question")
    question.set_value("a genuine unsaved edit")
    load = next(sb for sb in at.selectbox if sb.label == "Load existing item")
    load.set_value("qa_002")
    at.run()
    next(b for b in at.button if b.label == "Load selected item").click().run()

    assert any("Discarded" in warning.value for warning in at.warning)
