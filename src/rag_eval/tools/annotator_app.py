"""Local Streamlit annotation workbench for hand-written golden QA items.

Run it with the ``ui`` extra installed::

    uv sync --extra ui
    uv run streamlit run src/rag_eval/tools/annotator_app.py

Streamlit is imported lazily inside :func:`main`, so importing ``rag_eval`` (or
this module) never requires the optional dependency. Nothing here calls a model
or the network: citations are resolved against the local canonical JSON using
exactly the same logic as ``rag-eval dataset validate``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rag_eval.atomic import atomic_write_text
from rag_eval.evals.dataset import (
    CATEGORY_VALUES,
    DIFFICULTY_VALUES,
    CitationAnchor,
    GoldenQAItem,
)
from rag_eval.evals.dataset_validator import (
    CitationError,
    DatasetError,
    clean_evidence_quote,
    format_validation_error,
    load_documents,
    resolve_citation,
)
from rag_eval.ingest.models import CanonicalDocument

DEFAULT_DOCS_DIR = Path("data/processed/docs")
DEFAULT_DATASET = Path("data/eval/golden_qa.jsonl")
TARGET_MIN = 100
TARGET_MAX = 120
UNANSWERABLE_TARGET = 15


class AnnotatorDataError(RuntimeError):
    """Raised when the source JSONL cannot be read without losing data."""


def _read_raw_entries(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Read the JSONL source as ``(1-based line number, raw dict)`` pairs."""
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise AnnotatorDataError(f"cannot read dataset {path}: {exc}") from exc
    entries: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise AnnotatorDataError(
                f"invalid JSON in {path} on line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(data, dict):
            raise AnnotatorDataError(
                f"expected a JSON object in {path} on line {line_number}"
            )
        entries.append((line_number, data))
    return entries


def _read_raw_items(path: Path) -> list[dict[str, Any]]:
    return [item for _, item in _read_raw_entries(path)]


def _atomic_write_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> None:
    """Write JSONL atomically via a unique same-directory temp file."""
    text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
    atomic_write_text(path, text)


def _next_qa_id(items: Sequence[dict[str, Any]], doc_id: str = "") -> str:
    """First free ``qa-<doc>-NNN`` id; non-string/unhashable ids are ignored."""
    used: set[str] = set()
    for item in items:
        qa_id = item.get("qa_id")
        if isinstance(qa_id, str):
            used.add(qa_id)
    prefix = doc_id.strip().strip("-")
    index = 1
    if not prefix:
        while f"qa-{index:03d}" in used:
            index += 1
        return f"qa-{index:03d}"
    while f"qa-{prefix}-{index:03d}" in used:
        index += 1
    return f"qa-{prefix}-{index:03d}"


def _blank_draft(qa_id: str, doc_id: str) -> dict[str, Any]:
    return {
        "qa_id": qa_id,
        "question": "",
        "reference_answer": "",
        "category": "single_fact",
        "difficulty": "medium",
        "notes": "",
        "doc_id": doc_id,
    }


def _build_payload(draft: dict[str, Any], citations: Sequence[dict[str, Any]]) -> dict[str, Any]:
    category = draft.get("category", "single_fact")
    unanswerable = category == "unanswerable"
    payload_citations: list[dict[str, Any]] = []
    if not unanswerable:
        for citation in citations:
            cleaned = dict(citation)
            cleaned["evidence_quote"] = clean_evidence_quote(
                str(cleaned.get("evidence_quote", ""))
            )
            payload_citations.append(cleaned)
    return {
        "qa_id": draft.get("qa_id", ""),
        "question": draft.get("question", ""),
        "reference_answer": draft.get("reference_answer", ""),
        "category": category,
        "unanswerable": unanswerable,
        "difficulty": draft.get("difficulty", "medium"),
        "citations": payload_citations,
        "notes": draft.get("notes", ""),
    }


def _scroll_to_top_script(nonce: int) -> str:
    """Iframe payload that scrolls the app back to the top after Verify.

    The nonce changes the payload on every click so the iframe reloads and
    the script re-runs. Delayed retries beat Streamlit's post-rerun scroll
    restoration, but they stop as soon as the user scrolls or types on their
    own: wheel/touchmove/keydown only fire on real input, never on a
    programmatic ``scrollTo``, so the page never yanks the user back to the
    top after they started reading. The listeners are removed once the
    retry window has passed.
    """
    return (
        f"<script>/* {nonce} */"
        "let scrolled=false;"
        "const mark=()=>{scrolled=true;};"
        "parent.window.addEventListener('wheel',mark,{passive:true});"
        "parent.window.addEventListener('touchmove',mark,{passive:true});"
        "parent.window.addEventListener('keydown',mark);"
        "const go=()=>{if(scrolled){return;}"
        "parent.window.scrollTo(0,0);"
        "const m=parent.document.querySelector('[data-testid=stMain]');"
        "if(m){m.scrollTop=0;}};"
        "go();setTimeout(go,300);setTimeout(go,1000);setTimeout(go,2500);"
        "setTimeout(()=>{"
        "parent.window.removeEventListener('wheel',mark);"
        "parent.window.removeEventListener('touchmove',mark);"
        "parent.window.removeEventListener('keydown',mark);"
        "},3000);"
        "</script>"
    )


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Golden QA Annotator", layout="wide")

    docs_dir = DEFAULT_DOCS_DIR
    dataset_path = DEFAULT_DATASET

    @st.cache_resource(show_spinner=False)
    def _load_docs(dir_str: str) -> dict[str, CanonicalDocument]:
        return load_documents(dir_str)

    try:
        # Key the cache on the resolved absolute path: AppTest instances in
        # one process share the global cache, and a relative key would leak
        # documents from one test's corpus into the next.
        documents = _load_docs(str(docs_dir.resolve()))
    except DatasetError as exc:
        st.error(str(exc))
        st.stop()
        return

    st.title("Golden QA Annotation Workbench")
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    if st.session_state.get("pending_load_warning"):
        st.warning(st.session_state.pop("pending_load_warning"))

    try:
        entries = _read_raw_entries(dataset_path)
    except AnnotatorDataError as exc:
        st.error(str(exc))
        st.stop()
        return
    existing = [item for _, item in entries]
    doc_ids = sorted(documents)
    if not doc_ids:
        st.error("No parsed documents found. Run `rag-eval corpus parse` first.")
        st.stop()
        return

    EMPTY_DOC_ID = ""

    def _doc_label(doc_id: str) -> str:
        """Show the human-readable title next to the slug in document dropdowns."""
        if doc_id == EMPTY_DOC_ID:
            return "<select document>"
        document = documents.get(doc_id)
        title = document.title if document is not None else doc_id
        return f"{title} ({doc_id})"

    # Size document pickers to the longest rendered label so the dropdown can
    # show the full "Title (doc_id)" text instead of truncating it. 14px Source
    # Sans averages ~6.5px per character; the listbox is portalled outside the
    # column, so target it by aria-label.
    _longest_label = max(len(_doc_label(doc_id)) for doc_id in doc_ids)
    DOC_PICKER_WIDTH = min(1400, max(420, int(_longest_label * 6.5) + 48))
    st.markdown(
        f"""
        <style>
        /* Right-align the wide popover to the picker so it never runs past
           the viewport, and let long labels wrap when the pane is narrow. */
        div[role="listbox"][aria-label="Document"],
        div[role="listbox"][aria-label="doc_id"] {{
            width: min({DOC_PICKER_WIDTH}px, calc(100vw - 32px)) !important;
            min-width: 0 !important;
            max-width: none !important;
            position: relative !important;
            left: 100% !important;
            transform: translateX(-100%) !important;
        }}
        div[role="listbox"][aria-label="Document"] [role="option"],
        div[role="listbox"][aria-label="doc_id"] [role="option"] {{
            height: auto !important;
            min-height: 40px;
        }}
        div[role="listbox"][aria-label="Document"] [role="option"] > div,
        div[role="listbox"][aria-label="doc_id"] [role="option"] > div {{
            white-space: normal !important;
            overflow: visible !important;
            height: auto !important;
        }}
        div:has(> div[role="listbox"][aria-label="Document"]),
        div:has(> div[role="listbox"][aria-label="doc_id"]) {{
            overflow: visible !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Schema-invalid lines stay in the file untouched, but they cannot be
    # edited here: they are excluded from the load dropdown and reported once.
    loadable: dict[str, dict[str, Any]] = {}
    for line_number, raw in entries:
        try:
            item = GoldenQAItem.model_validate(raw)
        except ValidationError as exc:
            qa_id = raw.get("qa_id")
            label = qa_id if isinstance(qa_id, str) else repr(qa_id)
            st.warning(
                f"line {line_number} (qa_id={label!r}) is not a valid golden QA item: "
                f"{format_validation_error(exc)}; kept as-is but excluded from the "
                "load list"
            )
            continue
        loadable[item.qa_id] = raw

    def _snapshot() -> str:
        # Include the widget values, not just the session draft: on_click
        # callbacks run before the script body syncs widgets into `draft`,
        # so a same-rerun edit+load would otherwise look clean. Only draft
        # fields count: the document/page viewer and the load dropdown are
        # view state, and counting them would warn after a plain selection.
        token = st.session_state.get("token", 0)
        widget_keys = [
            f"qa_id_{token}",
            f"question_{token}",
            f"answer_{token}",
            f"category_{token}",
            f"difficulty_{token}",
            f"notes_{token}",
        ]
        for index, _ in enumerate(st.session_state.get("citations", [])):
            widget_keys.extend(
                (
                    f"cit_doc_{token}_{index}",
                    f"cit_page_{token}_{index}",
                    f"cit_quote_{token}_{index}",
                )
            )
        widgets = {key: st.session_state.get(key) for key in widget_keys}
        return json.dumps(
            {
                "draft": st.session_state.get("draft"),
                "citations": st.session_state.get("citations"),
                "widgets": widgets,
            },
            sort_keys=True,
            default=str,
        )

    def _sync_from_widgets() -> None:
        """Copy current widget values into the session draft and citations.

        Streamlit runs ``on_click`` callbacks *before* the script body syncs
        widgets into ``draft``/``citations``, so Save/Verify must read the
        widget state directly or they would act on the previous run's values
        and silently ignore edits made in the same rerun as the click.

        A field whose widget key is absent (a draft driven programmatically,
        with no widgets rendered for it) keeps its current value: there is no
        widget state to read, and blanking it would discard real content.
        """
        token = st.session_state.token
        draft: dict[str, Any] = st.session_state.draft
        sentinel = object()

        def _synced(key: str, fallback: Any) -> Any:
            value = st.session_state.get(key, sentinel)
            return fallback if value is sentinel else value

        draft["qa_id"] = str(_synced(f"qa_id_{token}", draft.get("qa_id", "")) or "")
        draft["question"] = str(
            _synced(f"question_{token}", draft.get("question", "")) or ""
        )
        draft["reference_answer"] = str(
            _synced(f"answer_{token}", draft.get("reference_answer", "")) or ""
        )
        draft["category"] = _synced(
            f"category_{token}", draft.get("category", "single_fact")
        )
        draft["difficulty"] = _synced(
            f"difficulty_{token}", draft.get("difficulty", "medium")
        )
        draft["notes"] = str(_synced(f"notes_{token}", draft.get("notes", "")) or "")

        citations: list[dict[str, Any]] = []
        for index, existing in enumerate(st.session_state.citations):
            citations.append(
                {
                    "doc_id": _synced(
                        f"cit_doc_{token}_{index}", existing.get("doc_id", EMPTY_DOC_ID)
                    )
                    or EMPTY_DOC_ID,
                    "page_num": int(
                        _synced(
                            f"cit_page_{token}_{index}", existing.get("page_num", 1)
                        )
                        or 1
                    ),
                    "evidence_quote": str(
                        _synced(
                            f"cit_quote_{token}_{index}",
                            existing.get("evidence_quote", ""),
                        )
                        or ""
                    ),
                }
            )
        st.session_state.citations = citations

    if "token" not in st.session_state:
        st.session_state.token = 0
    if "draft" not in st.session_state:
        st.session_state.draft = _blank_draft(
            _next_qa_id(existing, doc_ids[0]), doc_ids[0]
        )
        st.session_state.draft_source = "<new>"
    if "citations" not in st.session_state:
        st.session_state.citations = [
            {"doc_id": EMPTY_DOC_ID, "page_num": 1, "evidence_quote": ""}
        ]
    if "draft_baseline" not in st.session_state:
        # The baseline must describe the first *fully rendered* state (widget
        # values included), so it is captured at the end of the script body
        # via the pending flag instead of here, before widgets exist.
        st.session_state.draft_baseline = None
        st.session_state.baseline_pending = True
    token = st.session_state.token
    draft: dict[str, Any] = st.session_state.draft

    # "Verify alignment" sets this flag in its on_click callback; the rerun
    # then scrolls the browser back to the top so the result is visible.
    if st.session_state.get("scroll_to_top"):
        del st.session_state["scroll_to_top"]
        nonce = st.session_state.get("scroll_nonce", 0) + 1
        st.session_state.scroll_nonce = nonce
        st.components.v1.html(_scroll_to_top_script(nonce), height=0)

    # -- sidebar progress ---------------------------------------------------
    counts: Counter[str] = Counter(
        str(item["category"])
        for item in existing
        if isinstance(item.get("category"), str)
    )
    total = len(existing)
    with st.sidebar:
        st.header("Progress")
        st.progress(
            min(total / TARGET_MAX, 1.0),
            text=f"{total} / {TARGET_MAX} items (target {TARGET_MIN}-{TARGET_MAX})",
        )
        for category in CATEGORY_VALUES:
            if category == "unanswerable":
                continue
            st.write(f"{category}: {counts.get(category, 0)}")
        st.write(
            f"unanswerable: {counts.get('unanswerable', 0)} / ~{UNANSWERABLE_TARGET}"
        )
        st.caption(f"docs: {docs_dir}")
        st.caption(f"dataset: {dataset_path}")

    # Global full-width document picker: it must show the longest label.
    st.subheader("Document")
    selected_doc = st.selectbox(
        "Document",
        doc_ids,
        index=doc_ids.index(draft.get("doc_id", doc_ids[0]))
        if draft.get("doc_id") in doc_ids
        else 0,
        key=f"selected_doc_{token}",
        format_func=_doc_label,
        label_visibility="collapsed",
        width="stretch",
        filter_mode="contains",
    )

    left, right = st.columns(2)

    # -- left: source document ---------------------------------------------
    with left:
        st.subheader("Source document")
        document = documents[selected_doc]
        page_numbers = [page.page_num for page in document.pages]
        first_citation = (
            st.session_state.citations[0] if st.session_state.citations else {}
        )
        wanted_page = (
            int(first_citation.get("page_num", page_numbers[0]))
            if first_citation.get("doc_id") == selected_doc
            else page_numbers[0]
        )
        page_index = page_numbers.index(wanted_page) if wanted_page in page_numbers else 0
        selected_page = st.selectbox(
            "Page", page_numbers, index=page_index, key=f"selected_page_{token}"
        )
        search = st.text_input("Search this document", key=f"search_{token}")
        if search:
            needle = search.lower()
            hits = [
                page.page_num
                for page in document.pages
                if needle in page.text.lower()
            ]
            if hits:
                st.caption("matches on pages: " + ", ".join(str(n) for n in hits[:20]))
            else:
                st.caption("no matches")
        page = document.pages[page_numbers.index(selected_page)]
        st.caption(f"page {page.page_num} of {document.page_count} — raw text")
        st.code(page.text or "(empty page)", language=None)

    # -- right: annotation form --------------------------------------------
    with right:
        st.subheader("Golden QA item")

        existing_ids: list[str] = sorted(loadable)
        load_choice = st.selectbox(
            "Load existing item",
            ["<new>", *existing_ids],
            key=f"load_choice_{token}",
        )

        def _apply_load(item: dict[str, Any] | None) -> None:
            if item is None:
                return
            baseline = st.session_state.get("draft_baseline")
            if baseline is not None and _snapshot() != baseline:
                st.session_state.pending_load_warning = (
                    "Discarded unsaved changes in the current draft while loading "
                    f"{item.get('qa_id')!r}."
                )
            st.session_state.draft = {
                "qa_id": item.get("qa_id", ""),
                "question": item.get("question", ""),
                "reference_answer": item.get("reference_answer", ""),
                "category": item.get("category", "single_fact"),
                "difficulty": item.get("difficulty", "medium"),
                "notes": item.get("notes", ""),
                "doc_id": (item.get("citations") or [{}])[0].get("doc_id", doc_ids[0]),
            }
            loaded_citations = [dict(c) for c in item.get("citations", [])]
            st.session_state.citations = loaded_citations or [
                {"doc_id": EMPTY_DOC_ID, "page_num": 1, "evidence_quote": ""}
            ]
            st.session_state.draft_source = str(item.get("qa_id", ""))
            # Capture the baseline only after the widgets re-render for the new
            # token (end of the script body); a snapshot here would still hold
            # the previous token's widget values and always look dirty.
            st.session_state.baseline_pending = True
            st.session_state.token += 1

        if load_choice != "<new>":
            st.button(
                "Load selected item",
                key=f"load_btn_{token}",
                on_click=_apply_load,
                args=(loadable.get(load_choice),),
            )

        draft["qa_id"] = st.text_input(
            "qa_id", value=draft.get("qa_id", ""), key=f"qa_id_{token}"
        )
        draft["question"] = st.text_area(
            "Question", value=draft.get("question", ""), key=f"question_{token}", height=80
        )
        draft["reference_answer"] = st.text_area(
            "Reference answer",
            value=draft.get("reference_answer", ""),
            key=f"answer_{token}",
            height=80,
        )
        draft["category"] = st.selectbox(
            "Category",
            CATEGORY_VALUES,
            index=CATEGORY_VALUES.index(draft.get("category", "single_fact"))
            if draft.get("category") in CATEGORY_VALUES
            else 0,
            key=f"category_{token}",
        )
        draft["difficulty"] = st.selectbox(
            "Difficulty",
            DIFFICULTY_VALUES,
            index=DIFFICULTY_VALUES.index(draft.get("difficulty", "medium"))
            if draft.get("difficulty") in DIFFICULTY_VALUES
            else 1,
            key=f"difficulty_{token}",
        )
        draft["notes"] = st.text_input(
            "Notes", value=draft.get("notes", ""), key=f"notes_{token}"
        )

    # Citations get their own full-width row so the doc_id picker can show the
    # longest document label; the two sections above stay aligned.
    st.divider()
    st.subheader("Citations")
    unanswerable = draft["category"] == "unanswerable"
    if unanswerable:
        st.info("Unanswerable items carry no citations; the citation editor is disabled.")
    else:
        for index, citation in enumerate(st.session_state.citations):
            current_doc = citation.get("doc_id") or None
            chosen_doc = st.selectbox(
                "doc_id",
                doc_ids,
                index=doc_ids.index(current_doc) if current_doc in doc_ids else None,
                key=f"cit_doc_{token}_{index}",
                format_func=_doc_label,
                placeholder="Search or paste a doc_id…",
                width="stretch",
                filter_mode="contains",
            )
            citation["doc_id"] = chosen_doc or EMPTY_DOC_ID
            page_col, quote_col, remove_col = st.columns([1, 5, 1])
            citation["page_num"] = int(
                page_col.number_input(
                    "page",
                    min_value=1,
                    value=int(citation.get("page_num", 1)),
                    step=1,
                    key=f"cit_page_{token}_{index}",
                )
            )
            citation["evidence_quote"] = quote_col.text_area(
                "evidence_quote",
                value=citation.get("evidence_quote", ""),
                key=f"cit_quote_{token}_{index}",
                height=68,
            )
            if remove_col.button("✕", key=f"cit_remove_{token}_{index}"):
                st.session_state.citations.pop(index)
                st.session_state.token += 1
                st.rerun()

        if st.button("Add citation", key=f"cit_add_{token}"):
            st.session_state.citations.append(
                {
                    "doc_id": EMPTY_DOC_ID,
                    "page_num": selected_page,
                    "evidence_quote": "",
                }
            )
            st.session_state.token += 1
            st.rerun()

    verify_col, save_col = st.columns(2)

    def _verify() -> None:
        # This callback runs before the script body syncs widgets, so read the
        # widget state directly; otherwise an edit made in the same rerun as
        # the click would be silently ignored.
        _sync_from_widgets()
        st.session_state.scroll_to_top = True
        if st.session_state.draft.get("category") == "unanswerable":
            st.success("Unanswerable item: no citations required.")
            return
        citations = st.session_state.citations
        if not citations:
            st.error("An answerable item needs at least one citation.")
            return
        for number, citation in enumerate(citations, start=1):
            if not str(citation.get("doc_id", "")):
                st.error(f"citation {number}: select a document (doc_id is empty)")
                continue
            try:
                anchor = CitationAnchor(
                    doc_id=citation.get("doc_id", ""),
                    page_num=int(citation.get("page_num", 1)),
                    evidence_quote=citation.get("evidence_quote", ""),
                )
                resolved = resolve_citation(anchor, documents)
            except (CitationError, ValueError) as exc:
                st.error(f"citation {number}: {exc}")
            else:
                st.success(
                    f"citation {number}: [{resolved.start_char}, {resolved.end_char}] "
                    f"page_end={resolved.page_end}"
                )

    def _save() -> None:
        # Same callback-ordering rule as _verify: act on the widgets' current
        # values, not on the previous run's synced draft.
        _sync_from_widgets()
        draft = st.session_state.draft
        citations = st.session_state.citations
        unanswerable = draft.get("category") == "unanswerable"
        if not unanswerable and any(
            not str(citation.get("doc_id", "")) for citation in citations
        ):
            st.error("Select a document for every citation before saving (doc_id is empty).")
            return
        payload = _build_payload(draft, citations)
        try:
            item = GoldenQAItem.model_validate(payload)
        except Exception as exc:  # pydantic ValidationError
            st.error(format_validation_error(exc))
            return
        if not item.unanswerable:
            # Validate against the canonical text, but keep writing the raw
            # anchor: `dataset validate` is the single producer of resolved
            # JSON, so the source JSONL diff stays free of offsets.
            for number, anchor in enumerate(item.citations, start=1):
                try:
                    resolve_citation(anchor, documents)
                except (CitationError, ValueError) as exc:
                    st.error(f"citation {number}: {exc}")
                    return
        try:
            current = _read_raw_items(dataset_path)
        except AnnotatorDataError as exc:
            st.error(str(exc))
            return
        # A draft that started as "<new>" must never silently replace an
        # existing item: the user has to load that item first.
        origin = st.session_state.get("draft_source", "<new>")
        allow_replace = origin != "<new>" and item.qa_id == origin
        if not allow_replace and any(
            raw.get("qa_id") == item.qa_id for raw in current
        ):
            st.error(
                f"qa_id '{item.qa_id}' already exists in {dataset_path}; load the "
                "existing item from the dropdown instead of saving a new draft "
                "over it"
            )
            return
        replaced = False
        for index, raw in enumerate(current):
            if raw.get("qa_id") == item.qa_id:
                current[index] = item.model_dump(mode="json")
                replaced = True
                break
        if not replaced:
            current.append(item.model_dump(mode="json"))
        try:
            _atomic_write_jsonl(dataset_path, current)
        except OSError as exc:
            st.error(f"could not write dataset {dataset_path}: {exc}")
            return
        st.session_state.flash = (
            f"{'updated' if replaced else 'added'} {item.qa_id}"
        )
        next_doc_id = (
            item.citations[0].doc_id
            if item.citations
            else (selected_doc if selected_doc in doc_ids else doc_ids[0])
        )
        st.session_state.draft = _blank_draft(
            _next_qa_id(current, next_doc_id), next_doc_id
        )
        st.session_state.citations = [
            {"doc_id": EMPTY_DOC_ID, "page_num": 1, "evidence_quote": ""}
        ]
        st.session_state.draft_source = "<new>"
        # Same rule as _apply_load: the fresh draft's baseline is captured at
        # the end of the next script run, after its widgets exist.
        st.session_state.baseline_pending = True
        st.session_state.token += 1
        st.rerun()

    verify_col.button("Verify alignment", key=f"verify_{token}", on_click=_verify)
    save_col.button(
        "Save item", key=f"save_{token}", type="primary", on_click=_save
    )

    # The unsaved-changes baseline is the last *fully rendered* state. Capture
    # it here — after every widget exists — whenever a load/save just reset the
    # draft, so the guard compares like with like and never fires on a pristine
    # draft.
    if st.session_state.pop("baseline_pending", False):
        st.session_state.draft_baseline = _snapshot()


if __name__ == "__main__":  # pragma: no cover - Streamlit entrypoint
    main()
