"""Offline tests for the offset-invariant chunkers and hybrid index builder.

Everything uses the deterministic ``OfflineTokenizer`` and an injected fake
embedder, so no test imports tiktoken or touches the network.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_eval.cli import app
from rag_eval.config import Settings
from rag_eval.ingest.models import CanonicalDocument, CanonicalPage
from rag_eval.pipeline.chunkers import (
    _context_prefix,
    chunk_contextual_heading,
    chunk_fixed_token,
    chunk_structure_aware,
)
from rag_eval.pipeline.index import (
    IndexBuildError,
    _normalise_vectors,
    build_index,
    compute_index_id,
    corpus_digest,
    default_embedder,
    load_documents,
    read_manifest,
)
from rag_eval.pipeline.models import PIPELINE_VERSION, ChunkConfig
from rag_eval.pipeline.tokenizer import OfflineTokenizer, TiktokenTokenizer

SHA = "0" * 64


# -- fixtures / helpers ------------------------------------------------------


def _build_document(
    page_texts: list[str],
    *,
    doc_id: str = "synthetic-doc",
    title: str = "Synthetic Document",
    effective_date: str | None = None,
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
        title=title,
        effective_date=effective_date,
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
    target.write_text(json.dumps(document.model_dump(mode="json")), encoding="utf-8")
    return target


def _providers_config(tmp_path: Path) -> Path:
    payload = {
        "schema_version": 1,
        "llm": {
            "order": ["a"],
            "providers": {
                "a": {
                    "enabled": True,
                    "base_url": "https://a.test/v1",
                    "model": "test-model",
                    "api_key_env": "TEST_API_KEY",
                }
            },
        },
        "embeddings": {
            "fallback_enabled": False,
            "order": ["jina"],
            "providers": {
                "jina": {
                    "enabled": True,
                    "base_url": "https://j.test/v1",
                    "model": "jina-test",
                    "api_key_env": "JINA_API_KEY",
                    "dims": 64,
                    "task_type": "RETRIEVAL_DOCUMENT",
                }
            },
        },
        "rerank": {
            "enabled": True,
            "base_url": "https://r.test/v1",
            "model": "jina-reranker-v3.5",
            "api_key_env": "JINA_API_KEY",
        },
    }
    path = tmp_path / "providers.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class _FakeEmbedder:
    def __init__(self, dims: int = 64) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []

    def __call__(self, texts: Any) -> np.ndarray:
        texts = list(texts)
        self.calls.append(texts)
        matrix = np.zeros((len(texts), self.dims), dtype=np.float32)
        for index in range(len(texts)):
            matrix[index, index % self.dims] = 1.0
        return matrix


class _ZeroEmbedder:
    def __call__(self, texts: Any) -> np.ndarray:
        return np.zeros((len(list(texts)), 64), dtype=np.float32)


class _NaNEmbedder:
    def __call__(self, texts: Any) -> np.ndarray:
        matrix = np.zeros((len(list(texts)), 64), dtype=np.float32)
        matrix[0, 0] = np.nan
        return matrix


class _FakeEncoding:
    """Splits a two-byte codepoint across two tokens."""

    def encode_ordinary(self, text: str) -> list[int]:
        return [0, 1, 2]

    def decode_tokens_bytes(self, tokens: list[int]) -> list[bytes]:
        return [b"\xc3", b"\xa9", b" x"]


def _assert_invariant(document: CanonicalDocument, chunk: Any) -> None:
    assert document.full_text[chunk.start_char : chunk.end_char] == chunk.raw_text
    assert chunk.chunk_id == f"{document.doc_id}:{chunk.chunk_index:04d}"
    assert chunk.page_start <= chunk.page_end


# -- C1 fixed token ----------------------------------------------------------


def test_c1_offsets_are_exact() -> None:
    document = _build_document(["Alpha beta gamma delta epsilon zeta eta theta."])
    config = ChunkConfig(strategy="fixed_token", max_tokens=4, overlap_tokens=1)

    chunks = chunk_fixed_token(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert chunk.page_start == 1 and chunk.page_end == 1
        assert chunk.raw_text.strip() in document.full_text


def test_c1_short_document_does_not_overrun() -> None:
    document = _build_document(["one two three"])
    config = ChunkConfig(strategy="fixed_token", max_tokens=50, overlap_tokens=8)

    chunks = chunk_fixed_token(document, config, OfflineTokenizer())

    assert len(chunks) == 1
    assert chunks[0].raw_text == "one two three"


def test_c1_stride_and_overlap() -> None:
    document = _build_document([" ".join(f"w{index}" for index in range(10))])
    config = ChunkConfig(strategy="fixed_token", max_tokens=4, overlap_tokens=1)

    chunks = chunk_fixed_token(document, config, OfflineTokenizer())

    assert len(chunks) == 3
    # Overlap of one token means the next chunk starts before the previous ends.
    assert chunks[0].end_char > chunks[1].start_char


def test_c1_rejects_overlap_not_smaller_than_window() -> None:
    with pytest.raises(ValidationError, match="overlap_tokens"):
        ChunkConfig(strategy="fixed_token", max_tokens=4, overlap_tokens=4)


def test_c1_multibyte_words_are_never_split() -> None:
    document = _build_document(["café 😀 naïve façade résumé"])
    config = ChunkConfig(strategy="fixed_token", max_tokens=1, overlap_tokens=0)

    chunks = chunk_fixed_token(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert chunk.raw_text
        assert "\ufffd" not in chunk.raw_text


def test_tiktoken_byte_mapping_snaps_to_codepoints() -> None:
    tokenizer = TiktokenTokenizer(encoding=_FakeEncoding())

    spans = tokenizer.token_char_spans("é x")

    # Both tokens that cover the split 'é' bytes map to the whole character.
    assert spans == [(0, 1), (0, 1), (1, 3)]
    for start, end in spans:
        assert "é x"[start:end]


def test_c1_multibyte_split_tokens_stay_whole() -> None:
    tokenizer = TiktokenTokenizer(encoding=_FakeEncoding())
    document = _build_document(["é x"])
    config = ChunkConfig(strategy="fixed_token", max_tokens=1, overlap_tokens=0)

    chunks = chunk_fixed_token(document, config, tokenizer)

    assert chunks
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert "\ufffd" not in chunk.raw_text


# -- C2 structure aware ------------------------------------------------------


def test_c2_offsets_and_section_paths() -> None:
    text = (
        "# Introduction\n"
        "The scope covers devices.\n"
        "## Subsection\n"
        "More detail here.\n"
        "IV.A.2 Numbered heading\n"
        "Numbered body text."
    )
    document = _build_document([text])
    config = ChunkConfig(strategy="structure_aware", max_tokens=40, overlap_tokens=8)

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert chunk.section_path

    paths = [chunk.section_path for chunk in chunks]
    assert any(path == "Introduction" for path in paths)
    assert any(path == "Introduction > Subsection" for path in paths)
    assert any(path.endswith("IV.A.2 Numbered heading") for path in paths)


def test_c2_preamble_before_first_heading() -> None:
    text = "Preamble paragraph before any heading.\n# Section\nBody text."
    document = _build_document([text])
    config = ChunkConfig(strategy="structure_aware", max_tokens=40, overlap_tokens=8)

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    assert any(chunk.section_path == "Preamble" for chunk in chunks)


def test_c2_oversized_table_splits_on_rows_with_header_only_in_index_text() -> None:
    text = (
        "# Data\n"
        "| Header | Value |\n"
        "| --- | --- |\n"
        "| row1 | 1 |\n"
        "| row2 | 2 |\n"
        "| row3 | 3 |"
    )
    document = _build_document([text])
    config = ChunkConfig(
        strategy="structure_aware",
        max_tokens=50,
        overlap_tokens=5,
        hard_max_table_tokens=18,
    )

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    for chunk in chunks:
        _assert_invariant(document, chunk)

    table_chunks = [chunk for chunk in chunks if chunk.raw_text.startswith("|")]
    assert len(table_chunks) == 3
    assert "Header" in table_chunks[0].raw_text
    assert "Header" not in table_chunks[1].raw_text
    assert table_chunks[1].index_text.startswith("| Header | Value |")
    assert table_chunks[1].raw_text == "| row2 | 2 |"
    assert table_chunks[2].raw_text == "| row3 | 3 |"
    assert all(chunk.section_path == "Data" for chunk in table_chunks)


def test_c2_page_span_spans_a_page_break() -> None:
    document = _build_document(
        ["First page text here.", "Second page text continues."]
    )
    config = ChunkConfig(strategy="fixed_token", max_tokens=100, overlap_tokens=8)

    chunks = chunk_fixed_token(document, config, OfflineTokenizer())

    assert len(chunks) == 1
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2


# -- C3 contextual heading ---------------------------------------------------


def test_c3_prefix_with_effective_date() -> None:
    document = _build_document(
        ["# Scope\nThe device must include a plan."],
        title="My Guidance",
        effective_date="2024-01-15",
    )
    config = ChunkConfig(strategy="contextual_heading", max_tokens=40, overlap_tokens=8)

    chunks = chunk_contextual_heading(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        assert chunk.index_text.startswith("[Document: My Guidance | Section: ")
        assert " | Effective: 2024-01-15]" in chunk.index_text.split("\n", 1)[0]
        _assert_invariant(document, chunk)


def test_c3_prefix_without_effective_date() -> None:
    document = _build_document(["# Scope\nBody text."], title="No Date Doc")
    config = ChunkConfig(strategy="contextual_heading", max_tokens=40, overlap_tokens=8)

    chunks = chunk_contextual_heading(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        header = chunk.index_text.split("\n", 1)[0]
        assert header.startswith("[Document: No Date Doc | Section: ")
        assert "Effective" not in header


def test_c3_title_falls_back_to_doc_id() -> None:
    document = _build_document(["# Scope\nBody."])
    without_title = document.model_copy(update={"title": ""})

    prefix = _context_prefix(without_title, "Scope")

    assert prefix == "[Document: synthetic-doc | Section: Scope]"


def test_c3_spans_and_raw_text_match_c2() -> None:
    document = _build_document(
        ["# Scope\nParagraph one is here.\n| a | b |\n| --- | --- |\n| 1 | 2 |"]
    )
    c2_config = ChunkConfig(strategy="structure_aware", max_tokens=40, overlap_tokens=8)
    c3_config = ChunkConfig(
        strategy="contextual_heading", max_tokens=40, overlap_tokens=8
    )

    c2 = chunk_structure_aware(document, c2_config, OfflineTokenizer())
    c3 = chunk_contextual_heading(document, c3_config, OfflineTokenizer())

    assert [(c.start_char, c.end_char, c.raw_text) for c in c2] == [
        (c.start_char, c.end_char, c.raw_text) for c in c3
    ]
    assert [c.page_start for c in c2] == [c.page_start for c in c3]


def test_c3_overlap_larger_than_budget_does_not_collapse_stride() -> None:
    # A 200-token paragraph with overlap (40) above the C3 budget: the unclamped
    # stride collapsed to 1 and emitted ~160 near-identical chunks. Clamping the
    # overlap to half the budget keeps the stride meaningful.
    paragraph = " ".join(f"w{index}" for index in range(200))
    document = _build_document([f"# Section\n{paragraph}"])
    config = ChunkConfig(
        strategy="contextual_heading", max_tokens=50, overlap_tokens=40
    )

    chunks = chunk_contextual_heading(document, config, OfflineTokenizer())

    assert len(chunks) < 30
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert chunk.raw_text


def test_oversized_heading_is_split_to_the_budget() -> None:
    # A heading longer than the token budget must be split, not emitted whole.
    heading = "# " + " ".join(f"h{index}" for index in range(60))
    document = _build_document([heading])
    config = ChunkConfig(strategy="structure_aware", max_tokens=20, overlap_tokens=5)

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    tokenizer = OfflineTokenizer()
    assert len(chunks) >= 3
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert tokenizer.count(chunk.raw_text) <= 20


def test_single_row_oversized_table_is_split() -> None:
    # A one-row table has no data rows to split on; it must still respect
    # hard_max_table_tokens via a token-window fallback.
    row = "| " + " ".join(["x"] * 200) + " |"
    document = _build_document([f"# Data\n{row}"])
    config = ChunkConfig(
        strategy="structure_aware",
        max_tokens=50,
        overlap_tokens=5,
        hard_max_table_tokens=20,
    )

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    table_chunks = [chunk for chunk in chunks if chunk.section_path == "Data"]
    tokenizer = OfflineTokenizer()
    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        _assert_invariant(document, chunk)
        assert tokenizer.count(chunk.index_text) <= 20


def test_context_prefix_bounds_deep_section_path() -> None:
    # A deeply nested heading path is truncated from the front, keeping the
    # deepest (most specific) components within a predictable prefix size.
    document = _build_document(["# Scope\nBody."])
    deep_path = " > ".join(f"SectionNumber{index}" for index in range(30))

    prefix = _context_prefix(document, deep_path)

    section_value = prefix.split("Section: ", 1)[1].rsplit("]", 1)[0]
    assert len(section_value) <= 80
    assert section_value.endswith("SectionNumber29")


def test_context_prefix_bounds_single_long_heading_component() -> None:
    # A single heading component longer than the whole budget must also be
    # bounded; the multi-component test above does not exercise this path.
    document = _build_document(["# Scope\nBody."])
    long_heading = "Alpha bravo charlie delta echo foxtrot golf hotel " * 4
    assert len(long_heading) > 80

    prefix = _context_prefix(document, long_heading)

    section_value = prefix.split("Section: ", 1)[1].rsplit("]", 1)[0]
    assert len(section_value) <= 80
    assert section_value == long_heading[-80:]


# -- index id / corpus digest ------------------------------------------------


def test_index_id_is_deterministic_and_sensitive() -> None:
    config = ChunkConfig(strategy="fixed_token", max_tokens=512, overlap_tokens=64)

    first = compute_index_id(config, "jina", "jina-test", 64)
    second = compute_index_id(config, "jina", "jina-test", 64)
    larger = compute_index_id(
        ChunkConfig(strategy="fixed_token", max_tokens=256, overlap_tokens=64),
        "jina",
        "jina-test",
        64,
    )

    assert first == second
    assert len(first) == 16
    assert first != larger


def test_corpus_digest_tracks_text_changes() -> None:
    first = _build_document(["alpha beta"])
    same = _build_document(["alpha beta"])
    changed = _build_document(["alpha gamma"])

    assert corpus_digest([first]) == corpus_digest([same])
    assert corpus_digest([first]) != corpus_digest([changed])


def test_corpus_digest_tracks_title_and_date_changes() -> None:
    base = _build_document(["alpha beta"])
    retitled = _build_document(["alpha beta"], title="Other Title")
    redated = _build_document(["alpha beta"], effective_date="2026-01-01")

    assert corpus_digest([base]) != corpus_digest([retitled])
    assert corpus_digest([base]) != corpus_digest([redated])


@pytest.mark.parametrize(
    ("field", "value"),
    [("page_num", 2), ("start_char", 1), ("end_char", 11)],
)
def test_corpus_digest_tracks_page_geometry(field: str, value: int) -> None:
    base = _build_document(["alpha beta"])
    changed_page = base.pages[0].model_copy(update={field: value})
    changed = base.model_copy(update={"pages": [changed_page]})

    assert changed.full_text == base.full_text
    assert corpus_digest([base]) != corpus_digest([changed])


def test_default_embedder_uses_settings_for_env_and_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _providers_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["embeddings"]["providers"]["jina"]["base_url"] = (
        "https://${JINA_API_KEY}.test/v1"
    )
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    settings = Settings(
        jina_api_key="settings-only",
        rag_eval_cache_path=tmp_path / "cache.sqlite",
    )
    monkeypatch.setattr("rag_eval.pipeline.index.Settings", lambda: settings)
    captured: dict[str, Any] = {}

    class _FakeClient:
        def __init__(
            self, config: Any, cache: Any, *, api_key_resolver: Any
        ) -> None:
            captured["config"] = config
            captured["api_key_resolver"] = api_key_resolver

        def embed_texts(
            self, texts: list[str], *, task_type: str | None
        ) -> SimpleNamespace:
            captured["task_type"] = task_type
            return SimpleNamespace(
                vectors=np.ones((len(texts), 64), dtype=np.float32)
            )

    monkeypatch.setattr("rag_eval.pipeline.index.EmbeddingClient", _FakeClient)

    vectors = default_embedder("jina", config_path, ["alpha"])

    assert vectors.shape == (1, 64)
    provider_config = captured["config"].providers["jina"]
    assert provider_config.base_url == "https://settings-only.test/v1"
    assert provider_config.is_configured
    assert captured["api_key_resolver"]("JINA_API_KEY") == "settings-only"
    assert captured["task_type"] is None


# -- index build -------------------------------------------------------------


def _build(
    tmp_path: Path,
    *,
    force: bool = False,
    embedder: Any | None = None,
    text: str | None = None,
) -> Any:
    document = _build_document(
        [
            text
            or (
                "# Intro\nThe device must include a cybersecurity plan.\n"
                "Another sentence here."
            )
        ]
    )
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)
    config = ChunkConfig(strategy="structure_aware", max_tokens=20, overlap_tokens=4)
    return build_index(
        config,
        docs_dir=docs_dir,
        out_dir=tmp_path / "indexes",
        embedding_provider="jina",
        providers_config_path=_providers_config(tmp_path),
        tokenizer=OfflineTokenizer(),
        embedder=embedder or _FakeEmbedder(),
        force=force,
    )


def test_build_index_writes_all_artifacts(tmp_path: Path) -> None:
    result = _build(tmp_path)

    assert not result.skipped
    assert result.index_id == compute_index_id(
        ChunkConfig(strategy="structure_aware", max_tokens=20, overlap_tokens=4),
        "jina",
        "jina-test",
        64,
        task_type="RETRIEVAL_DOCUMENT",
    )
    assert (result.index_dir / "index.sqlite").is_file()
    assert (result.index_dir / "vectors.npy").is_file()
    assert (result.index_dir / "manifest.json").is_file()
    assert not any(
        path.name.startswith(".") for path in (tmp_path / "indexes").iterdir()
    )
    assert not list((tmp_path / "indexes").rglob("*.tmp"))

    vectors = np.load(result.index_dir / "vectors.npy")
    assert vectors.shape == (result.chunk_count, 64)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    manifest = json.loads((result.index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["index_id"] == result.index_id
    assert manifest["chunk_count"] == result.chunk_count
    assert manifest["embedding_model"] == "jina-test"
    assert manifest["dims"] == 64
    assert manifest["pipeline_version"] == PIPELINE_VERSION
    assert manifest["embedding_task_type"] == "RETRIEVAL_DOCUMENT"
    assert manifest["chunk_config"]["strategy"] == "structure_aware"


def test_sqlite_chunks_and_fts_are_populated(tmp_path: Path) -> None:
    result = _build(tmp_path)

    # ``with sqlite3.connect(...)`` only manages the transaction; wrap in
    # closing() so the connection is actually closed (no ResourceWarning).
    with closing(sqlite3.connect(result.index_dir / "index.sqlite")) as connection:
        count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert count == result.chunk_count

        hits = connection.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", ("cybersecurity",)
        ).fetchone()[0]
        assert hits > 0

        section_hits = connection.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", ("intro",)
        ).fetchone()[0]
        assert section_hits > 0

        row = connection.execute(
            "SELECT raw_text, index_text, section_path FROM chunks LIMIT 1"
        ).fetchone()
        assert row is not None
        assert row[0] in row[1] or row[1].endswith(row[0])


def test_build_index_skips_when_fresh_and_force_rebuilds(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    first = _build(tmp_path, embedder=embedder)
    second = _build(tmp_path, embedder=embedder)

    assert not first.skipped
    assert second.skipped
    assert len(embedder.calls) == 1

    third = _build(tmp_path, force=True, embedder=embedder)
    assert not third.skipped
    assert len(embedder.calls) == 2


def test_build_index_rebuilds_when_fresh_manifest_is_corrupt(tmp_path: Path) -> None:
    # A corrupt/unreadable manifest on an otherwise-fresh index must fall back to
    # a clean rebuild, not raise a raw ValueError/OSError out of the second read.
    embedder = _FakeEmbedder()
    first = _build(tmp_path, embedder=embedder)
    (first.index_dir / "manifest.json").write_text("{not json", encoding="utf-8")

    rebuilt = _build(tmp_path, embedder=embedder)

    assert not rebuilt.skipped
    assert len(embedder.calls) == 2
    # The rebuilt manifest is valid again.
    assert json.loads(
        (rebuilt.index_dir / "manifest.json").read_text(encoding="utf-8")
    )["index_id"] == rebuilt.index_id


def test_build_index_rebuilds_when_corpus_changes(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    _build(tmp_path, embedder=embedder)

    rebuilt = _build(
        tmp_path, embedder=embedder, text="# Intro\nDifferent device text now."
    )
    assert not rebuilt.skipped
    assert len(embedder.calls) == 2


def test_build_index_rejects_zero_vectors(tmp_path: Path) -> None:
    # A zero-norm row would be persisted as a silent all-zero vector, which is
    # unrankable by dense search; the build must fail instead.
    with pytest.raises(IndexBuildError, match="zero vector"):
        _build(tmp_path, embedder=_ZeroEmbedder())


def test_build_index_rejects_non_finite_vectors(tmp_path: Path) -> None:
    # A NaN/Inf row must fail the build, not be normalised to NaN and persisted
    # to vectors.npy (which would poison every later dense query).
    with pytest.raises(IndexBuildError, match="non-finite"):
        _build(tmp_path, embedder=_NaNEmbedder())


def test_normalise_vectors_uses_float64_norm_for_large_float32_values() -> None:
    matrix = np.array([[3e38, 3e38]], dtype=np.float32)

    normalised = _normalise_vectors(matrix, 2, 1)

    assert np.all(np.isfinite(normalised))
    expected = 1.0 / (2.0**0.5)
    np.testing.assert_allclose(normalised, [[expected, expected]], rtol=1e-5)


def test_build_index_requires_documents(tmp_path: Path) -> None:
    with pytest.raises(IndexBuildError, match="not found"):
        build_index(
            ChunkConfig(strategy="fixed_token"),
            docs_dir=tmp_path / "missing",
            out_dir=tmp_path / "indexes",
            providers_config_path=_providers_config(tmp_path),
            tokenizer=OfflineTokenizer(),
            embedder=_FakeEmbedder(),
        )


def test_load_documents_rejects_duplicate_doc_ids_before_embedder(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    document = _build_document(["alpha beta"])
    _write_document(docs_dir, document)
    _write_document(docs_dir, document)  # same filename, then a second file:
    other = docs_dir / "other.json"
    other.write_text(json.dumps(document.model_dump(mode="json")), encoding="utf-8")

    embedder = _FakeEmbedder()
    with pytest.raises(IndexBuildError, match="duplicate canonical doc_id"):
        build_index(
            ChunkConfig(strategy="structure_aware", max_tokens=20, overlap_tokens=4),
            docs_dir=docs_dir,
            out_dir=tmp_path / "indexes",
            providers_config_path=_providers_config(tmp_path),
            tokenizer=OfflineTokenizer(),
            embedder=embedder,
        )
    assert embedder.calls == []


def test_load_documents_wraps_os_error_on_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, _build_document(["alpha beta"]))

    def unreadable(path: Path) -> Any:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("rag_eval.pipeline.index.load_canonical_document", unreadable)

    with pytest.raises(
        IndexBuildError, match=r"invalid canonical document synthetic-doc\.json"
    ):
        load_documents(docs_dir)


def test_index_id_includes_task_type_and_pipeline_version() -> None:
    config = ChunkConfig(strategy="structure_aware", max_tokens=20, overlap_tokens=4)
    base = compute_index_id(config, "jina", "jina-test", 64, task_type="RETRIEVAL_DOCUMENT")

    assert base != compute_index_id(
        config, "jina", "jina-test", 64, task_type="RETRIEVAL_QUERY"
    )
    assert base != compute_index_id(
        config, "jina", "jina-test", 64, task_type="RETRIEVAL_DOCUMENT", pipeline_version="1"
    )
    assert base == compute_index_id(
        config, "jina", "jina-test", 64, task_type="RETRIEVAL_DOCUMENT"
    )


def test_read_manifest_accepts_legacy_manifest_without_version_fields(
    tmp_path: Path,
) -> None:
    index_dir = tmp_path / "legacy-index"
    index_dir.mkdir()
    legacy = {
        "schema_version": 1,
        "index_id": "abc123",
        "chunk_config": {
            "strategy": "structure_aware",
            "max_tokens": 450,
            "overlap_tokens": 64,
            "hard_max_table_tokens": 900,
        },
        "embedding_provider": "jina",
        "embedding_model": "jina-test",
        "dims": 64,
        "corpus_sha256": "0" * 64,
        "chunk_count": 1,
        "created_at": "2026-11-27T00:00:00+00:00",
    }
    (index_dir / "manifest.json").write_text(json.dumps(legacy), encoding="utf-8")

    manifest = read_manifest(index_dir)

    assert manifest.pipeline_version == "1"
    assert manifest.embedding_task_type == ""


def test_build_index_rolls_back_when_publish_swap_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = _FakeEmbedder()
    first = _build(tmp_path, embedder=embedder)
    original_manifest = (first.index_dir / "manifest.json").read_text(encoding="utf-8")

    real_replace = os.replace

    def failing_replace(
        source: os.PathLike[str] | str, target: os.PathLike[str] | str
    ) -> None:
        if Path(source).name.startswith(".") and not Path(source).name.endswith(".bak"):
            raise OSError("simulated rename failure")
        real_replace(source, target)

    monkeypatch.setattr("rag_eval.atomic.os.replace", failing_replace)
    with pytest.raises(IndexBuildError, match="could not publish index"):
        _build(tmp_path, embedder=embedder, force=True)

    # The previous good index survived untouched and no temp/backup litter.
    assert (first.index_dir / "manifest.json").read_text(encoding="utf-8") == original_manifest
    assert read_manifest(first.index_dir).index_id == first.index_id
    leftovers = [
        path.name
        for path in (tmp_path / "indexes").iterdir()
        if path.name.startswith(".")
    ]
    assert leftovers == []


class _CharTokenizer:
    """Counts characters so separator characters consume budget in tests."""

    def count(self, text: str) -> int:
        return len(text)

    def token_char_spans(self, text: str) -> list[tuple[int, int]]:
        return [(index, index + 1) for index in range(len(text))]


def test_c2_packing_counts_exact_slice_including_separators() -> None:
    # Two 4-char blocks sum to 8 tokens, but the packed slice is 9 chars
    # because of the newline separator; the cap must be enforced on the slice.
    document = _build_document(["aaaa\nbbbb"])
    config = ChunkConfig(strategy="structure_aware", max_tokens=8, overlap_tokens=0)

    chunks = chunk_structure_aware(document, config, _CharTokenizer())

    assert len(chunks) == 2
    assert all(chunk.token_count <= 8 for chunk in chunks)


def test_c3_index_text_stays_within_budget() -> None:
    text = (
        "# Long Section Name Here\n"
        "The device must include a cybersecurity plan before submission.\n"
        "Another sentence follows here."
    )
    document = _build_document([text], title="My Guidance Document")
    config = ChunkConfig(strategy="contextual_heading", max_tokens=30, overlap_tokens=4)

    chunks = chunk_contextual_heading(document, config, OfflineTokenizer())

    assert chunks
    for chunk in chunks:
        _assert_invariant(document, chunk)
        assert OfflineTokenizer().count(chunk.index_text) <= 30


def test_c2_single_oversized_table_row_is_split() -> None:
    # 22 whitespace tokens by itself, over the 20-token hard cap.
    row = "| " + " ".join(["x"] * 20) + " |"
    text = "# Data\n| Header |\n| --- |\n" + row
    document = _build_document([text])
    config = ChunkConfig(
        strategy="structure_aware",
        max_tokens=50,
        overlap_tokens=5,
        hard_max_table_tokens=20,
    )

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    table_chunks = [chunk for chunk in chunks if chunk.section_path == "Data"]
    assert len(table_chunks) >= 2
    tokenizer = OfflineTokenizer()
    for chunk in table_chunks:
        _assert_invariant(document, chunk)
        assert tokenizer.count(chunk.index_text) <= 20
    # The row content is fully covered across the split parts.
    joined = "".join(chunk.raw_text for chunk in chunks)
    assert joined.count("x") == 20


def test_c2_first_row_of_a_part_is_checked_against_header_plus_row() -> None:
    # Header is 10 tokens, row is 12: the row fits alone (cap 20) but
    # header + row (23) does not, so the row must be split, not emitted raw.
    row = "| " + " ".join(["y"] * 10) + " |"
    text = "# Data\n| Header |\n| --- |\n" + row
    document = _build_document([text])
    config = ChunkConfig(
        strategy="structure_aware",
        max_tokens=50,
        overlap_tokens=5,
        hard_max_table_tokens=20,
    )

    chunks = chunk_structure_aware(document, config, OfflineTokenizer())

    table_chunks = [chunk for chunk in chunks if chunk.section_path == "Data"]
    assert len(table_chunks) >= 2
    tokenizer = OfflineTokenizer()
    for chunk in table_chunks:
        _assert_invariant(document, chunk)
        assert tokenizer.count(chunk.index_text) <= 20


def test_c3_table_index_text_stays_within_hard_cap() -> None:
    # A table bigger than max_tokens but under hard_max must keep its
    # prefix + header + rows within hard_max_table_tokens in index_text.
    rows = "\n".join(f"| row{i} | {'x' * 3} |" for i in range(12))
    text = f"# Data\n| Header | Value |\n| --- | --- |\n{rows}"
    document = _build_document([text], title="My Guidance Document")
    config = ChunkConfig(
        strategy="contextual_heading",
        max_tokens=40,
        overlap_tokens=5,
        hard_max_table_tokens=60,
    )

    chunks = chunk_contextual_heading(document, config, OfflineTokenizer())

    table_chunks = [chunk for chunk in chunks if chunk.section_path == "Data"]
    assert len(table_chunks) >= 2
    tokenizer = OfflineTokenizer()
    for chunk in table_chunks:
        _assert_invariant(document, chunk)
        assert tokenizer.count(chunk.index_text) <= 60


def test_list_indexes_skips_dot_directories(tmp_path: Path) -> None:
    from rag_eval.pipeline.index import list_indexes

    good = tmp_path / "aaa"
    good.mkdir()
    manifest = {
        "schema_version": 1,
        "index_id": "aaa",
        "chunk_config": {
            "strategy": "structure_aware",
            "max_tokens": 450,
            "overlap_tokens": 64,
            "hard_max_table_tokens": 900,
        },
        "embedding_provider": "jina",
        "embedding_model": "jina-test",
        "dims": 64,
        "corpus_sha256": "0" * 64,
        "chunk_count": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    (good / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for dot_name in (".aaa.bak", ".aaa.tmp123"):
        dot = tmp_path / dot_name
        dot.mkdir()
        (dot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    listed = list_indexes(tmp_path)

    assert [m.index_id for m in listed] == ["aaa"]


# -- CLI ---------------------------------------------------------------------


def _prepare_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    document = _build_document(
        ["# Intro\nThe device must include a cybersecurity plan.\nAnother sentence."],
        title="CLI Doc",
    )
    docs_dir = tmp_path / "docs"
    _write_document(docs_dir, document)
    config = _providers_config(tmp_path)
    out_dir = tmp_path / "indexes"
    monkeypatch.setattr(
        "rag_eval.pipeline.index.default_tokenizer", lambda: OfflineTokenizer()
    )
    monkeypatch.setattr(
        "rag_eval.pipeline.index.default_embedder",
        lambda provider, config_path, texts: np.ones(
            (len(list(texts)), 64), dtype=np.float32
        ),
    )
    return docs_dir, config, out_dir


def test_cli_index_build_and_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs_dir, config, out_dir = _prepare_cli(tmp_path, monkeypatch)

    result = CliRunner().invoke(
        app,
        [
            "index",
            "build",
            "--strategy",
            "structure_aware",
            "--config",
            str(config),
            "--docs-dir",
            str(docs_dir),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    index_dirs = [path for path in out_dir.iterdir() if path.is_dir()]
    assert len(index_dirs) == 1
    manifest = json.loads((index_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunk_config"]["strategy"] == "structure_aware"

    listing = CliRunner().invoke(
        app, ["index", "info", "--out-dir", str(out_dir)], env={"COLUMNS": "250"}
    )
    assert listing.exit_code == 0, listing.output
    assert index_dirs[0].name in listing.output

    detail = CliRunner().invoke(
        app, ["index", "info", index_dirs[0].name, "--out-dir", str(out_dir)]
    )
    assert detail.exit_code == 0, detail.output
    assert "chunks" in detail.output


def test_cli_index_info_rejects_path_traversal(tmp_path: Path) -> None:
    out_dir = tmp_path / "indexes"
    out_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    manifest = {
        "schema_version": 1,
        "index_id": "outside",
        "chunk_config": {
            "strategy": "structure_aware",
            "max_tokens": 32,
            "overlap_tokens": 4,
            "hard_max_table_tokens": 900,
        },
        "embedding_provider": "jina",
        "embedding_model": "jina-test",
        "dims": 64,
        "corpus_sha256": "0" * 64,
        "chunk_count": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
        "pipeline_version": "2",
        "embedding_task_type": "",
    }
    (outside / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = CliRunner().invoke(
        app, ["index", "info", "../outside", "--out-dir", str(out_dir)]
    )

    assert result.exit_code == 1
    assert "invalid index id" in result.output
    assert "chunks" not in result.output


def test_cli_query_rejects_index_path_traversal(tmp_path: Path) -> None:
    out_dir = tmp_path / "indexes"
    out_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["query", "anything", "--index", "../outside", "--out-dir", str(out_dir)],
    )

    assert result.exit_code == 1
    assert "invalid index id" in result.output
    assert "chunks" not in result.output


def test_cli_fixed_token_defaults_to_512(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir, config, out_dir = _prepare_cli(tmp_path, monkeypatch)

    result = CliRunner().invoke(
        app,
        [
            "index",
            "build",
            "--strategy",
            "fixed_token",
            "--config",
            str(config),
            "--docs-dir",
            str(docs_dir),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    index_dir = next(path for path in out_dir.iterdir() if path.is_dir())
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunk_config"]["max_tokens"] == 512
    assert manifest["chunk_config"]["overlap_tokens"] == 64


def test_cli_rejects_unknown_strategy(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["index", "build", "--strategy", "nope"])

    assert result.exit_code == 2
    assert "strategy must be one of" in result.output


def test_cli_info_with_no_indexes(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["index", "info", "--out-dir", str(tmp_path / "none")]
    )

    assert result.exit_code == 0
    assert "no indexes" in result.output
