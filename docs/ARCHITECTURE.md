# Architecture

Status date: 2026-12-21
Reference for how **rag-eval-gate** is built: stack and pinned versions, layout,
conventions, storage schemas, core invariants, and what must not be touched.
Companion docs: [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) (roadmap),
[`HANDOFF.md`](HANDOFF.md) (current state), [`WORKFLOW_STATE.md`](WORKFLOW_STATE.md)
(history and evidence), [`../AGENTS.md`](../AGENTS.md) (hard rules).

## 1. System overview

An evals-first, CI-gated RAG pipeline over a 30-document FDA guidance corpus
(~941 pages, ~2.52M characters, 212 tables, ~516k tokens). Everything runs on
free-tier cloud APIs; there is no local ML inference. All deterministic
processing (PDF parsing, chunking, indexing, retrieval scoring, validation) is
pure CPU plus `numpy` and SQLite.

```text
data/raw/*.pdf + manifest.json        (30 verified PDFs, SHA-256 pinned)
        |  rag-eval corpus parse      (pymupdf lines + pdfplumber tables)
        v
data/processed/docs/<doc_id>.json     (CanonicalDocument: full_text + page offsets)
        |  rag-eval index build       (C1/C2/C3 chunkers -> embed -> FTS5 + vectors)
        v
data/indexes/<index_id>/              (index.sqlite + vectors.npy + manifest.json)
        |  rag-eval query             (bm25 | dense | hybrid_rrf | rerank)
        v
RetrievedChunk[] with (doc_id, page_start..page_end, start_char..end_char)

data/eval/golden_qa.jsonl             (hand-authored items; citations only)
        |  rag-eval dataset validate  (resolves quotes -> char offsets + digests)
        v
data/eval/golden_qa.resolved.json     (derived, git-ignored)
data/eval/smoke_qa_ids.json           (deterministic stratified split, git-ignored)
        |
        v
[Phase 5+] retrieval metrics -> [Phase 6+] LLM-as-judge -> [Phase 7+] CI eval gate
```

## 2. Tech stack and exact dependency versions

Managed with `uv`; `uv.lock` is the source of truth for transitive pins and CI
installs with `uv sync --frozen`. Declared floors are in `pyproject.toml`; the
**resolved versions currently installed** are below.

### Runtime (Python `>=3.11`; ruff/mypy target `py311`)

| Package | `pyproject.toml` floor | Resolved | Role |
| --- | --- | --- | --- |
| `google-genai` | `>=3.6.1` | 3.6.1 | Gemini embeddings (`gemini-embedding-2`, 768 dims) |
| `httpx` | `>=0.28.1` | 0.28.1 | HTTP client for all OpenAI-compatible + Jina APIs; `MockTransport` in tests |
| `numpy` | `>=2.0` | 2.5.5 | Vector normalization, dense similarity, `vectors.npy` |
| `pdfplumber` | `>=0.11.11` | 0.11.11 | PDF table extraction |
| `pydantic` | `>=2.14.4` | 2.14.4 | Frozen strict models + validators |
| `pydantic-settings` | `>=2.7` | 2.16.3 | `.env` + env settings (`Settings`) |
| `pymupdf` | `>=1.24,<2` | 1.28.2 | PDF text/line/geometry extraction; pinned `<2` to avoid onnxruntime/ML deps |
| `pyyaml` | `>=6.0.2` | 6.0.4 | `configs/providers.yaml`, `configs/corpus.yaml`, manifest render |
| `rich` | `>=15.0.0` | 15.0.0 | CLI tables/output |
| `tenacity` | `>=9.1.4` | 9.1.4 | Downloader retry/backoff |
| `tiktoken` | `>=0.14.0` | 0.14.0 | Token counting (`cl100k_base`) and token chunking |
| `typer` | `>=0.29.2` | 0.29.2 | CLI framework (`rag-eval`) |
| `tzdata` | `>=2026.6` (win32) | 2026.6 | Timezone data for Windows quota windows |

### Dev tooling

| Package | Floor | Resolved | Role |
| --- | --- | --- | --- |
| `ruff` | `>=0.17.6` | 0.17.6 | Lint + format rules (`E,F,I,UP,B,SIM,RUF`) |
| `mypy` | `>=1.13` | 2.4.1 | Type check (pydantic plugin) |
| `pytest` | `>=9.2.0` | 9.2.0 | Offline test suite (`--strict-markers`) |
| `types-pyyaml` | `>=6.0` | 6.0.12.20261122 | Type stubs |

### Optional (`ui` extra — local annotation workbench only)

| Package | Floor | Resolved |
| --- | --- | --- |
| `streamlit` | `>=1.67.0` | 1.67.0 |

### Build / notable transitives / CI

- Build backend: `hatchling` (`requires = ["hatchling"]`, `packages = ["src/rag_eval"]`).
- Notable transitives: `pydantic-core` 2.50.5, `pdfminer-six` 20260107,
  `pypdfium2` 5.15.2, `pillow` 13.0.0, `jsonschema` 4.26.0, `anyio` 4.16.0,
  `httpcore` 1.0.9, `h11` 0.16.0, `certifi` 2026.11.20, `jinja2` 3.1.6,
  `click` 8.5.1, `packaging` 26.3.
- CI: GitHub Actions, `ubuntu-latest`, `actions/checkout@v4`,
  `astral-sh/setup-uv@v6`; jobs `offline` (ruff, mypy, pytest, banned-dep guard)
  and `ui` (streamlit annotator tests, `--extra ui`). Python 3.11/3.12/3.13
  matrix is prepared in `chore/ci-matrix-and-docs` (PR #28, awaiting review).

### Banned dependencies (CI-enforced, never add)

`torch`, `onnxruntime`, `transformers`, `sentence-transformers`, `spacy`,
`docling`, `marker`, `unstructured`, `easyocr`, `ollama`,
`qdrant-client[fastembed]`, `ragas`, `deepeval`.

## 3. Folder structure

```text
rag-eval-gate/
├── AGENTS.md                     # mission, hard constraints, git/agent workflow
├── README.md                     # project overview, quick start, design choices
├── LICENSE, pyproject.toml, uv.lock
├── .env.example                  # variable names only (never real keys)
├── configs/
│   ├── corpus.yaml               # 30 DocumentConfig entries (doc_id, title, local_filename, sha256)
│   └── providers.yaml            # LLM chain, embeddings, rerank, quotas, base URLs, api_key_env
├── docs/
│   ├── ARCHITECTURE.md           # this file
│   ├── HANDOFF.md                # current state + runbook for future agents
│   ├── IMPLEMENTATION_PLAN.md    # phased roadmap + exit criteria
│   └── WORKFLOW_STATE.md         # chronological build log + verification evidence
├── scripts/
│   └── verify_structured_output.py  # optional live structured-output probe (needs keys)
├── src/rag_eval/
│   ├── cli.py                    # Typer entrypoint: doctor, corpus, dataset, index, query, cache-stats
│   ├── config.py                 # Settings, providers.yaml schema/loader, env expansion, https guard
│   ├── atomic.py                 # atomic_temp_path, replace_with_retry
│   ├── identifiers.py            # doc_id / sha256 normalisation
│   ├── cache/sqlite_cache.py     # embedding cache, prompt cache, quota ledger
│   ├── ingest/
│   │   ├── models.py             # CanonicalPage, CanonicalDocument (+ offset invariants)
│   │   ├── canonical_parser.py   # pymupdf lines + pdfplumber tables -> canonical JSON
│   │   ├── manifest.py           # corpus config schema, scanner, PDF verification
│   │   └── downloader.py         # local-first downloader, atomic publish, tenacity retries
│   ├── pipeline/
│   │   ├── models.py             # ChunkConfig, Chunk, IndexManifest, PIPELINE_VERSION
│   │   ├── tokenizer.py          # TiktokenTokenizer (lazy) + OfflineTokenizer
│   │   ├── chunkers.py           # C1 fixed_token, C2 structure_aware, C3 contextual_heading
│   │   ├── index.py              # build_index, compute_index_id, corpus_digest
│   │   └── retriever.py          # HybridRetriever: bm25, dense, hybrid_rrf, rerank
│   ├── evals/
│   │   ├── dataset.py            # GoldenQAItem, CitationAnchor (hand-authored schema)
│   │   └── dataset_validator.py  # quote resolution, coverage, smoke split, strict gate
│   ├── providers/
│   │   ├── llm.py                # LLMRouter: fallback, structured output, prompt cache
│   │   ├── embeddings.py         # EmbeddingClient: cache-first, provider backends (Jina, Google)
│   │   ├── rerank.py             # Jina reranker client
│   │   └── rate_limit.py         # TokenBucket, TokenBucketTPM, DailyQuota, ProviderLimiter
│   └── tools/
│       └── annotator_app.py      # optional Streamlit UI (lazy-imported, `ui` extra)
├── tests/                        # fully offline pytest suite (439 tests)
│   └── fixtures/sample_golden_qa.jsonl  # 5 schema fixtures only
└── data/                         # git-ignored except data/eval/golden_qa.jsonl
    ├── raw/                      # 30 PDFs + manifest.json (pinned by SHA-256)
    ├── processed/docs/           # 30 canonical JSON documents
    ├── indexes/<index_id>/       # index.sqlite, vectors.npy, manifest.json
    └── eval/
        ├── golden_qa.jsonl       # hand-authored source of truth (versioned)
        ├── golden_qa.resolved.json   # derived (ignored)
        └── smoke_qa_ids.json         # derived (ignored)
```

## 4. Configuration, secrets, and runtime state

- **`configs/providers.yaml`** — single source of truth for providers:
  ordered LLM fallback chain, embedding providers (fallback disabled), rerank.
  `schema_version` must be exactly `1` (bools rejected). Base URLs are coerced
  with `${VAR}` placeholders; once fully resolved, non-`https://` URLs are
  rejected (an unrelated unresolved placeholder cannot mask an `http://` URL).
- **`configs/corpus.yaml`** — 30 documents; `CorpusConfig` rejects duplicate
  local filenames (case-folded) and non-`1` schema versions; `scan-local`
  rewrites it from the canonical header (`CORPUS_HEADER`).
- **Secrets** — only from environment / `.env` via `pydantic_settings.Settings`
  (`nvidia_api_key`, `gemini_api_key`, `cloudflare_api_token`,
  `cloudflare_account_id`, `openrouter_api_key`, `jina_api_key`,
  `rag_eval_cache_path`, `rag_eval_providers_config`). Real env vars override
  `.env`. Providers declare `api_key_env`; keys never enter YAML or git, and
  `doctor` prints `yes`/`no`, never a value.
- **Configured providers (2026-12-21)** — LLM order: `nvidia_super`
  (`nvidia/nemotron-3.5-super-vl-120b-a12b`, 35 rpm / 9000 rpd, `json_schema`),
  `nvidia_ultra` (`nvidia/nemotron-3-ultra-550b-a55b`, 35/9000, `none`),
  `cloudflare_gpt_oss` (`@cf/openai/gpt-oss-120b`, 60/500, `json_schema`),
  `openrouter_free` (`openrouter/free`, 20/50, `none`). Embeddings (fallback
  off): `jina` `jina-embeddings-v5-text-nano` (768 dims), `google`
  `gemini-embedding-2` (768 dims). Rerank: `jina` `jina-reranker-v3.5` (top_n 10).
  Gemini **chat** providers were deliberately removed (unpublished/strict free
  quotas); Groq is geo-blocked. `configs/providers.yaml` is authoritative.
- **Runtime state** — `.cache/rag_eval.sqlite3` (default `rag_eval_cache_path`).

## 5. Data models and database schemas

### 5.1 Canonical document (`data/processed/docs/<doc_id>.json`)

`CanonicalDocument` (frozen, `extra="forbid"`): `doc_id` (≤80 chars),
`title`, `source_url?`, `effective_date?`, `sha256`, `page_count`,
`table_count`, `token_count`, `full_text`, `pages[]`.
`CanonicalPage`: `page_num` (≥1), `start_char`, `end_char`, `text`,
`table_count`. Pages are joined in `full_text` by exactly `"\n\n"`.

### 5.2 Cache database (`.cache/rag_eval.sqlite3`)

Thread-safe `SqliteCache`, `WAL` journal, `synchronous=NORMAL`. DDL:

```sql
CREATE TABLE IF NOT EXISTS embedding_cache (
    content_sha256 TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    dims           INTEGER NOT NULL,
    vector         BLOB NOT NULL,          -- float32 little-endian, dims * 4 bytes
    created_at     TEXT NOT NULL,
    PRIMARY KEY (content_sha256, model_id, dims)
);

CREATE TABLE IF NOT EXISTS llm_responses (
    prompt_sha256   TEXT NOT NULL,
    target          TEXT NOT NULL,
    provider_used   TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    model_used      TEXT NOT NULL,
    content         TEXT NOT NULL,
    usage_tokens    INTEGER NOT NULL,
    latency_ms      INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (prompt_sha256, target, provider_used, requested_model)
);

CREATE TABLE IF NOT EXISTS quota_usage (
    provider    TEXT NOT NULL,
    window_date TEXT NOT NULL,             -- YYYY-MM-DD in provider's rpd_timezone
    used        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (provider, window_date)
);
```

Behavioral notes: `requested_model` is added in place to older prompt caches
(`_migrate_llm_cache`); corrupt/truncated/wrong-size embedding BLOBs are treated
as cache misses; `try_consume_quota` is a single atomic upsert guarded by
`WHERE used < ?` and refuses non-positive limits; `release_quota` floors at 0.

### 5.3 Index artifacts (`data/indexes/<index_id>/`)

`index.sqlite`:

```sql
CREATE TABLE chunks (
    chunk_id       TEXT PRIMARY KEY,       -- "{doc_id}:{index:04d}"
    doc_id         TEXT NOT NULL,
    chunk_strategy TEXT NOT NULL,          -- fixed_token|structure_aware|contextual_heading
    chunk_index    INTEGER NOT NULL,
    start_char     INTEGER NOT NULL,
    end_char       INTEGER NOT NULL,
    page_start     INTEGER NOT NULL,
    page_end       INTEGER NOT NULL,
    section_path   TEXT NOT NULL,
    raw_text       TEXT NOT NULL,
    index_text     TEXT NOT NULL,
    token_count    INTEGER NOT NULL
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    index_text, section_path, doc_id,
    tokenize='unicode61 remove_diacritics 2',
    content='chunks', content_rowid='rowid'
);
-- rebuilt after bulk insert: INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')
```

`vectors.npy`: L2-normalised `float32` matrix `(chunk_count, dims)`, row-aligned
to `chunks ORDER BY rowid`; finite and non-zero. `manifest.json`
(`IndexManifest`): `schema_version=1`, `index_id`, `chunk_config`,
`embedding_provider`, `embedding_model`, `dims`, `corpus_sha256`, `chunk_count`,
`created_at`, `pipeline_version`, `embedding_task_type`.

- `PIPELINE_VERSION = "4"`.
- `ChunkConfig` defaults: `max_tokens=450`, `overlap_tokens=64`,
  `hard_max_table_tokens=900` (best effort: an oversized table header is emitted
  whole and `index_text` overshoots; rows are never dropped/reordered).
- Strategies: **C1** `fixed_token` (token windows from tiktoken spans), **C2**
  `structure_aware` (heading/paragraph/table structure), **C3**
  `contextual_heading` (C2 spans + `[Document: … | Section: … | Effective: …]`
  prefix in `index_text`). C3 subtracts prefix tokens from both `max_tokens` and
  `hard_max_table_tokens` (floor of 1 token), bounds the section path to its
  deepest 80 characters, and clamps overlap to half the content budget; its
  spans/`raw_text` match C2 only while the prefix does not change the splits.
- `index.sqlite`, `vectors.npy`, `manifest.json` are staged in a temp sibling
  directory and swapped in with a backup rollback on failure.

### 5.4 Golden QA (`data/eval/golden_qa.jsonl`, one JSON object per line)

`GoldenQAItem` fields: `qa_id`, `question`, `reference_answer`, `category`
(`single_fact`, `tabular_numeric`, `multi_hop`, `conditional_policy`,
`unanswerable`), `unanswerable: bool`, `difficulty` (`easy|medium|hard`),
`citations: CitationAnchor[]`, `notes`. `CitationAnchor`: `doc_id`, `page_num`,
`evidence_quote`, plus resolution-filled optional fields `start_char`,
`end_char`, `page_end`, `doc_text_sha256`. Never `chunk_id`.

Validator (`dataset_validator.py`): resolves each quote uniquely on the cited
page (exact, then whitespace-flexible regex; cross-page spans allowed; ambiguity
rejected with a longer-quote suggestion; wrong page diagnosed). Rejects anchors
whose stored `doc_text_sha256` differs from the current canonical document.
Strict gate: `MIN_ITEMS = 100`, `MIN_PER_CATEGORY = 3`, plus per-document
coverage (`MIN_PER_DOC = 3` answerable items whose primary/first citation
targets each canonical document).
Smoke split: deterministic stratified (`seed=42`), default 15 items.

### 5.5 Provider request/trace records

`LLMResult` (content, usage_tokens, latency_ms, provider_used, model_used,
cache_hit, parsed), `ProviderFailure` (provider, reason, status_code),
`AcquireOutcome` (allowed, reason), `RetrievedChunk` (chunk identity, offsets,
pages, section_path, raw_text, index_text, score).

## 6. Core invariants (and where they are enforced)

| # | Invariant | Enforcement |
| --- | --- | --- |
| 1 | **Page offsets are exact:** `full_text[page.start_char:page.end_char] == page.text`; pages numbered contiguously from 1; `page_count == len(pages)`; `table_count == Σ page.table_count`; first page starts at 0; inter-page gap is exactly `"\n\n"`; last page ends at `len(full_text)`; `full_text` is UTF-8 encodable | `CanonicalDocument` model validator (`ingest/models.py`) |
| 2 | **Chunk offsets are exact:** `raw_text == full_text[start_char:end_char]`; `len(raw_text) == end_char - start_char`; `page_end >= page_start` | `Chunk` validator + chunker tests (C1/C2/C3) |
| 3 | **Citation invariance:** golden items reference `(doc_id, page_num, evidence_quote)` only; resolved spans derived from canonical `full_text`; ambiguous matches rejected; stale `doc_text_sha256` rejected | `evals/dataset.py`, `dataset_validator.resolve_citation` |
| 4 | **Deterministic index identity:** `index_id = sha256(canonical_json({strategy, max_tokens, overlap_tokens, hard_max_table_tokens, embedding_provider, embedding_model, dims, task_type, pipeline_version}))[:16]`; `corpus_sha256 = corpus_digest(docs)` covers doc_id, full_text SHA-256, title, effective_date, page geometry | `pipeline/index.py`; freshness skip requires both IDs + all 3 artifacts |
| 5 | **One vector space per index:** manifest pins provider/model/dims/task_type; retriever builds the embedder from the manifest and rejects mismatched provider/model/dims | `retriever._make_embedder`, `_embed_query` |
| 6 | **Vectors are queryable:** `float32`, row-aligned to chunks, finite (no NaN/Inf), non-zero (zero-norm rows rejected), L2-normalised | `index._normalise_vectors`; `EmbeddingClient` zero-norm guard |
| 7 | **Cache keys:** embeddings by `(content_sha256, model_id, dims)`; LLM prompts by `(prompt_sha256, target, provider_used, requested_model)` with effective params/schema hashed; corrupt entries are misses | `cache/sqlite_cache.py`, `providers/llm.py` |
| 8 | **Quota before network:** atomic reservation per `(provider, window_date)`; non-positive limits refused; slot returned on transport error / 429 / 401 / 403, kept on 5xx (deliberate) | `cache/sqlite_cache.py`, `providers/rate_limit.py` |
| 9 | **Atomic publication:** temp file/dir + `os.replace` retried on transient Windows locks; index publish keeps a backup for rollback; stale canonical outputs removed on parse failure | `atomic.py`, `pipeline/index.py`, `ingest/downloader.py`, `cli.py` |
| 10 | **No local ML / no eval frameworks:** banned-dep guard in CI; only numpy + SQLite FTS5 + CPU PDF libs | `.github/workflows/ci.yml`, `AGENTS.md` |
| 11 | **Offline tests:** all HTTP through `httpx.MockTransport`; tokenizer/embedder injectable; no credentials needed | `tests/` (offline suite) |
| 12 | **Derived outputs ignored:** `golden_qa.resolved.json`, `smoke_qa_ids.json` are git-ignored; only `golden_qa.jsonl` is versioned | `.gitignore` |
| 13 | **Golden data is hand-authored:** no agent generation; only 5 schema fixtures in `tests/fixtures/` | `AGENTS.md` |
| 14 | **Secrets never in YAML/git:** `api_key_env` indirection; CLI prints `yes`/`no` | `config.py`, `cli.py` |
| 15 | **Strict schema versions:** providers and corpus configs accept only `schema_version == 1` (bools rejected); manifest defaults for old fields can never match a fresh `index_id` | `config.py`, `ingest/manifest.py`, `pipeline/models.py` |
| 16 | **HTTPS when resolved; placeholder-aware guards:** unresolved `${VAR}` is tracked; once resolved, non-https base URLs are rejected | `config.py` |

## 7. Coding conventions

- **Language/version:** Python 3.11+ (`from __future__ import annotations`,
  `X | None`, builtin generics, `strict=` zips, `datetime.now(UTC)`).
- **Lint/format:** ruff with `select = ["E","F","I","UP","B","SIM","RUF"]`,
  `line-length = 100`, `target-version = "py311"`; only `B008` ignored in
  `src/rag_eval/cli.py` (Typer defaults). Keep `ruff check src tests scripts`
  clean.
- **Types:** mypy with the pydantic plugin, `python_version = 3.11`; overrides
  `ignore_missing_imports` for `pdfplumber.*`, `pymupdf.*`, `tiktoken.*`,
  `streamlit.*`. Type hints on all public functions; avoid `# type: ignore`
  and `noqa` in `src/` (currently none).
- **Models:** Pydantic v2, `ConfigDict(frozen=True, extra="forbid")`, `Field`
  bounds, `field_validator`/`model_validator(mode="after")` raising clear
  `ValueError`s; declarative `str_strip_whitespace` + `min_length=1` where used.
- **Errors:** module-specific exception classes (`ConfigError`, `ManifestError`,
  `IndexBuildError`, `RetrievalError`, `EmbeddingError`, `RerankError`,
  `LLMError`/`AllProvidersFailed`, `DatasetError`); CLI catches and prints
  `FAIL …` with an operator hint and exits non-zero (never a traceback).
- **Files/encoding:** `pathlib.Path`; explicit `encoding="utf-8"`, JSON written
  with `newline="\n"`; atomic writes through `atomic.py` helpers.
- **Tests:** pytest (`testpaths = ["tests"]`, `--strict-markers`), fully
  offline, synthetic PDFs via pymupdf in `tmp_path`, no skips/xfails, no
  network, no credentials.
- **CLI:** Typer (`rag-eval = "rag_eval.cli:main"`) + Rich output; sub-apps
  `corpus`, `dataset`, `index`, plus top-level `doctor`, `query`, `cache-stats`.
- **Comments/docstrings:** explain *why* (constraints, edge cases), not *what*;
  no TODO/FIXME/HACK left in `src/`.
- **Git:** Conventional Commits (`<type>(<scope>): <imperative>` ≤72 chars),
  atomic commits, explicit `git add <path>`, never `git add -A`, never commit
  directly to `main`, never bypass hooks, `git --no-pager` on read commands,
  commit messages via repeated `-m` flags.

## 8. Do-not-touch rules

### Hard boundaries

- **`data/raw/`** (30 PDFs + `manifest.json`) — pinned by SHA-256; never edit
  or replace by hand. Add/verify through `rag-eval corpus scan-local` /
  `corpus download`. Never invent `source_url` values.
- **`data/processed/docs/`** — generated artifacts; never hand-edit. Regenerate
  with `rag-eval corpus parse` (atomic replace; stale outputs removed).
  Re-parsing is a corpus-level operation: re-validate golden QA afterwards.
- **`data/indexes/`** — never hand-edit `index.sqlite`, `vectors.npy`, or
  `manifest.json`; rebuild via `rag-eval index build`. Only pipeline-4 indexes
  are valid: `0354ac553cba927f` (fixed_token, 1,159 chunks),
  `d76abf3f5f6b4343` (structure_aware, 2,055), `a131a67eb4860942`
  (contextual_heading, 2,124). Stale pipeline-3 directories must be deleted,
  never reused.
- **`data/eval/golden_qa.jsonl`** — hand-authored source of truth. Never
  generate/synthesize items with a model, never auto-reformat, never add
  `chunk_id`; edit via the annotator or careful manual edits, then
  `dataset validate`. Do not commit derived `golden_qa.resolved.json` /
  `smoke_qa_ids.json`.
- **`.env`** — local secrets only; never print, commit, or copy values into
  YAML. `.env.example` lists variable names only.
- **`uv.lock`** — never hand-edit; change dependencies with `uv add` / `uv
  remove` / `uv lock`. `uv sync --frozen` is used in CI.
- **`.github/workflows/`** — review-protected; only touch with explicit scope.

### Behavioral boundaries (do not "fix" without a decision)

- Do **not** add any banned dependency or local ML inference.
- Do **not** change `PIPELINE_VERSION` without rebuilding all three indexes and
  recording it in `WORKFLOW_STATE.md`.
- Do **not** change an existing index's embedding provider/model/dims in place;
  a change yields a new `index_id` and requires a rebuild.
- Do **not** re-parse the corpus or rebuild indexes during golden-QA authoring
  (offset stability is the point of citation invariance).
- Do **not** run `git reset --hard`, `git clean -fd`, `git checkout -- .`,
  `git restore .`, force-pushes, or `git branch -D` without explicit approval;
  never alter git config or amend/rebase pushed shared history.
- Do **not** bypass hooks (`--no-verify`, `SKIP`, `HUSKY=0`, `LEFTHOOK=0`).
- Deliberate design decisions to preserve: 5xx responses keep their quota slot;
  `_usage_token_count` treats non-positive/unusable values as 0 and falls back
  to prompt+completion; Gemini chat providers stay out of the chain; `pymupdf`
  stays `<2`; `hard_max_table_tokens` is best-effort for oversized headers;
  nested ruled-grid table dedup is deferred pending corpus study.

## 9. Provider architecture (summary)

- **LLM router (`providers/llm.py`):** ordered fallback across configured
  providers; for Pydantic requests, capability-rank `json_schema` >
  `json_object` > prompt-embedded schema; retries with jittered exponential
  backoff; `Retry-After` longer than backoff cap fails over instead of sleeping;
  explicit 3xx/401/403/429 handling; prompt cache probed per candidate; think
  tags/fences/prose-wrapped JSON sanitised before validation; strict JSON
  schema closure (`additionalProperties: false`, all properties required).
- **Embeddings (`providers/embeddings.py`):** cache-first, single vector space,
  fallback opt-in (re-embeds whole batch through fallback if enabled); batching
  capped per backend (Jina 32, Gemini 1); TPM token-bucket pacing when `tpm`
  configured; 429 token/minute cooldown; per-item partial caching.
- **Rerank (`providers/rerank.py`):** Jina reranker over `index_text`, returns
  hits sorted by score, out-of-range indices rejected.
- **Rate limiting (`providers/rate_limit.py`):** in-process token buckets +
  persisted daily quota; window frozen at acquire so a release after midnight
  refunds the charged day; `ProviderLimiter` refunds on interrupt.

## 10. CLI surface

```text
rag-eval doctor [--live] [--target llm|embeddings|rerank]
rag-eval cache-stats
rag-eval corpus scan-local | download | parse | stats
rag-eval dataset validate [--strict] | stats
rag-eval index build | info
rag-eval query "<query>" --mode bm25|dense|hybrid_rrf|rerank [--top-k N]
```

## 11. Change playbooks

- **Chunker/tokenizer behavior change:** bump `PIPELINE_VERSION` in
  `pipeline/models.py` → rebuild all 3 indexes (`rag-eval index build`) →
  smoke-query (`hybrid_rrf`, `rerank`) → update `WORKFLOW_STATE.md`.
- **Corpus change (add/rename PDF):** place PDF in `data/raw/` →
  `corpus scan-local` → `corpus download` (verify) → `corpus parse` →
  rebuild indexes → `dataset validate` (document coverage) → update docs.
- **Embedding model/dims change:** update `configs/providers.yaml`, re-verify
  via `doctor`, rebuild indexes (new `index_id`), confirm retriever identity
  checks pass; citations stay valid (citation invariance) but re-validate.
- **Provider change:** edit YAML quota/model fields only after live
  verification; keys stay in env; run `doctor` and `pytest`.
- **Golden QA edit:** annotator → `dataset validate` → commit only
  `golden_qa.jsonl`.

## 12. Known limitations / accepted debt

- `HybridRetriever.close()` sets `_closed` first but a raising
  `SqliteCache.close()` would skip later cleanup steps (low risk; cleanup is
  defensive only).
- `_usage_token_count` cannot distinguish a legitimate `total_tokens: 0` from a
  missing field (falls back to prompt+completion).
- `hard_max_table_tokens` is best-effort when a table header alone exceeds it.
- Nested ruled-grid table dedup in parsing remains deferred pending corpus-level
  investigation (no parser changes without evidence).
- No retrieval metrics / judge / eval gate yet (see `IMPLEMENTATION_PLAN.md`).
- Python 3.11–3.13 CI matrix awaits PR #28 review.
