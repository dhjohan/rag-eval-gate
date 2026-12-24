# Workflow State

## Phase 0 — Foundation: COMPLETE

Status date: 2026-11-22

Scope was limited to the foundation layer: project skeleton, typed provider
configuration, SQLite caches, free-tier provider clients, the `rag-eval doctor`
command, and an offline test suite. No corpus ingestion, chunking, retrieval,
metrics, or dashboards were implemented.

## Delivered

| Area | File | Notes |
| --- | --- | --- |
| Packaging | `pyproject.toml`, `uv.lock` | Python >= 3.11, hatchling, ruff + pytest |
| Config schema | `src/rag_eval/config.py` | Pydantic v2, frozen models, `extra="forbid"` |
| Provider catalog | `configs/providers.yaml` | Single source of truth for models and quotas |
| Cache | `src/rag_eval/cache/sqlite_cache.py` | Embedding cache, prompt cache, quota table |
| Throttling | `src/rag_eval/providers/rate_limit.py` | Token bucket, daily quota, jittered backoff |
| LLM router | `src/rag_eval/providers/llm.py` | Ordered fallback, structured output, cache |
| Embeddings | `src/rag_eval/providers/embeddings.py` | Gemini + Jina, cache-first, single vector space |
| Rerank | `src/rag_eval/providers/rerank.py` | Jina reranker client |
| CLI | `src/rag_eval/cli.py` | `doctor`, `cache-stats` |
| CI | `.github/workflows/ci.yml` | Offline gate + banned-dependency guard; mypy type check on push/PR |
| Tests | `tests/` | 96 offline tests at Phase 0 (the suite has grown since) |

## Provider catalog verification (2026-11-22)

Every model ID below was checked against a live catalog, not documentation
prose:

- NVIDIA NIM: `GET https://integrate.api.nvidia.com/v1/models` (33 entries).
- Gemini: `aistudio.google.com/docs/models/*` plus the pricing free-tier table.
- Cloudflare: Workers AI model pages and the pricing paid-model list.
- OpenRouter: `GET https://openrouter.ai/api/v1/models`, filtered to zero price.
- Jina: `docs.jina.ai/llms.txt` (model roster and dimension ladder).

### Corrections applied to the earlier draft

| Earlier assumption | Verified reality | Resolution |
| --- | --- | --- |
| `meta/llama-3.3-70b-instruct` on NIM | Not in the live catalog | Removed |
| `moonshotai/kimi-k3.1-pro` as the NIM judge | Exists, but retired by request | Replaced with `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| NIM also serves DeepSeek / GPT-OSS / Qwen | None of these appear in `/v1/models` | Not used |
| NIM limits are 30 RPM / 1000 RPD | Published as 40 RPM / 10,000 RPD | Config uses 35 / 9000 |
| `gemini-4-hydrogen` is paid-only | Free of charge | Kept in the chain |
| `gemini-4-carbon` / `gemini-4-neon` are free | Both paid-only | Excluded |
| Gemini accepts `reasoning_effort="none"` | Thinking cannot be disabled on Gemini 3/4 | Minimum `low` |
| `jina-embeddings-v5-text-small` truncates to 768 | Ladder is 32/64/128/256/512/1024 | Switched to `-nano` (native 768) |
| Embeddings use `gemini-embedding-001` | `gemini-embedding-2` is current, 128-3072 dims | Uses `gemini-embedding-2` at 768 |
| `jina-reranker-v3` | `jina-reranker-v3.5` is current | Upgraded |
| Cloudflare `glm-5.3-flash` / Kimi are free | Explicitly paid-only | Uses `@cf/openai/gpt-oss-120b` |

Follow-up decision: the Gemini **chat** providers were later removed from
`configs/providers.yaml` entirely. Their free-tier RPM/RPD are per-project,
unpublished, and judged too strict for this workload, so only the Gemini
**embedding** provider remains. The `gemini-4-*` rows above record the catalog
check, not the current chain.

### Deliberately unverified

Two capabilities are marked as unproven in `configs/providers.yaml` comments and
must be confirmed against the live services before they are trusted:
`structured_output: json_schema` for `nvidia_super` ("UNVERIFIED against live NIM
docs") and for `cloudflare_gpt_oss` ("schema-valid; live compliance unverified").

Gemini chat quotas no longer need confirming because Gemini chat is not
configured. The Gemini embedding provider carries no `rpm`/`rpd`/`tpm` values, so
there is no guessed quota in the file to verify.

## Design decisions worth remembering

1. **Quota is enforced, not documented.** `quota_usage` is persisted per
   `(provider, window_date)` and checked *before* a request is spent. A provider
   that is out of budget is skipped, not failed.
2. **Structured output is capability-ranked.** `structured_output` is an enum
   (`json_schema` / `json_object` / `none`). For Pydantic requests the router
   tries `json_schema` providers first, then `json_object`, then prompt-embedded
   schema, so `nvidia_ultra` (no `response_format`) is never chosen over a
   schema-capable provider.
3. **The prompt cache is keyed by the requested model, not the routed one.**
   `(prompt_sha256, target, provider_used, requested_model)` identifies an entry,
   while `model_used` records which model actually answered and is replayed on a
   hit. This keeps `openrouter/free` cacheable without letting a configured
   model change reuse stale output. Databases created before `requested_model`
   existed are migrated in place on open.
4. **Embedding fallback is opt-in.** Mixing providers would mix vector spaces,
   so `fallback_enabled: false` means only the first provider is used. When
   enabled, the *entire* batch is re-embedded by the fallback provider.
5. **Secrets never enter YAML.** Providers declare `api_key_env`; the CLI prints
   `yes`/`no`, never a key value.

## Verification evidence

```
$ python -m uv run ruff check src tests
All checks passed!

$ python -m uv run pytest -q
96 passed in 0.86s
```

The suite runs fully offline: every HTTP interaction goes through
`httpx.MockTransport`, and the Google SDK is replaced by an injected stub. No
provider environment variables are required.

Banned-dependency check (`uv pip list`): no `torch`, `onnxruntime`,
`transformers`, `sentence-transformers`, `spacy`, `docling`, `marker`,
`easyocr`, `ollama`, `ragas`, or `deepeval`. Vector math uses `numpy` only.

CLI smoke test (no credentials present):

```
$ python -m uv run rag-eval doctor
...
FAIL  no usable LLM provider        # exit 1, as intended
```

With `NVIDIA_API_KEY` and `CLOUDFLARE_ACCOUNT_ID` set, the same command exits 0
and reports `nvidia_super` / `nvidia_ultra` as `ready`.

## Tooling notes

- `uv` was absent from the machine; installed with
  `python -m pip install --user uv` (uv 0.13.9).
- `uv.lock` is committed so CI can run `uv sync --frozen`.

## Not done (deliberately)

- No corpus ingestion, PDF parsing, chunking, or index building.
- No retrieval metrics, golden QA generation, or LLM-as-judge evaluator.
- No `gemini-embedding-2` batch path: the client embeds one chunk per call
  because the model aggregates multi-input requests into a single vector.
- No live provider smoke test has been run, because no API keys are available in
  this environment.

## Phase 1 — Sprint 2A: corpus manifest & PDF acquisition: COMPLETE

Status date: 2026-11-22

Scope was limited to *getting real PDFs onto disk and proving what they are*.
No PDF parsing, chunking, retrieval, metrics, or golden QA work was started.

FDA's Excel export lists documents but does not expose raw PDF URLs, so a
config-only downloader would have nothing to download. Sprint 2A therefore ships
a local-first scanner that turns hand-downloaded PDFs into manifest entries.

## Delivered

| Area | File | Notes |
| --- | --- | --- |
| Corpus schema | `configs/corpus.yaml` | Started as `documents: []` with a commented placeholder; later populated (see the corpus sections below) |
| Manifest schema + scanner | `src/rag_eval/ingest/manifest.py` | Pydantic models, YAML renderer, `scan_local_pdfs`, PDF verification |
| Downloader | `src/rag_eval/ingest/downloader.py` | Local-first, atomic `.tmp` publish, tenacity retries, always-written manifest |
| Package exports | `src/rag_eval/ingest/__init__.py` | Public surface only |
| CLI | `src/rag_eval/cli.py` | `corpus scan-local`, `corpus download`; Rich summary tables |
| Tests | `tests/test_downloader.py` | 29 offline cases, `httpx.MockTransport` + `tmp_path` |
| Dependencies | `pyproject.toml`, `uv.lock` | `rich` and `tenacity` promoted from transitive to direct; `mypy` and `types-PyYAML` added as dev deps |

## Code review fixes applied (post-Sprint 2A)

The full code review (10 correctness, 3 efficiency, 4 style/tooling fixes) was applied to both Phase 0 and Sprint 2A:

| # | Area | Fix |
|---|------|-----|
| C1 | `providers/embeddings.py` | Wrap `response.json()` / `item["embedding"]` in `EmbeddingError` so a non-JSON 200 triggers retry/fallback instead of crashing |
| C2 | `providers/rerank.py` | Wrap `response.json()` / malformed payload in `RerankError` |
| C3 | `ingest/manifest.py` | Case-insensitive PDF discovery (`iterdir()` + `suffix.lower() == ".pdf"`) so `.PDF` is found on Linux CI as well as Windows |
| C4 | `providers/llm.py` | Include effective `cfg.max_tokens` / `cfg.reasoning_effort` in `prompt_hash` so config changes don't replay stale cache |
| C5 | `providers/llm.py` | `_parse_structured` salvage via `json.JSONDecoder().raw_decode` (handles trailing prose braces) |
| C6 | `providers/llm.py` | Release quota on 429 before retrying (one throttled call no longer burns N daily slots) |
| C7 | `cache/sqlite_cache.py` | `try_consume_quota` is now a single atomic upsert guarded by `WHERE used < ?` |
| C8 | `providers/embeddings.py` | Reuse one backend across retries; per-item `on_vector` callback caches partial progress on mid-batch failure |
| C9 | `providers/embeddings.py` | Deduplicate duplicate texts within a batch before calling the backend |
| C10 | `providers/llm.py` | Replace `\x3c`/`\x3e` regex with literal `<think>` / `</think>` tags |
| E1 | `providers/embeddings.py` | Backend built once per provider call, reused across retries (no repeated TLS handshake) |
| E2 | `providers/embeddings.py` | Duplicate batch inputs embedded once |
| E3 | `ingest/downloader.py` | Lazy HTTP client (zero sockets on local-only runs); `%PDF-` checked on the first streamed chunk; hashed while streaming |
| S1 | `ingest/manifest.py` | `try/finally` `.tmp` cleanup in `write_corpus_config` / `write_manifest` |
| S2 | `providers/llm.py` | `google-genai` client created with configured `timeout_s` |
| S3 | `tests/` | Moved `RecordingBackend` + `test_embedding_retry_after_transport_error` into `tests/test_embeddings.py`; deduped the copy in `test_llm_router.py` |
| S4 | `ci.yml` | Added `mypy` type-check step; Python pinned to 3.12 |

## Follow-up `llm.py` review fixes

A second, focused review of `providers/llm.py` found edge cases and one broken regex. All are fixed:

| # | Area | Fix |
|---|------|-----|
| L1 | `_parse_structured` | **Critical:** the `<think>` regex was `r" thinking.*?</think>"` (space + "thinking"), so tags were never stripped. It is now `r"<think>.*?</think>"`, plus a stray-closing-tag rule for models that omit the opening tag |
| L2 | `generate` | A cached entry that fails `_parse_structured` no longer aborts the probe; remaining providers' caches are checked before the network |
| L3 | `_try_provider` | Latency now uses the injected `self._clock()` instead of `time.perf_counter()` |
| L4 | `_strict_json_schema` | No longer rewrites `default` / `examples` / `const` / `enum` data, and preserves a schema-valued `additionalProperties` (free-form map field) |
| L5 | `_extract_content` | Multipart chunks whose `text` is `None` are skipped instead of raising `TypeError` |
| L6 | `_try_provider` | Non-object `usage` (`[]`, `"n/a"`, …) no longer raises `AttributeError` |
| L7 | `_build_payload` | Schema instruction merges into an existing leading system message instead of creating two consecutive system turns |
| L8 | `_try_provider` | `base_url.rstrip("/")` before joining `/chat/completions`; explicit 3xx handling (redirects fail over instead of being parsed as JSON) |
| L9 | `generate` | Candidate order and prompt hashes are computed once per call, not twice |
| L10 | `_try_provider` | `Retry-After` longer than `backoff_cap_s` now fails over immediately instead of sleeping and retrying a throttled endpoint |
| L11 | `_prompt_hash` | Includes `cfg.structured_output`, so switching a provider from `none` to `json_schema` invalidates the cache |
| L12 | `_parse_structured` | Fenced-code extraction now handles any language tag (e.g. `json5`) and unclosed fences |
| L13 | `_error_snippet` | Slices the response body before splitting to avoid materialising a huge payload |

Deliberately unchanged: 5xx responses still keep their quota slot. The provider saw and counted the request, and the existing test pins that decision. 429 / 401 / 403 / transport errors continue to release the slot.

## Follow-up `ingest/` review fixes

A review of `ingest/manifest.py` and `ingest/downloader.py` found corpus-integrity and HTTP edge cases. Fixes 1-7 were applied; 8-9 were postponed.

| # | Area | Fix |
|---|------|-----|
| I1 | `CorpusConfig` | Validates that no two documents resolve to the same local PDF (case-folded), so a config cannot silently point two entries at one file |
| I2 | `CorpusConfig` | `schema_version` is `Literal[1]` plus a before-validator that also rejects `True`/`False` and any value other than `1` |
| I3 | `_unique_slug` | Suffix length is accounted for dynamically, so `-1000` cannot push a slug past the 80-character `doc_id` limit |
| I4 | `load_corpus_config` | Wraps `OSError` / `UnicodeDecodeError` in `ManifestError` instead of leaking raw exceptions |
| I5 | `PdfDownloader._attempt` | Explicit guard for `204` / non-2xx statuses, with a clear "unexpected HTTP N" message instead of a misleading WAF-page error |
| I6 | `verify_pdf_file` / `_verify_streamed` | Boundary is now `size < MIN_PDF_BYTES` (a 1024-byte file passes); error text says "at least"; `head[:8]` simplified to `head` |
| I7 | `download_corpus` | Exposes `timeout_s` and passes it through to `PdfDownloader` |

Postponed: honoring `Retry-After` in tenacity's downloader wait, retrying non-timeout `httpx.TransportError` mid-stream, and concurrent temp-file safety.

## Design decisions worth remembering

1. **Local-first is structural, not conditional.** `PdfDownloader.process`
   verifies an existing file and returns before any client is constructed, so a
   fully local run makes exactly zero HTTP requests (asserted in the tests).
2. **Verify before publish.** Downloads stream into `<name>.pdf.tmp`; magic
   bytes, the 1 KiB floor, and the optional SHA-256 are checked on the temp file
   *before* `Path.replace`. A 200-with-HTML WAF page or a truncated transfer
   therefore never leaves a `.pdf` (or a `.tmp`) behind.
3. **Only transient failures retry.** tenacity retries 429/502/503 and timeouts
   with exponential jitter. 403/404 fail immediately with the exact path the
   operator should save the file to, because FDA media endpoints reject scripted
   clients and retrying only wastes time.
4. **`scan-local` is the primary acquisition path.** It pins `expected_sha256`
   from the bytes it actually saw, so a later file replacement is detected.
   Duplicate content under a new name is skipped by hash, and colliding slugs get
   `-2` suffixes rather than overwriting an entry.
5. **The YAML header is canonical.** `scan-local` rewrites `corpus.yaml` from
   `CORPUS_HEADER` + `yaml.safe_dump`, which keeps the file readable but drops
   comments added below the header (documented in the file itself). A test pins
   the shipped file to `render_corpus_yaml([])` so header drift is caught.
6. **The manifest is always written**, including when every document fails, so a
   partial run is still auditable. Exit-code policy lives only in the CLI
   (`1` on failures unless `--allow-partial`).
7. **An empty corpus warns instead of reporting success.** `corpus download`
   prints `WARN no documents configured` when the manifest has zero entries. The
   exit code stays `0` because nothing failed; the warning prevents a
   zero-document manifest from looking like a green corpus gate.

## Verification evidence

```
$ python -m uv run ruff check src tests
All checks passed!

$ python -m uv run pytest -q
187 passed in 1.76s

$ python -m uv run mypy src tests
# clean modulo pre-existing import-untyped stub notes
```

Fully offline: every download path runs through `httpx.MockTransport`; the
local-first tests fail if the transport handler is ever invoked.

CLI smoke tests (no credentials, no network):

```
$ python -m uv run rag-eval doctor
FAIL  no usable LLM provider            # exit 1, unchanged from Phase 0

$ python -m uv run rag-eval corpus download
total 0  ok 0  failed 0
WARN  no documents configured in the corpus manifest   # exit 0, manifest written

$ python -m uv run rag-eval corpus scan-local
no PDFs found in data\raw               # exit 0
```

Banned-dependency check unchanged: no `torch`, `onnxruntime`, `transformers`,
`sentence-transformers`, `spacy`, `docling`, `marker`, `easyocr`, `ollama`,
`ragas`, or `deepeval`.

## Corpus populated (Step 4, 2026-11-24)

Twenty-two PDFs were downloaded manually into `data/raw/`. `rag-eval corpus scan-local`
registered them as **21 unique documents** (one byte-identical duplicate was skipped
by SHA-256), and `rag-eval corpus download` verified every file:

```
total 21  ok 21  failed 0
OK    corpus is ready
```

`data/raw/manifest.json` reports 21 documents, all `local_verified`, each with a
pinned SHA-256 and byte count. The entries have `local_filename` but no
`source_url` (the files were fetched by hand), so the corpus is local state and
`data/raw/` remains git-ignored.

### Corpus update (2026-11-25): 24 documents, `fda-*` ids

Three more PDFs were added and every file was renamed to a self-describing
`FDA-*.pdf` name. `configs/corpus.yaml` was rewritten with
`write_corpus_config()` so each `doc_id` and `title` comes from its filename stem
(`slugify()` + `_humanise_title()`), and `rag-eval corpus download` re-verified
the set:

```
total 24  ok 24  failed 0
OK    corpus is ready
```

Re-parsed corpus: **24 documents, 788 pages, 2,139,372 characters, 203 tables,
438,162 tokens**, `corpus_digest = 44dd1f3c02531656…`. All three chunk
strategies (`fixed_token`, `structure_aware`, `contextual_heading`) were rebuilt
against that digest.

### Corpus update (2026-11-25, later): 28 documents

Four more PDFs were added to `data/raw/` and registered with
`rag-eval corpus scan-local` (`4 added, 24 skipped`), then re-verified with
`rag-eval corpus download` (`total 28  ok 28  failed 0`):

- `fda-applying-human-factors-and-usability-engineering`
- `fda-cade-510k-guidance`
- `fda-electronic-product-user-manuals-guidance`
- `fda-rfw-technology-in-medical-devices`

Re-parsed corpus: **28 documents, 891 pages, 2,390,910 characters, 212 tables,
487,776 tokens**, `corpus_digest = 8bac41540940deba…`. Indexes rebuilt:
`fixed_token` 1,097 chunks; `structure_aware` and `contextual_heading` 1,952
chunks each; every index carries all 28 `doc_id`s.

`RFW-Technology-in-Medical-Devices.pdf` was then renamed to
`FDA-RFW-Technology-in-Medical-Devices.pdf` (identical SHA-256), so its
`doc_id`/`title` moved to `fda-rfw-technology-in-medical-devices` /
`FDA RFW Technology in Medical Devices` and every entry now follows the
`fda-*` convention. Re-parse gave `corpus_digest = d73e718ceee8e556…`; the three
indexes were rebuilt again with identical chunk counts (1,097 / 1,952 / 1,952).

### Corpus update (2026-11-29): 30 documents

Two more PDFs were registered and all 30 local files were verified:

- `fda-neonatal-safety-studies-guidance`
- `fda-physiologic-control-guidance`

Re-parsed corpus: **30 documents, 941 pages, 2,531,068 characters, 212 tables,
515,956 tokens**, `corpus_digest = e517ee82370d66d9…`. Indexes rebuilt:
`fixed_token` 1,161 chunks; `structure_aware` 2,055; `contextual_heading`
2,142; every index carries all 30 `doc_id`s.

## Phase 1 — Sprint 2B: canonical PDF parser: COMPLETE

Status date: 2026-11-24

Scope was parsing only: turn a verified PDF into a canonical JSON document with
exact page-to-character offsets. No chunking, vector index, retrieval, metrics,
or golden QA was started.

### Delivered

| Area | File | Notes |
| --- | --- | --- |
| Models | `src/rag_eval/ingest/models.py` | `CanonicalPage`, `CanonicalDocument`; frozen, `extra="forbid"`; strict offset/table/page invariants |
| Parser | `src/rag_eval/ingest/canonical_parser.py` | pymupdf line extraction + pdfplumber tables, coordinate alignment, header/footer removal, band-segmented ordering, atomic JSON |
| CLI | `src/rag_eval/cli.py` | `corpus parse`, `corpus stats` |
| Tests | `tests/test_canonical_parser.py` | 16 offline synthetic-PDF tests |
| Dependencies | `pyproject.toml`, `uv.lock` | `pymupdf>=1.24,<2`, `pdfplumber`, `tiktoken`; mypy overrides for untyped PDF libs |

### Design decisions

1. **Pure-CPU pin.** `pymupdf` 2.x pulls `pymupdf-layout` + `onnxruntime`; the
   project pins `pymupdf>=1.24,<2` (1.28.x) so no ML runtime is installed. The
   banned-dependency guard stays green.
2. **Coordinate alignment.** pymupdf text coordinates are unrotated and
   CropBox-relative; pdfplumber table boxes are MediaBox-scoped (rotated when the
   page is). The parser scales to MediaBox units, derotates (90/180/270), then
   subtracts the CropBox origin.
3. **Table exclusion is line-level.** A line is dropped when its centre is inside
   a validated table or > 50% of its area overlaps one. Captions below a table are
   preserved; cell text is never duplicated as prose.
4. **Only real tables become Markdown.** 1×1 callouts, empty tables, and sparse
   page-border rectangles are rejected. Cells are sanitized (`None -> ""`,
   whitespace collapsed, `|` escaped).
5. **Reading order is band-segmented.** A gutter is accepted only when at least
   two items sit on each side and their y-intervals overlap, so indented
   1-column lists are not split. Full-width items (titles, spanning tables)
   separate bands; within a band the left column is read before the right.
6. **Offsets are exact by construction.** Page texts are joined with `"\n\n"`
   and each page stores `full_text[start:end]`; the model validator rejects any
   document where the slice does not reproduce the page text.
7. **Token counting is injectable.** Tests pass an offline counter; the default
   `cl100k_base` tiktoken counter is constructed lazily and is only used by the
   CLI.

### Verification evidence

```
$ python -m uv run ruff check src tests
All checks passed!

$ python -m uv run mypy src tests
Success: no issues found in 25 source files

$ python -m uv run pytest -q
203 passed in 2.15s
```

All tests are offline: synthetic PDFs are written to `tmp_path` with pymupdf and
token counting is injected. The real 21-document corpus was **not** parsed in the
agent loop; the operator runs `rag-eval corpus parse && rag-eval corpus stats`.

## Phase 2 — Sprint 3A: golden QA schema + annotation workbench: COMPLETE

Status date: 2026-11-24

Scope was the golden QA *schema, validator, split generator, and a local
annotation UI*. No golden QA items were generated here (they are hand-written);
no chunking, vector index, retrieval, or metrics were started.

### Delivered

| Area | File | Notes |
| --- | --- | --- |
| Models | `src/rag_eval/evals/dataset.py` | `CitationAnchor`, `GoldenQAItem`; frozen, `extra="forbid"`, declarative `str_strip_whitespace` + `min_length=1` |
| Validator | `src/rag_eval/evals/dataset_validator.py` | Page-scoped quote resolution, whitespace-flexible regex, cross-page spans, ambiguity rejection, wrong-page suggestions, deterministic smoke split |
| Workbench | `src/rag_eval/tools/annotator_app.py` | Optional Streamlit UI, lazily imported; raw `page.text` viewer; dynamic citations; verify-alignment; JSONL upsert |
| CLI | `src/rag_eval/cli.py` | `dataset validate`, `dataset stats` |
| Fixture | `tests/fixtures/sample_golden_qa.jsonl` | 5 schema fixtures (single-fact, whitespace, multi-citation, unanswerable, tabular) |
| Tests | `tests/test_dataset_validator.py` | 24 offline tests |
| Dependencies | `pyproject.toml`, `uv.lock` | `streamlit>=1.38` only under `[project.optional-dependencies] ui`; mypy override |

### Design decisions

1. **Offsets are always true `full_text` indices.** The primary search runs on
   the page slice; the whitespace fallback is `r"\s+".join(re.escape(tok) ...)`
   run directly on `full_text[...]`, never on a separately normalized string.
2. **Cross-page spans use the combined contiguous slice**
   `full_text[page.start_char:next.end_char]`; `page_end` is set only when the
   match actually crosses the break.
3. **Ambiguity is rejected twice.** Both exact and regex matches must be unique;
   a duplicate requires a longer disambiguating quote.
4. **Models are frozen and declarative.** `str_strip_whitespace=True` plus
   `min_length=1` rejects empty fields without mutating them inside a validator.
5. **The smoke split is deterministic and stratified** (`seed=42`, round-robin
   across 5 categories, so the default 15 is 3 per category) and degrades
   gracefully when the dataset is smaller than the requested size.
6. **`dataset stats` reads `golden_qa.jsonl` directly**, so coverage is visible
   before any resolved JSON exists.
7. **The UI is an optional extra.** `streamlit` is imported only inside
   `annotator_app.main`, so CI and the core package never require it.
8. **Golden QA stays human-authored.** Only the 5-item fixture exists; the
   100–150 real items are written by the operator, not generated.

### Verification evidence

```
$ python -m uv run ruff check src tests
All checks passed!

$ python -m uv run mypy src tests
Success: no issues found in 31 source files

$ python -m uv run pytest -q
227 passed
```

Tests are fully offline: canonical documents are built in memory / `tmp_path`.

## Phase 3 — Sprint 3B-1: offset-invariant chunkers + hybrid index: COMPLETE

Status date: 2026-11-25

Scope was chunking and local index construction only. No retriever, reranker
integration, generator, or evaluation metrics/runners were started.

### Delivered

| Area | File | Notes |
| --- | --- | --- |
| Models | `src/rag_eval/pipeline/models.py` | `ChunkConfig`, `Chunk`, `IndexManifest`; frozen, `extra="forbid"` |
| Tokenizer | `src/rag_eval/pipeline/tokenizer.py` | Lazy `cl100k_base` with linear byte→char mapping; deterministic `OfflineTokenizer` for tests |
| Chunkers | `src/rag_eval/pipeline/chunkers.py` | C1 fixed token, C2 structure aware, C3 contextual heading |
| Index builder | `src/rag_eval/pipeline/index.py` | Chunk → embed → SQLite FTS5 + `vectors.npy` + manifest, atomic directory publish |
| CLI | `src/rag_eval/cli.py` | `index build`, `index info` |
| Tests | `tests/test_chunkers_and_index.py` | 27 offline cases |

### Design decisions

1. **One hard invariant everywhere.** Every chunk satisfies
   `document.full_text[start_char:end_char] == raw_text`. C2 and C3 share one
   structural pass, but C3 subtracts its context prefix from the token budget,
   so once the prefix is large enough their spans diverge (for small prefixes
   the spans and `raw_text` coincide).
2. **Byte→char mapping, not decoding.** C1 walks the tokenizer's per-token
   character spans. `TiktokenTokenizer` maps cumulative UTF-8 byte lengths from
   `decode_tokens_bytes` to codepoint boundaries (floor the start, ceil the
   end) in one linear pass, so a token that splits a multi-byte character still
   yields whole-codepoint slices.
3. **FDA-aware headings.** `section_path` recognises Markdown headings
   (`#` … `######`) and numbered regulatory headings (`I.`, `1.2`,
   `IV.A.2`), keyed by a capitalised title word to avoid false positives.
   Everything before the first heading is `Preamble`.
4. **Oversized tables split on rows.** A table over `hard_max_table_tokens`
   splits at line boundaries; part 0 keeps the header in `raw_text`, later
   parts repeat it only in `index_text`. C3 wraps that with the
   `[Document: … | Section: …]` prefix (with `| Effective: …` only when set).
5. **Page spans use interval intersection** (`page.start_char < end and
   page.end_char > start`), so the `"\n\n"` gaps between pages are handled.
6. **Deterministic index identity.** `index_id` is the first 16 hex chars of a
   SHA-256 over the chunking parameters plus provider/model/dims (and
   `hard_max_table_tokens`), so a changed config cannot silently reuse a
   stale index.
7. **Batched embedding with provider caps and TPM pacing.** All chunk
   `index_text` values go to the existing `EmbeddingClient` (cache-first,
   `task_type` supplied by the provider config, not hardcoded). The client
   splits the missing-vector batch into sub-batches no larger than
   `backend.max_batch_size` (Jina: 32, Gemini: 1), so a large corpus never
   trips Jina's per-request item cap; partial progress from earlier sub-batches
   is cached even if a later one fails. When the provider declares `tpm`, each
   sub-batch is paced by a `TokenBucketTPM` (burst ≤ 25k, ~1/8 of the budget)
   using a conservative `len(text) // 3` estimate; `rpm` adds a request-count
   bucket. A 429 whose body mentions a token/minute limit (or carries
   `Retry-After`) triggers a full ~62s cooldown instead of the short backoff.
   Vectors are re-normalised with `np.maximum(norm, 1e-12)`.
8. **Atomic publish.** Artifacts are staged in a temp sibling directory and
   renamed into place; `vectors.npy` is written through an open file handle so
   NumPy cannot append `.npy` to the temp name.

### Verification evidence

```
$ python -m uv run ruff check src tests
All checks passed!

$ python -m uv run mypy src tests
Success: no issues found in 37 source files

$ python -m uv run pytest -q
266 passed
```

Fully offline: chunking tests inject `OfflineTokenizer` and a fake embedder;
the CLI tests monkeypatch both seams. No tiktoken blob download and no network.

### Operator run completed (2026-11-25)

The three shared Jina indexes were built on the real 28-document corpus and
re-verified after each corpus change:

| Strategy | `index_id` | chunks | `corpus_sha256` |
| --- | --- | --- | --- |
| `fixed_token` | `ff4275299e33d03c` | 1,097 | `d73e718c…` |
| `structure_aware` | `9b30609ad979a497` | 1,952 | `d73e718c…` |
| `contextual_heading` | `0da95729d92fbafd` | 1,952 | `d73e718c…` |

Each index carries all 28 `doc_id`s, `vectors.npy` is `float32` with
`shape[0] == chunk_count` and `shape[1] == 768`, `chunks == chunks_fts`, and no
chunk has an empty `index_text`.

## Recent merges (2026-11-26)

| PR | Merge commit | Change |
| --- | --- | --- |
| #11 | `8627ed0` | `chore(corpus): align doc_id/title with renamed FDA files` |
| #12 | `3904ec2` | `feat(corpus): add four FDA PDFs (28 documents)` |
| #13 | `75aafe8` | `chore(corpus): rename RFW entry to fda-rfw-technology-in-medical-devices` |

All three landed through a PR whose `lint and offline tests` check was green;
`main` is branch-protected.

## Audit remediation and pipeline-4 rebuild (2026-12-17)

An audit of the parsing/chunking/annotator stack produced several fixes, landed as
five branches and integrated with the pending atomic-writes refactor + annotator
scroll work (`fix/annotator-citation-quote-matching`):

| Branch | Change |
| --- | --- |
| `fix/annotator-widget-state` | Save/Verify act on current widget state; no false discard warning |
| `fix/runtime-edge-cases` | Placeholder/URL/schema guards, cache quota, malformed-usage and manifest handling |
| `fix/chunker-budget-invariants` | C3 overlap clamp, bounded section prefix, oversized heading/table splits; `PIPELINE_VERSION = 4` |
| `fix/parser-layout-duplication` | Reading-order partition by boundary midpoint; token-counter failures wrapped |
| `chore/audit-hygiene` | CI dep guard includes `unstructured`; derived eval outputs git-ignored |

Post-merge operator steps, all re-run on 2026-12-17:

- `corpus parse`: all 30 documents re-parsed. Only `fda-computer-software-assurance`
  and `fda-pccp-ai-devices` changed; both diffs are pure de-duplication of table
  fragments the old ordering double-emitted (no unique lines lost, zero citation
  offsets moved).
- `dataset validate`: **19/19 items valid, 0 problems** (three items unresolvable
  before — `qa-gwp-004`, `qa-mdds-001`, `qa-mdds-002` — now resolve, thanks to the
  quote-normalising validator from PR #25). `smoke_qa_ids.json` re-derived
  (membership shifted).
- All three Jina indexes rebuilt at `PIPELINE_VERSION=4`: `fixed_token` 1,159
  chunks (`0354ac553cba927f`), `structure_aware` 2,055 (`d76abf3f5f6b4343`),
  `contextual_heading` 2,124 (`a131a67eb4860942`); `corpus_sha256=5c3d6af0b4959b7f…`.
  Smoke queries (hybrid_rrf and rerank) return sensible FDA cybersecurity hits.
  Stale pipeline-3 index directories were removed.
- Verification: `ruff` and `mypy` clean; `pytest -q` → **425 passed**.
- Decision (2026-12-17): `golden_qa.jsonl` is the hand-authored source of truth
  and will be versioned in the dedicated `feat/golden-qa` branch. Derived
  outputs (`golden_qa.resolved.json`, `smoke_qa_ids.json`) remain untracked.
  Because the repository is public, treat the dataset and any free-text notes as
  public material.

## Golden QA authoring: IN PROGRESS

Sprint 3A delivered the schema, validator, split generator and Streamlit
workbench. The 100–150 items themselves are hand-written and are being authored
now:

```powershell
python -m uv run --extra ui streamlit run src/rag_eval/tools/annotator_app.py
```

State of `data/eval/golden_qa.jsonl`: **19 items**, all schema-valid and
resolved (`lines 19  valid 19  resolved 19  problems 0`). `--strict` still
fails coverage: 19 items < `MIN_ITEMS = 100`, and `unanswerable` (2) is below
`MIN_PER_CATEGORY = 3`.

Current verification: `pytest -q` green; `ruff` and `mypy` clean.
The atomic-write, type-safety, and shared-identifier cleanups, plus the audit
remediation branches and the 2026-12-17 re-parse, are on `main`.

## Not done (deliberately)

- The query-side hybrid retriever and reranker are implemented and smoke-tested;
  no generator or LLM-as-judge evaluator is implemented yet.
- No golden QA items were generated by an agent; authoring is manual and
  incomplete (19 items so far).
- No `source_url` values were invented; the manual corpus is pinned by SHA-256.

## Next phase

Finish the golden QA set (`data/eval/golden_qa.jsonl`, target 120 items with an
acceptable range of 110–120, `rag-eval dataset validate --strict` green). The
query-side retriever over the built indexes is already implemented; deterministic
retrieval metrics and any LLM-as-judge work come after the golden set is complete
and validated. Metrics must not be built against a partial dataset.

## Review remediation (2026-12-21)

A two-pass code review (static + targeted probes) found and fixed:

- **Atomic writes**: `os.replace` is retried on transient Windows locks
  (`replace_with_retry` in `atomic.py`); the PDF downloader's publish uses the
  same helper instead of a bare `Path.replace`.
- **Structured output**: `_parse_structured` no longer discards valid JSON that
  merely contains a literal `</think>` inside a string (the reasoning-prefix
  stripping now requires no JSON object in the prefix).
- **Citation invariance**: `resolve_citation` now rejects anchors whose stored
  `doc_text_sha256` no longer matches the current canonical document (a stale
  digest in the resolved output is an error, not a silent overwrite).
- **Canonical parsing**: tables are not extracted on any non-zero-rotated page
  (pdfplumber reverses/permutes cells there); pymupdf text lines are kept
  instead, so citation text stays exact.
- **Corpus parse**: per-document fault tolerance (unreadable or missing PDFs and
  write failures no longer abort or leave stale canonical output); parse first,
  then atomically replace; stale output removed on failure.
- **Corpus download**: a local PDF that fails verification is re-downloaded when
  a `source_url` is configured; `scan-local` skips an unreadable PDF instead of
  aborting.
- **Index build**: zero-norm rows are rejected instead of silently persisted;
  unreadable canonical files surface as `IndexBuildError`.
- **Google embeddings**: the configured `base_url` is forwarded to the
  `google-genai` client (was silently ignored).
- **Packaging**: license metadata moves to PEP 639 (`license = "MIT"`).
- **CI**: the Python 3.11/3.12/3.13 matrix landed via PR #28
  (`chore/ci-matrix-and-docs`), so both CI jobs run across all three versions.
- **Agent docs**: `docs/IMPLEMENTATION_PLAN.md`, `docs/ARCHITECTURE.md`, and
  `docs/HANDOFF.md` capture the roadmap, system reference, and current state.

Verification: `ruff` and `mypy` clean; `pytest -q` → **439 passed**.

## Merged follow-ups (2026-12-23)

- PR #28 (`chore/ci-matrix-and-docs`): both CI jobs run on Python 3.11, 3.12,
  and 3.13; workflow state refreshed.
- PR #29 (`feat/golden-qa`): the hand-authored golden QA dataset is versioned at
  19 validated items (authoring remains in progress toward 120).
- PR #30 (`fix/review-hardening`): atomic-write retries, parser/download
  hardening, citation digest checks, zero-vector rejection, and Google base_url
  forwarding; agent docs and README updated.

Verification for this branch: `ruff` and `mypy` clean; `pytest -q` green.

## Audit-fix batches merged (2026-12-24)

PRs #31–#34 (the accepted audit remediation plan) merged in order, each
squash-merged only after the full CI matrix passed on the branch updated with
`main`:

| PR | Commit | Change |
| --- | --- | --- |
| #31 | `589944c` | Provider hardening: Google origin-only `base_url` + explicit `api_version`; versioned Google base URLs and 3xx Jina responses non-retryable; `finish_reason == "length"` failover; raw-JSON-first structured parsing; live embedding probe bypasses the persistent cache |
| #32 | `8468391` | Runtime hardening: typed read errors (config/dataset/annotator/CLI); SQLite busy timeout; corrupt/zero cached-vector rejection; float64 norms; directory-rename retry + fresh-manifest reuse; retriever memmap close + finite-score checks; downloader `local_error` preservation and 504 retry; finite-only rate-limit requests; `page_end >= page_num`; backoff-cap validation; zero-width gutter ordering |
| #33 | `7e1e23f` | Strict per-document coverage (`MIN_PER_DOC = 3` primary-source answerable items per canonical document, opt-in via `required_docs`); banned-dependency guard extended to `ragas`/`deepeval`/`fastembed` and run in the `ui` job |
| #34 | `155ecb8` | Docs/UX drift cleanup: `query --index` and `index info` path-traversal guards; `cache-stats` regular-file check; no green `OK` after a `WARN`; rerank table provider label removed; annotator `qa-<doc>-NNN` ids and `UNANSWERABLE_TARGET = 15`; ARCHITECTURE/WORKFLOW_STATE staleness fixes |

Post-merge verification on `main` (`155ecb8`): `ruff` and `mypy` clean;
`pytest -q` **488 passed**; ResourceWarning-clean; 26 annotator UI tests with
the `ui` extra; GitHub CI green on `main`.

Housekeeping the same day: merged local branches deleted (only
`backup/fix-review-hardening` retained); stale untracked root snapshots
(`ARCHITECTURE.md`, `HANDOFF.md`, `PLAN.md`, `repomix-output.xml`) removed —
the tracked `docs/` files are canonical. `docs/HANDOFF.md` and
`docs/IMPLEMENTATION_PLAN.md` refreshed to post-merge reality, including the
accepted-risk note for the open `pillow` Dependabot alert (no patched release;
the vulnerable `ImageMath` path is never used).

Same-day follow-ups merged after that batch: PR #35 (`ceb8791`,
`chore/docs-audit-refresh` — the docs refresh above) and PR #36 (`8d43ac5`,
`fix/embedding-failure-semantics` — deterministic embedding failures fail over
without retrying; `MIN_PER_DOC` exported, coverage messages pluralized).
Post-merge verification on `main` (`8d43ac5`): `ruff` and `mypy` clean;
`pytest -q` **493 passed**; ResourceWarning-clean; 26 annotator UI tests;
GitHub CI green.

