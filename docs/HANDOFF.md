# Handoff — rag-eval-gate

Status date: **2026-12-24**
Purpose: everything a future agent or maintainer needs to pick up this project
without re-discovering state. Read in this order:

1. `AGENTS.md` — hard constraints, git workflow, agent operating contract.
2. `docs/ARCHITECTURE.md` — stack, pinned versions, schema, invariants,
   do-not-touch rules.
3. `docs/IMPLEMENTATION_PLAN.md` — phased roadmap and exit criteria.
4. `docs/WORKFLOW_STATE.md` — chronological history with verification evidence.
5. This file — current snapshot, blockers, runbook, next steps.

## 1. Snapshot

| Item | State |
| --- | --- |
| Repo | `dhjohan/rag-eval-gate` (public GitHub); default branch `main`, branch-protected |
| `main` | `8d43ac5` — PR #36 (embedding failure semantics); PRs #28–#36 all merged |
| Current work branch | none pending; this hygiene refresh merges via `chore/post-merge-hygiene` |
| Backup branch | local `backup/fix-review-hardening` — pre-squash snapshot of the PR #30 work; retained, superseded by `main` |
| Open PRs | none — #28 (CI matrix), #29 (golden-qa dataset), #30 (review hardening), #31–#34 (audit-fix batches), #35 (`chore/docs-audit-refresh`) and #36 (`fix/embedding-failure-semantics`) all merged 2026-12-23/24; their local branches were deleted |
| Working tree | clean after this handoff (ignored derived eval files + data dirs are expected) |
| Test suite | **493 passed** offline (`pytest -q`); `ruff` and `mypy` clean (45 files); 26 annotator UI tests with the `ui` extra |
| Corpus | 30 verified PDFs (~941 pages, 2,531,068 chars, 212 tables, 515,956 tokens); 30 canonical docs |
| Indexes (pipeline 4) | `fixed_token` `0354ac553cba927f` (1,159 chunks); `structure_aware` `d76abf3f5f6b4343` (2,055); `contextual_heading` `a131a67eb4860942` (2,124); `corpus_sha256=5c3d6af0b4959b7f…` |
| Golden QA | `data/eval/golden_qa.jsonl` (on `main`): **19 items**, 19 valid, 19 resolved, 0 problems. Categories `5/5/4/3/2`; only 5/30 docs cited. Target **120** (range 110–120) |
| Strict gate | **FAILS by design** (not complete): `19 items < 100`, `unanswerable (2) < 3`, and 25/30 docs have **0** primary-source items (`MIN_PER_DOC = 3`; `fda-device-mdds` has 2) |
| Dependabot | 1 open moderate alert: `pillow` (via `pdfplumber`), no patched release; **accepted risk** — see `IMPLEMENTATION_PLAN.md` §9 |
| Secrets | `.env` holds live `NVIDIA_API_KEY` (and possibly others); **never print or commit it** |

## 2. Mission in one paragraph

Evals-first, CI-gated RAG over 30 messy FDA guidance PDFs using 100% free-tier
cloud APIs and zero local ML: pinned PDFs → canonical page/character offsets →
citation-invariant golden QA → deterministic retrieval metrics → single-call
structured LLM-as-judge → CI eval regression gate. No `torch`/`onnxruntime`,
no `ragas`/`deepeval`, no agent-authored golden items, golden items never
reference `chunk_id`.

## 3. What has been done (cumulative)

- **Phase 0 — foundation:** typed `pydantic-settings` config + `providers.yaml`,
  SQLite caches (embedding/prompt/quota), token buckets + daily quota, LLM
  router with fallback and structured output, Jina/Google embedding clients,
  Jina reranker, `doctor`, offline tests.
- **Phase 1 — corpus + parsing:** local-first `scan-local` / `download` with
  SHA-256 pinning, atomic publish, tenacity retries; `pymupdf` + `pdfplumber`
  canonical parser with exact page offsets, table extraction/rejection rules,
  band-segmented reading order; 30 PDFs fully parsed. `corpus stats`.
- **Phase 2 — golden QA tooling:** `GoldenQAItem`/`CitationAnchor` schema,
  quote-resolution validator (exact + whitespace-flexible, cross-page,
  ambiguity rejection, wrong-page diagnosis), deterministic stratified smoke
  split, Streamlit annotator (optional `ui` extra).
- **Phase 3 — chunking + index + retrieval:** C1 `fixed_token`, C2
  `structure_aware`, C3 `contextual_heading` with offset invariants; hybrid
  index (`index.sqlite` FTS5 + `vectors.npy` + `manifest.json`) with
  deterministic `index_id` and atomic publish; `HybridRetriever` modes `bm25`,
  `dense`, `hybrid_rrf`, `rerank` and `rag-eval query`.
- **2026-12-17 audit remediation (merged via PR #27):** annotator widget-state
  save/verify fix; placeholder/URL/schema guards; quota zero-limit guard;
  malformed-usage/manifest handling; C3 overlap clamp + bounded section +
  oversized table/heading splits (`PIPELINE_VERSION = 4`); reading-order
  partition fix; CI dep-guard + gitignore hygiene. Post-merge: 30/30 docs
  re-parsed (only `fda-computer-software-assurance` and
  `fda-pccp-ai-devices` changed, pure table dedup, zero offset movement);
  golden 19/19 valid; all 3 indexes rebuilt at pipeline 4; stale pipeline-3
  indexes deleted; `pytest` 425 passed.
- **2026-12-21 two-pass review remediation (`fix/review-hardening`):**
  - `fix(atomic)`: `os.replace` retried on transient Windows locks
    (`replace_with_retry`); downloader publishes through it.
  - `fix(ingest)`: `corpus parse` per-document fault tolerance (bad/missing PDF
    or write error → row error, stale canonical output removed, atomic replace);
    rotated pages skip pdfplumber table extraction (keeps exact pymupdf lines);
    downloader re-downloads a failed local file when `source_url` exists;
    `scan-local` skips unreadable PDFs; corpus header says 30.
  - `fix(evals)`: `resolve_citation` rejects stale `doc_text_sha256`; index
    build rejects zero-norm embedding rows; `load_documents` wraps `OSError`;
    documents best-effort `hard_max_table_tokens`.
  - `fix(providers)`: literal `</think>` inside JSON strings preserved;
    Google embeddings forward configured `base_url`.
  - `ci`: PEP 639 `license = "MIT"`.
  - `docs(workflow)`: remediation record (this branch); CI matrix and the
    golden-QA/retriever drift refresh are **not** duplicated here — PR #28 owns
    them.
  - `docs(readme)`: current-state README rewrite committed.
  - `docs`: `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `HANDOFF.md` added.
- **2026-12-23/24 audit-fix batches (PRs #31–#34, merged in order):**
  - **#31 provider hardening:** Google `base_url` origin-only + explicit
    `api_version` (no `/v1beta/v1` duplication); versioned Google and 3xx Jina
    responses non-retryable; `finish_reason == "length"` fails over instead of
    returning truncated output; raw-JSON-first structured parsing; live
    embedding probe bypasses the persistent cache.
  - **#32 runtime hardening:** config/dataset/annotator read errors wrapped in
    typed errors; SQLite busy timeout; corrupt/zero cached vectors rejected;
    float64 norms; directory-rename retry for index publish (fresh-path
    manifest reuse, no second unguarded read); retriever memmap closed and
    non-finite scores rejected; downloader preserves `local_error` and retries
    504; finite-only rate-limit requests; `page_end >= page_num`; backoff-cap
    validation; zero-width gutter band ordering.
  - **#33 strict coverage + CI guards:** `MIN_PER_DOC = 3` primary-source
    (first-citation) answerable items per canonical document, opt-in via
    `required_docs`; banned-dep guard extended to `ragas`/`deepeval`/`fastembed`
    and run in the `ui` job too.
  - **#34 docs/UX drift cleanup:** `query --index` and `index info` reject
    path traversal; `cache-stats` requires a regular file; no green `OK` after
    a `WARN`; rerank table no longer hardcodes a provider label; annotator
    `qa-<doc>-NNN` ids, `UNANSWERABLE_TARGET = 15`, single unanswerable sidebar
    line; ARCHITECTURE/WORKFLOW_STATE staleness fixes.
- **2026-12-24 post-merge follow-ups (PRs #35–#36, merged):** #35 refreshed
  HANDOFF/IMPLEMENTATION_PLAN to post-merge reality, including the `pillow`
  accepted-risk note; #36 makes deterministic embedding failures fail over
  without retrying (`retryable=False`) and exports `MIN_PER_DOC`. Post-merge
  verification on `main` (`8d43ac5`): 493 tests passed, `ruff`/`mypy` clean,
  ResourceWarning-clean, CI green.
- **Golden QA dataset versioning:** `data/eval/golden_qa.jsonl` is versioned on
  `main` (PR #29 merged); derived `golden_qa.resolved.json` and
  `smoke_qa_ids.json` remain git-ignored.

## 4. Active blockers and decisions

1. **Golden QA authoring is the critical path.** It is manual human work and
   blocks the metrics phase. Do not auto-generate items. Current state: 19/120
   items; 25/30 docs lack the ≥3 primary-source items the strict gate requires.
2. **No open PRs.** #28–#36 are merged. The repo squash-merges PRs
   (`allow_merge_commit: false`); older guidance about merge-commit integration
   is stale — branch from `main`, keep branches single-purpose, squash-merge.
3. **The CI matrix (3.11/3.12/3.13) lives on `main`** (PR #28). Do not
   re-add or fork it on feature branches.
4. **Known minor limitations** (accepted, in `ARCHITECTURE.md` §12):
   `HybridRetriever.close()` partial-cleanup path if `cache.close()` raises;
   `_usage_token_count` treats `total_tokens: 0` as missing; best-effort table
   cap; deferred nested ruled-grid table dedup.
5. **Pillow Dependabot alert is an accepted risk** (no patched release; the
   vulnerable `ImageMath` path is never used). See `IMPLEMENTATION_PLAN.md` §9;
   re-check on every `uv.lock` change.

## 5. Next steps (in order)

1. **Author golden QA (human work — the only blocker).** Batches of 10–15 items
   until 110–120 total:
   - category targets: `single_fact 30`, `tabular_numeric 25`, `multi_hop 25`,
     `conditional_policy 25`, `unanswerable 15`;
   - primary-source coverage: every one of the 30 docs ≥ 3 items (25 docs are
     currently at 0; `fda-device-mdds` needs 1 more);
   - per batch: author in the Streamlit annotator, run
     `uv run rag-eval dataset validate` (expect 0 problems), commit **only**
     `data/eval/golden_qa.jsonl` on a fresh branch from `main`, open a PR.
2. When `uv run rag-eval dataset validate --strict` exits 0, merge the dataset
   PR; that closes Phase 4.
3. Only then start **Phase 5 retrieval metrics** (`docs/IMPLEMENTATION_PLAN.md`
   §4): `Recall@k`, `MRR@k`, `nDCG@k` in `src/rag_eval/evals/`, tests, CLI
   entrypoint, report; then Phase 6 (LLM-as-judge) and Phase 7 (CI eval gate).
4. Update `docs/WORKFLOW_STATE.md` (counts/statuses) and this handoff when
   state changes; keep `IMPLEMENTATION_PLAN.md` status table current.
5. Housekeeping (done 2026-12-24, for context): merged local branches were
   deleted (only `backup/fix-review-hardening` remains), and the stale untracked
   root snapshots (`ARCHITECTURE.md`, `HANDOFF.md`, `PLAN.md`,
   `repomix-output.xml`) were removed — tracked `docs/` files are canonical.

## 6. Runbook (Windows PowerShell, repo root)

```powershell
uv sync                                   # core + dev deps (uv.lock)
uv run pytest -q                          # offline suite (expect 493 passed)
uv run pytest -q -W error::ResourceWarning
uv run ruff check src tests scripts
uv run mypy src tests scripts
uv run rag-eval doctor                    # config + key presence (offline)
uv run rag-eval doctor --live --target llm  # one real API probe (needs keys)
uv run rag-eval dataset validate          # non-strict: expect 19 valid, 0 problems
uv run rag-eval dataset validate --strict # coverage gate: currently FAILS
uv run rag-eval corpus stats
uv run rag-eval query "cybersecurity" --mode hybrid_rrf
uv run --extra ui streamlit run src/rag_eval/tools/annotator_app.py
```

Ask before any operation that writes canonical data or indexes:
`corpus parse`, `index build` (network embeddings; cache-first), `corpus
download`/`scan-local`.

## 7. Operational gotchas

- **PowerShell quoting:** `${VAR}` and `$_` expand in double-quoted PowerShell
  strings; write probe scripts to `$env:TEMP\opencode\*.py` with a here-string
  (`@' ... '@`) or single quotes. Avoid `echo ---`-style separators with JSON
  quotes in shell one-liners; use the dedicated tools.
- **Windows locks:** antivirus/console handles can make `os.replace` fail with
  `PermissionError`; always publish through `atomic.py` (`replace_with_retry`).
- **Offline tests only:** every HTTP call uses `httpx.MockTransport`; never add
  live network calls or credential requirements to `pytest`.
- **Python floor:** `requires-python >= 3.11`; ruff/mypy target `py311`. CI
  matrix (3.11/3.12/3.13) is on `main` (PR #28 merged).
- **No direct `main` pushes:** branch protection blocks them; PRs need review.
  Never amend/rebase/force-push shared history; never bypass hooks.
- **Staging hygiene:** explicit `git add <path>` only (never `-A`/`.`); check
  `git diff --check`, staged stat/diff, and no secrets/derived files before
  every commit. Commit messages via repeated `-m` flags.
- **Derived files:** `data/eval/golden_qa.resolved.json` and
  `data/eval/smoke_qa_ids.json` must stay untracked; `validate` regenerates
  them.
- **Gemini chat is not in the chain** (removed: unpublished/strict free quotas);
  Groq is geo-blocked. Do not re-add without a decision.
- **Corpus/index phase discipline:** during golden-QA authoring do not
  re-parse or rebuild indexes; offset movement would invalidate authoring
  assumptions.
- **Backups:** pre-rebuild canonical data backup at
  `%TEMP%\opencode\data-backup-premerge-20261217-171049` (outside the repo);
  local git branch `backup/fix-review-hardening` preserves the pre-rebuild
  review-remediation branch.

## 8. Key files for immediate orientation

| Path | Why |
| --- | --- |
| `AGENTS.md` | Rules that override everything (constraints, git workflow, reporting) |
| `docs/IMPLEMENTATION_PLAN.md` | What to build next and exit criteria |
| `docs/ARCHITECTURE.md` | Stack/versions, schema, invariants, do-not-touch |
| `docs/WORKFLOW_STATE.md` | What was done + verification evidence tables |
| `src/rag_eval/cli.py` | Every CLI command and its behavior |
| `src/rag_eval/evals/dataset_validator.py` | Strict gate + smoke split + `MIN_ITEMS`/`MIN_PER_CATEGORY`/`MIN_PER_DOC` |
| `src/rag_eval/pipeline/index.py` | `compute_index_id`, `corpus_digest`, atomic index publish |
| `src/rag_eval/pipeline/retriever.py` | Retrieval modes + identity checks |
| `src/rag_eval/providers/llm.py` | Router, caching, structured output |
| `configs/providers.yaml` | Live provider chain/quotas (source of truth) |
| `data/eval/golden_qa.jsonl` | Hand-authored dataset (19 items) |
