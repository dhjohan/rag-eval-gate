# Handoff — rag-eval-gate

Status date: **2026-12-21**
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
| `main` | `f5fd0e4` — merge of PR #27 (`chore/audit-remediation`), synced with `origin/main` |
| Current work branch | `fix/review-hardening`, **stacked on `feat/golden-qa`** (`75948bf`), i.e. includes the golden-qa dataset commit |
| Backup branch | local `backup/fix-review-hardening` (pre-rebuild tip `b5c75c0`, safe to ignore/delete once branch is reviewed) |
| Open PRs | **#28** `chore/ci-matrix-and-docs` — checks pass, **BLOCKED pending human review**; **#29** `feat/golden-qa` — **draft**, CLEAN |
| New PR | `fix/review-hardening` opened as a **stacked PR against `feat/golden-qa`** (retarget to `main` after #29 merges). Check `gh pr list` for the number |
| Working tree | clean after this handoff (ignored derived eval files + data dirs are expected) |
| Test suite | **439 passed** offline (`pytest -q`); `ruff` and `mypy` clean (45 files) |
| Corpus | 30 verified PDFs (~941 pages, 2,531,068 chars, 212 tables, 515,956 tokens); 30 canonical docs |
| Indexes (pipeline 4) | `fixed_token` `0354ac553cba927f` (1,159 chunks); `structure_aware` `d76abf3f5f6b4343` (2,055); `contextual_heading` `a131a67eb4860942` (2,124); `corpus_sha256=5c3d6af0b4959b7f…` |
| Golden QA | `data/eval/golden_qa.jsonl`: **19 items**, 19 valid, 19 resolved, 0 problems. Categories `5/5/4/3/2`; only 5/30 docs cited. Target **120** (range 110–120) |
| Strict gate | **FAILS by design** (not complete): `19 items < 100`, `unanswerable (2) < 3` |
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
- **Golden QA dataset versioning:** `data/eval/golden_qa.jsonl` committed on
  `feat/golden-qa` (`75948bf`, PR #29 draft); derived
  `golden_qa.resolved.json` and `smoke_qa_ids.json` remain git-ignored.

## 4. Active blockers and decisions

1. **PR #28 is blocked on human review** (branch protection; auto-merge off).
   It carries the Python 3.11/3.12/3.13 CI matrix + docs refresh. It is the
   single owner of the matrix; do not re-add the matrix to other branches.
2. **PR #29 is a draft** because golden QA is only 19/120 items. It should not
   merge until `rag-eval dataset validate --strict` passes.
3. **`fix/review-hardening` is stacked on `feat/golden-qa`.** Merge order:
   #28 (review) → #29 (after golden QA complete) → rebase/retarget
   review-hardening to `main` → merge. Keep merges as merge commits, not
   squash/rebase.
4. **Golden QA authoring is the critical path.** It is manual human work and
   blocks the metrics phase. Do not auto-generate items.
5. **README rewrite** was committed on `fix/review-hardening` (previously
   uncommitted user work — preserved verbatim).
6. **Known minor limitations** (accepted, in `ARCHITECTURE.md` §12):
   `HybridRetriever.close()` partial-cleanup path if `cache.close()` raises;
   `_usage_token_count` treats `total_tokens: 0` as missing; best-effort table
   cap; deferred nested ruled-grid table dedup.

## 5. Next steps (in order)

1. Human reviews/merges **PR #28**; after merge, rebase `feat/golden-qa` and
   `fix/review-hardening` onto `main` (no conflicts expected on `ci.yml` because
   review-hardening no longer edits it; `WORKFLOW_STATE.md` may need a small
   wording merge).
2. Human reviews the stacked `fix/review-hardening` PR; merge after #29 /
   retarget to `main`.
3. Author golden QA in batches of 10–15 on `feat/golden-qa` until 110–120 items:
   - category targets: `single_fact 30`, `tabular_numeric 25`, `multi_hop 25`,
     `conditional_policy 25`, `unanswerable 15`;
   - primary-source coverage: every one of the 30 docs ≥ 3 items;
   - after each batch: `uv run rag-eval dataset validate` → commit only
     `data/eval/golden_qa.jsonl`; keep PR #29 draft.
4. When `uv run rag-eval dataset validate --strict` exits 0: mark PR #29 ready
   for review and merge.
5. Only then start **Phase 5 retrieval metrics** (`docs/IMPLEMENTATION_PLAN.md`
   §4): `Recall@k`, `MRR@k`, `nDCG@k` in `src/rag_eval/evals/`, tests, CLI
   entrypoint, report; then Phase 6 (LLM-as-judge) and Phase 7 (CI eval gate).
6. Update `docs/WORKFLOW_STATE.md` (counts/statuses) and this handoff when
   state changes; keep `IMPLEMENTATION_PLAN.md` status table current.

## 6. Runbook (Windows PowerShell, repo root)

```powershell
uv sync                                   # core + dev deps (uv.lock)
uv run pytest -q                          # offline suite (expect 439 passed)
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
- **Python floor:** `requires-python >= 3.11`; rim/mypy target `py311`. CI
  matrix (3.11/3.12/3.13) is in PR #28.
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
| `src/rag_eval/evals/dataset_validator.py` | Strict gate + smoke split + `MIN_ITEMS`/`MIN_PER_CATEGORY` |
| `src/rag_eval/pipeline/index.py` | `compute_index_id`, `corpus_digest`, atomic index publish |
| `src/rag_eval/pipeline/retriever.py` | Retrieval modes + identity checks |
| `src/rag_eval/providers/llm.py` | Router, caching, structured output |
| `configs/providers.yaml` | Live provider chain/quotas (source of truth) |
| `data/eval/golden_qa.jsonl` | Hand-authored dataset (19 items) |
