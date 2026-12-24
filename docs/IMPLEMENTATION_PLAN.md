# Implementation Plan

Status date: 2026-12-24
Companion docs: [`ARCHITECTURE.md`](ARCHITECTURE.md) (system reference),
[`HANDOFF.md`](HANDOFF.md) (current state for agents; local-only, untracked),
[`WORKFLOW_STATE.md`](WORKFLOW_STATE.md) (history + verification evidence).
Mission and hard constraints live in [`../AGENTS.md`](../AGENTS.md); if this
plan ever conflicts with `AGENTS.md`, `AGENTS.md` wins.

This is the single forward-looking plan for **rag-eval-gate**. It states what is
done, what is blocked, what comes next, and the exit criteria for each phase.
The phase numbers below continue the numbering already recorded in
`WORKFLOW_STATE.md` (Phases 0–3); this plan does not renumber history.

## 1. Mission (fixed)

An evals-first, CI-gated RAG system over a messy 30-document FDA digital-health
and medical-device guidance corpus, built on **100% free-tier cloud APIs** and
**zero local ML model execution**:

- pinned source PDFs (SHA-256), canonical page-to-character offsets,
- citation-invariant golden QA (`(doc_id, page_num, evidence_quote)`, never `chunk_id`),
- deterministic retrieval metrics and a single-call structured LLM-as-judge,
- a CI regression gate that blocks quality regressions.

Non-negotiable constraints (see `AGENTS.md`): no `torch`/`onnxruntime`/etc.,
no `ragas`/`deepeval`, SQLite FTS5 + `numpy` for retrieval, embeddings cached by
`(content_sha256, model_id, dims)`, every generative call rate-limited, retried,
and optionally cached, and the golden QA set is **human-authored** (never
synthesized by an agent).

## 2. Phase status at a glance

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Foundation: config, SQLite caches, provider clients, `doctor`, offline tests | **Complete** |
| 1 | Corpus acquisition (`scan-local`/`download`) + canonical PDF parsing | **Complete** |
| 2 | Golden QA schema, validator, stratified smoke split, annotator workbench | **Complete** |
| 3 | Offset-invariant chunkers (C1/C2/C3), hybrid index, query-side retriever | **Complete** |
| 4 | Golden QA completion (manual authoring to 110–120 items) | **In progress — blocker** |
| 5 | Deterministic retrieval metrics (`Recall@k`, `MRR@k`, `nDCG@k`) | **Not started — blocked on Phase 4** |
| 6 | LLM-as-judge answer evaluation (single-call structured Pydantic) | **Not started** |
| 7 | Eval regression gate in CI | **Not started** |
| 8 | Tracing / cost / latency dashboards | **Not started (optional)** |

Three remediation rounds are also complete and recorded in `WORKFLOW_STATE.md`:
the 2026-12-17 audit (parser/chunker/annotator/CI fixes + pipeline-4 rebuild),
the 2026-12-21 two-pass review (PR #30), and the 2026-12-23/24 audit-fix
batches (PRs #31–#34: provider hardening, runtime hardening, strict
per-document coverage + CI guards, and docs/UX drift cleanup).

## 3. Phase 4 — Golden QA completion (current blocker)

**Goal:** finish the hand-authored golden QA set so the strict gate passes and
downstream metrics have a trustworthy ground truth.

**State:** `data/eval/golden_qa.jsonl` (versioned on `main`, PR #29 merged)
has **19 items**, all schema-valid and resolvable. Coverage: 5/30 documents
cited; categories `single_fact=5`, `tabular_numeric=5`, `multi_hop=4`,
`conditional_policy=3`, `unanswerable=2`. `dataset validate --strict` fails:
`19 items < 100`, `unanswerable (2) < 3`, and 25 of 30 documents have 0
primary-source items (`MIN_PER_DOC = 3`; `fda-device-mdds` has 2).

**Agreed targets**

- Total: **120 items** (acceptable range 110–120; hard floor `MIN_ITEMS = 100`).
- Categories: `single_fact=30`, `tabular_numeric=25`, `multi_hop=25`,
  `conditional_policy=25`, `unanswerable=15`; every category ≥ 3.
- Every one of the 30 documents is the primary source for ≥ 3 items.
- Remaining to reach 120: `single_fact +25`, `tabular_numeric +20`,
  `multi_hop +21`, `conditional_policy +22`, `unanswerable +13`.

**Rules**

- Human-authored only — no agent generation or bulk synthesis.
- Citations use `(doc_id, page_num, evidence_quote)` only; quote must resolve
  uniquely on the cited page in the canonical parsed document.
- Do not touch the canonical corpus or indexes while authoring (no re-parse, no
  re-chunk, no index rebuild).
- Commit only `data/eval/golden_qa.jsonl`; derived
  `golden_qa.resolved.json` / `smoke_qa_ids.json` stay git-ignored.

**Workflow**

1. Choose 10–15 under-covered documents/categories per batch.
2. Author in the Streamlit annotator (`uv run --extra ui streamlit run
   src/rag_eval/tools/annotator_app.py`).
3. Run `uv run rag-eval dataset validate`; fix schema/citation/coverage issues.
4. Commit the batch on a fresh branch from `main` (e.g.
   `feat/golden-qa-2`) and open a PR — `main` is branch-protected, so every
   batch lands via PR (squash-merge, like #28–#34).
5. Repeat until targets are met and `uv run rag-eval dataset validate --strict`
   exits 0.

**Exit criteria:** strict validation passes; categories and per-document
coverage within agreed targets; only `golden_qa.jsonl` committed; the dataset
PR is merged.

## 4. Phase 5 — Deterministic retrieval metrics

**Goal:** transparent, unit-tested retrieval metrics over the resolved golden
set, with no multi-call eval frameworks.

**Scope**

- Implement `Recall@k`, `MRR@k`, `nDCG@k` in `src/rag_eval/evals/` (pure
  Python/numpy; no `ragas`/`deepeval`).
- Relevance is derived from resolved citations: a retrieved chunk is relevant
  when its `(doc_id, page range, char range)` overlaps a resolved citation
  anchor — never by comparing `chunk_id` to golden data.
- Evaluate every built strategy (`fixed_token`, `structure_aware`,
  `contextual_heading`) across retrieval modes (`bm25`, `dense`, `hybrid_rrf`,
  `rerank`), with per-category and overall breakdowns.
- Deterministic JSON report artifact (derived output, git-ignored unless a
  baseline format is explicitly chosen in Phase 7).
- New CLI entrypoint(s) under `src/rag_eval/cli.py` (e.g. `rag-eval eval ...`).

**Exit criteria:** hand-computed unit-test cases for each metric; CLI documented
in README; reproducible report on the complete golden set; `bm25` evaluation
runs fully offline.

## 5. Phase 6 — LLM-as-judge evaluation

**Goal:** a single-call, structured Pydantic LLM-as-judge for answer quality
(faithfulness / answer correctness) layered on top of retrieval metrics.

**Scope / constraints**

- One judge call per item through the existing `LLMRouter` (token bucket +
  persisted daily quota + exponential backoff + prompt cache).
- Structured output via `json_schema`-capable providers first (capability
  ranking already handled by the router).
- Judge prompt and response model are versioned; cached responses keyed by
  prompt hash + requested model, as today.
- Calibrate against a small human-rated subset before trusting thresholds.
- Record provider/model used, tokens, latency, and cache-hit status in reports.

**Exit criteria:** Pydantic response model with validation + failure handling;
tests use `httpx.MockTransport` (no live calls in CI); report includes
provenance and cost/latency; calibration notes committed.

## 6. Phase 7 — CI eval regression gate

**Goal:** block merges when retrieval/answer quality regresses.

**Scope**

- Commit a documented baseline (metrics artifact + provenance).
- Define tolerances per metric/category in config or code; gate fails with a
  clear diff when a metric drops below tolerance.
- CI runs offline deterministic metrics on PRs; live LLM-judge runs are nightly
  or manually triggered (free-tier quotas, no credentials in PR CI).
- Workflow integration in `.github/workflows/ci.yml` (remember: workflows are
  review-protected).

**Exit criteria:** CI gate proven to fail on a deliberate regression and pass on
a clean run; thresholds documented; no secrets in workflow logs.

## 7. Phase 8 — Tracing / cost / latency dashboards (optional)

Tracing, cost/latency dashboards over the existing usage/latency fields.
Not part of the evals-first gate; only start if explicitly prioritized. Free
tier only; no hosted paid observability service.

## 8. Sequencing, dependencies, and merge order

- Phase 4 blocks phases 5–6; phase 5 blocks phases 6–7; phase 8 is independent.
- No PRs are open. #28–#34 merged in order on 2026-12-23/24 (CI matrix;
  golden-qa dataset; review hardening; provider/runtime/strict-coverage/docs
  audit-fix batches). Future work branches from `main`, keeps branches
  single-purpose, and updates earlier PRs' branches when `main` moves
  (strict status checks require up-to-date branches).
- Integration is squash-merge (the repo disables merge commits); `main` is
  branch-protected with required "lint and offline tests" checks; never push to
  `main` directly.

## 9. Accepted risks

- **Pillow Dependabot alert #1 (moderate, open).** `pillow` 13.0.0 (transitive
  via `pdfplumber`, pinned in `uv.lock`) has an advisory for `ImageMath`
  integer division/modulo triggering a hardware exception; no patched release
  exists as of 2026-12-24. Exposure is nil in this codebase: nothing imports
  `PIL` or calls `ImageMath` (verified by grep), and `pdfplumber` is used only
  for PDF text/table layout on locally pinned FDA guidance PDFs — never for
  evaluating expressions over untrusted images. Decision: **accept the risk**
  and leave the alert open as a tracker; do not remove `pillow` (pdfplumber
  requires it). Re-check on every `uv.lock` change and upgrade with
  `uv lock --upgrade-package pillow` once a patched release exists.

## 10. Non-goals / out of scope

- No local ML weights or heavy inference (`torch`, `onnxruntime`, `transformers`,
  `sentence-transformers`, `spacy`, `docling`, `marker`, `unstructured`,
  `easyocr`, `ollama`, `qdrant-client[fastembed]`).
- No `ragas` or `deepeval`.
- No `chunk_id` in golden data.
- No agent-authored golden items.
- No premature scaffolding of later phases (`AGENTS.md` phase discipline).
- No invented `source_url`s for the manually pinned corpus.

## 11. Maintaining this plan

- Update this file when a phase starts or exits (status table + notes).
- Keep current counts and operational state in the local-only `HANDOFF.md`
  (untracked); keep history and audit evidence in `WORKFLOW_STATE.md`; keep
  system reference in `ARCHITECTURE.md`. Do not duplicate the same content
  across them.
