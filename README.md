# rag-eval-gate

Evals-first, CI-gated RAG over a high-stakes corpus of FDA digital-health and
medical-device guidance PDFs — built on 100% free-tier cloud APIs with zero
local ML model execution.

The goal is a pipeline you can trust: pinned source documents, exact
page-to-character citation anchors, deterministic retrieval metrics, and a CI
regression gate. The retrieval and golden-QA tooling below is implemented and
tested; the metrics/judge and eval-gated CI are on the roadmap (see below).

## What exists today

- **Corpus acquisition** — local-first `corpus scan-local` / `download` /
  `parse` / `stats` over a 30-PDF FDA guidance set (~940 pages, ~515k tokens),
  with SHA-256 verification, an always-written manifest, and atomic publish.
- **Canonical parsing** — `pymupdf` + `pdfplumber` (pure CPU, no heavy ML)
  producing canonical JSON with exact `full_text[start_char:end_char]` offsets
  per page and page-scoped tables.
- **Chunking + hybrid index** — three strategies (`fixed_token`,
  `structure_aware`, `contextual_heading`) producing SQLite FTS5 +
  `vectors.npy` + manifest artifacts, with deterministic index identity.
- **Query-side retrieval** — `bm25` (offline), `dense`, `hybrid_rrf`, and
  `rerank` modes over a built index via the `rag-eval query` command.
- **Golden QA dataset** — citation-invariant schema (`(doc_id, page_num,
  evidence_quote)`, never `chunk_id`), a validator that resolves quotes to exact
  character offsets, a deterministic stratified smoke split, and a Streamlit
  annotation workbench (optional `ui` extra). 19 hand-authored items exist so
  far, all schema-valid and resolvable.
- **Provider stack** — NVIDIA NIM / Cloudflare Workers AI / OpenRouter `:free`
  for LLMs, Google `gemini-embedding-2` / Jina `jina-embeddings-v5-text-nano`
  for embeddings (768 dims), Jina `jina-reranker-v3.5` for reranking. Every
  embedding call is served-cache-first; every generative call goes through a
  token bucket + exponential backoff with a persisted daily quota.

## Quick start

```bash
uv sync                                  # core runtime (dev deps included)
uv run pytest -q                         # fully offline test suite
uv run rag-eval doctor                   # check config + credentials (offline)
uv run rag-eval doctor --live --target llm   # one real API probe (needs keys)
```

Copy `.env.example` to `.env` and fill in only the providers you use — keys
never enter YAML or git. Then, in order:

```bash
uv run rag-eval corpus scan-local        # register PDFs dropped in data/raw/
uv run rag-eval corpus download          # verify / fetch
uv run rag-eval corpus parse             # canonical JSON in data/processed/docs
uv run rag-eval corpus stats             # corpus overview (token budget alerts)
uv run rag-eval index build              # build FTS5 + vector artifacts
uv run rag-eval query "question" --mode hybrid_rrf   # bm25|dense|hybrid_rrf|rerank
uv run rag-eval dataset validate         # validate golden QA + smoke split
uv run rag-eval dataset validate --strict  # CI mode (coverage gate)
```

The full command reference is in `src/rag_eval/cli.py`.

## Key design choices

- **No local ML.** Parsing is pure-CPU (`pymupdf`, `pdfplumber`); vector math is
  `numpy` over SQLite FTS5 + `vectors.npy`. CI guards against banned heavy
  dependencies (`torch`, `onnxruntime`, `transformers`, `ragas`, `deepeval`, …).
- **Citation invariance.** Golden QA items never reference a chunk; the
  validator resolves `evidence_quote` to exact offsets in the canonical
  `full_text`, so derived indexes can be rebuilt without breaking citations.
- **Secrets from the environment.** Providers declare `api_key_env`; the config
  prints `yes`/`no`, never a value.
- **Fully offline tests.** Every HTTP interaction runs through
  `httpx.MockTransport`; no credentials are needed for `pytest`.

## Repository layout

```
src/rag_eval/
  cli.py                  # typer entrypoint: doctor, corpus, dataset, index, query, cache-stats
  config.py               # pydantic settings + providers.yaml loader
  atomic.py, identifiers.py
  cache/                  # SQLite embedding/prompt cache + quota ledger
  ingest/                 # manifest scanner/downloader, canonical PDF parser, models
  pipeline/               # chunkers, index builder, hybrid retriever, tokenizer
  evals/                  # golden QA schema + validator/smoke split
  providers/              # embeddings, LLM router, rate limiter, reranker
  tools/annotator_app.py  # optional Streamlit workbench (ui extra)
configs/                  # providers.yaml, corpus.yaml
data/raw/                 # local PDFs (git-ignored)
data/processed/docs/      # canonical JSON (git-ignored)
data/indexes/             # built indexes (git-ignored)
data/eval/                # golden_qa.jsonl (hand-authored, versioned) + derived outputs
tests/                    # offline suite + schema fixtures
docs/WORKFLOW_STATE.md    # phase-by-phase build log
```

## Verification & CI

```bash
uv run ruff check src tests scripts   # lint
uv run mypy src tests scripts         # types
uv run pytest -q                      # tests (offline)
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same gate plus a banned-dependency
guard on push/PR, and the Streamlit annotator tests in a separate `ui` job.
`docs/WORKFLOW_STATE.md` records the phase-by-phase history and evidence.

## Not built yet

- Retrieval metrics (`Recall@k`, `MRR@k`, `nDCG@k`) and the LLM-as-judge
  evaluator — these are the core of the evals-first mission and are gated on
  the full golden QA set.
- The golden QA set is in progress: 19 hand-authored items (target 100+), all
  schema-valid; `dataset validate --strict` still fails coverage.
- No tracing, cost/latency dashboards, or CI eval gate yet.

The optional Streamlit workbench is a local dev tool, not part of the runtime:

```bash
uv run --extra ui streamlit run src/rag_eval/tools/annotator_app.py
```

## License

MIT
