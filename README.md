# ClauseCompass

A RAG assistant for vendor contracts, built with **LangChain**, **Chroma** and **OpenAI**.

Ask about one contract (*"How long does Granite Payments keep our data after termination?"*)
and get a cited answer. Ask across all of them (*"Which vendor has the longest notice period
to terminate?"*) and get a comparison table with a verbatim quote and page for every contract.

The sample corpus is 12 fictional SaaS vendor contracts that share one template and differ only
in their terms. That's the realistic, hard case where naive RAG mixes vendors up.

## How it works

```
PDFs ──► clean (rebuild clauses) ──► recursive character chunks (700/100)
         + metadata {vendor, page, sections} + "Contract / Section" header ──► OpenAI embeddings ──► Chroma

question ──► router ─┬─ lookup:  detect vendor ─► Chroma search filtered to that vendor (k=5)
                     │           ─► answer only from excerpts, cite [Vendor p.N] ─► citation check
                     └─ compare: plan attribute ─► for EACH contract in parallel: filtered retrieval
                                 ─► typed extraction + verbatim quote ─► drop unverified quotes
                                 ─► answer from the comparison table (cached per contract+term)
```

| File | What it does |
|---|---|
| `clausecompass/ingest.py` | PDF text cleanup, recursive chunking, section metadata, contextual headers, indexing |
| `clausecompass/store.py` | Chroma + OpenAI model factories |
| `clausecompass/retriever.py` | Vendor detection and metadata-filtered retrieval |
| `clausecompass/router.py` | Lookup vs compare routing |
| `clausecompass/qa.py` | Grounded answer chain, citations, citation check |
| `clausecompass/compare.py` | Map-reduce comparison across all contracts |
| `eval/run_eval.py` | Retrieval metrics + ablation, optional end-to-end answer checks |
| `docs/DESIGN_DECISIONS.md` | Chunking choice, main failure mode and fix, evaluation, scaling comparisons |

## Setup

Python 3.10+.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your OpenAI key in it.

```powershell
python scripts/generate_corpus.py
```

```powershell
python -m clausecompass ingest
```

## Use

```powershell
python -m clausecompass ask "What uptime does Bluefin Analytics commit to?" --sources
```

```powershell
python -m clausecompass ask "Which vendor keeps our data the longest after termination?"
```

```powershell
streamlit run app.py
```

To use your own contracts, put the PDFs in `data/contracts/` (or set `CONTRACTS_DIR`) and re-run
`ingest`. The vendor name is read from the preamble (*"made between X, Inc. ("Provider")"*), or
from the file name if the preamble doesn't match.

## Evaluate

```powershell
python -m eval.run_eval
```

```powershell
python -m eval.run_eval --answers
```

The first command measures retrieval (Hit@1, Hit@5, MRR, VendorPrecision@5) on 96 labelled
questions for three configs (baseline, + contextual headers, + vendor filter). It only makes
embedding calls. The second also scores end-to-end answers, including refusals on unanswerable
questions and comparison questions. Results go to `eval/results.md` and `eval/results.json`.

Latest run (`text-embedding-3-small` + `gpt-4.1-mini`):

| Config | Hit@5 | MRR | Right-vendor chunks |
|---|---|---|---|
| Baseline | 29.2% | 0.116 | 28.5% |
| + contextual headers + vendor filter | 100% | 0.938 | 100% |

End to end: 96/96 lookups correct, 4/4 unanswerable questions handled correctly, 7/7
comparisons correct. Details and caveats are in `docs/DESIGN_DECISIONS.md`.

Offline unit tests (no API key needed):

```powershell
pytest
```

## Configuration (`.env`)

| Variable | Default |
|---|---|
| `OPENAI_API_KEY` | required |
| `CHAT_MODEL` | `gpt-4.1-mini` |
| `EMBED_MODEL` | `text-embedding-3-small` |
| `CHROMA_DIR` | `.chroma` |
| `CONTRACTS_DIR` | `data/contracts` |
