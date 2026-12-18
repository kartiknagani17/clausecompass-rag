# Design decisions (and interview answers)

ClauseCompass answers questions about a set of vendor contracts (Master Subscription
Agreements). The corpus has 12 contracts that share the same clause template and the same
boilerplate, and differ only in their commercial terms (notice periods, uptime, liability cap,
data retention and so on). That is what real vendor paperwork looks like, and it is the
hardest case for RAG, because every contract "sounds the same" to an embedding model.

Stack: LangChain (LCEL chains, text splitter, structured output) · Chroma (persistent vector
store, metadata filters) · OpenAI `text-embedding-3-small` for embeddings and `gpt-4.1-mini`
for generation (both configurable in `.env`).

---

## 1. Which chunking strategy, and why?

**Recursive character splitting** (`RecursiveCharacterTextSplitter`), 700 characters with 100
of overlap, with a separator order tuned for contracts:

```
section break  →  clause break  →  line  →  sentence (". ")  →  "; "  →  ", "  →  word
```

**Why recursive over the other options:**

- **Fixed-size** splitting cuts wherever the character count runs out. In contracts that is
  dangerous: it can separate a number from the thing it qualifies (*"…on ninety (90) days'"* |
  *"prior written notice"*), or split a clause from its exception. Recursive splitting only
  falls back to smaller boundaries when a piece is still too big, so a chunk is almost always
  one or two whole clauses.
- **Semantic chunking** embeds every sentence at index time and splits where similarity between
  neighbours drops. On legal boilerplate, neighbouring sentences are all similar, so breakpoints
  are noisy and chunk sizes unpredictable. It also costs an extra embedding call per sentence at
  ingest, and the gain over recursive splitting is small when the document already has
  clear structure.
- Contracts **already have structure** (numbered sections and clauses). Recursive splitting gets
  most of the benefit of structure-aware chunking cheaply: the PDF cleaner rebuilds one
  paragraph per clause (pypdf returns broken lines) and marks section headings with a double
  blank line, so the splitter's top-priority separator is "section break" and the next is
  "clause break".

**Why 700/100:** clauses here are 200 to 400 characters, so 700 fits 1 to 3 clauses, usually
from a single section. That's small enough for precise retrieval and big enough to keep a
clause together with its neighbour. The 100-character overlap means a clause that falls on a
boundary still appears whole in one of the two chunks.

**On top of the chunking:** every chunk gets metadata (`vendor`, `page`, `sections`) and a
*contextual header* prepended before embedding:

```
Contract: Bluefin Analytics Master Subscription Agreement
Section: 5. Termination

5.1 Customer may terminate this Agreement for convenience on ninety (90) days' prior …
```

The reason is in the next answer.

---

## 2. What was the biggest failure mode / hallucination, and how did we fix it?

**Failure: cross-contract contamination. The bot answered with the right kind of number from
the wrong vendor's contract.**

A real example from the baseline run: for *"What notice period applies if we terminate the
Bluefin Analytics agreement for convenience?"*, the top 5 chunks were Section 5 from
**Granite Payments, Kestrel CRM**, Bluefin Analytics, Ironbark Logistics and Lumen Ledger.
Two other vendors' clauses ranked above Bluefin's own. The clause text never names the vendor
(it says "Provider"), so "5.1 Customer may terminate … ninety (90) days" (Bluefin) and
"5.1 Customer may terminate … one hundred eighty (180) days" (Granite) embed to almost the same
vector. Given that context, the LLM is likely to answer with Granite's 180 days: fluent,
cited, and wrong.

Across all 96 test questions, only **28.5%** of the baseline's retrieved chunks came from the
right contract, and the right clause was in the top 5 only **29.2%** of the time. A second variant was **term confusion inside one contract**: the termination
section holds three different "notice" numbers (convenience notice, cure period, non-renewal
notice), and the model sometimes swapped them.

**Fixes, in layers:**

1. **Contextual chunk headers.** Prepend `Contract: <vendor> / Section: <heading>` to each chunk
   before embedding, so the vector itself encodes which contract and clause it is from.
2. **Metadata filtering.** Detect the vendor named in the question (full name or distinctive
   first word, e.g. "Bluefin's") and pass a Chroma `where={"vendor": ...}` filter. Then chunks
   from other contracts *cannot* be retrieved at all. This is the decisive fix.
3. **Prompt rules.** Answer only from the excerpts, use only the named vendor's excerpts, keep
   convenience notice, cure period and renewal notice apart, cite every fact as
   `[Vendor p.N]`, and say "I couldn't find that in the contracts." when the answer isn't there.
4. **Citation check.** After generation, every `[Vendor p.N]` citation is checked against the
   chunks actually retrieved. A citation that points anywhere else is flagged in the answer.
5. In compare mode, every extracted value must come with a **verbatim quote that is found in the
   retrieved text**, or the value is discarded.

**Measured effect** (96 questions, top 5 chunks, from [`eval/results.md`](../eval/results.md)):

| Config | Hit@1 | Hit@5 | MRR | Right-vendor chunks (VendorPrecision@5) |
|---|---|---|---|---|
| A. baseline | 4.2% | 29.2% | 0.116 | 28.5% |
| B. + contextual headers | 87.5% | 100% | 0.938 | 99.6% |
| C. + vendor filter (shipped) | 87.5% | 100% | 0.938 | 100% |

Contextual headers did most of the work: Hit@5 went from 29% to 100%. The metadata filter
closes the last gap and makes contamination *impossible* rather than just unlikely, which
matters more once the corpus grows past 12 contracts.

**What's still imperfect:** Hit@1 is 87.5%, not 100%. Almost all of the top-1 misses (11 of 12)
are *"How much notice do we need to stop the contract from auto-renewing?"*. Section
5 (Termination) outranks Section 4 (Term and Renewal) because both talk about "notice". The
right chunk is still in the top 5, so the answers were correct, but the next step would be a
reranker (a cross-encoder or an LLM rerank of the top 10) or hybrid BM25 + vector search, so
that exact phrases like "non-renewal" count for more.

---

## 3. How did we evaluate the accuracy of the RAG pipeline?

**Method: measured retrieval metrics** on a labelled golden set.

- `eval/golden_set.json` has **96 lookup questions** (8 question types × 12 contracts). Each is
  labelled with the contract and section that contain the answer. The labels are generated from
  the same ground-truth table that generated the PDFs, so they are exact.
- For each question we retrieve the top 5 chunks and compute:
  - **Hit@1 / Hit@5**: is a chunk from the right contract *and* the right section ranked
    first / in the top 5?
  - **MRR**: how high the first correct chunk ranks.
  - **VendorPrecision@5**: share of retrieved chunks from the right contract (the
    contamination metric).
- It runs as an **ablation over three configs**, so each fix is justified by a number, not a
  feeling.
- Misses are written to `eval/results.json` with what was retrieved instead, which is how
  failure modes are found.

Why retrieval metrics: in RAG, most wrong answers start as wrong retrieval. If the right clause
isn't in the context, no prompt can fix it. Retrieval metrics are also deterministic, cheap
(embedding calls only, a few cents) and need no LLM judge, so they can run on every change to
chunking or retrieval.

As a secondary check, `--answers` runs the full pipeline and applies deterministic string checks
(no LLM judge): the expected value appears in the answer, unanswerable questions get the refusal
sentence, and comparison answers name the right vendors.

**Results** (embeddings `text-embedding-3-small`, chat `gpt-4.1-mini`):

| | Score |
|---|---|
| Retrieval Hit@5 / MRR (shipped config) | 100% / 0.938 (baseline: 29.2% / 0.116) |
| Lookup answers correct | 96 / 96 |
| Unanswerable questions correctly refused | 4 / 4 |
| Comparison questions naming the right vendors | 7 / 7 |

The eval also caught a mistake in the eval itself. *"Does the Halcyon Mail agreement include a
non-compete?"* was labelled "must refuse", but the bot answered "No, it doesn't include one",
grounded in the clauses that do exist. That's a correct answer, so the label was fixed to
accept it. The lesson: yes/no questions about missing clauses aren't truly unanswerable.

**Honest caveat:** the corpus is synthetic and generated from a template, so real contracts
(scanned PDFs, tables, amendments that override earlier terms, inconsistent headings) would
score lower. The value of the harness is that it gives a baseline and catches regressions when
you change chunking or retrieval.

---

## 4. The bot answers simple factual questions well but fails at comparing a term across 50 PDFs. How would you solve it?

**Why plain RAG fails:** top-k retrieval returns about 5 chunks. A comparison across 50
contracts needs at least one specific chunk *from each contract*, so 45 or more are simply
missing and the model answers from a biased sample (or makes up the rest). Putting all 50
documents into the prompt instead is slow and expensive, and models lose details in the middle
of very long contexts.

**Solution, implemented in `clausecompass/compare.py`: route, then map-reduce over
documents.**

1. **Route.** `router.py` detects comparison questions ("which vendor…", "compare…",
   "longest…", or two or more vendors named) and sends them to the compare pipeline.
2. **Plan.** One LLM call with structured output turns the question into the attribute to
   compare plus a search query (e.g. "termination for convenience notice period", unit = days).
3. **Map, per document, in parallel.** For each contract, retrieve its top 4 chunks *with a
   metadata filter to that contract*, then extract a typed Pydantic record: `value`, normalised
   `number`, verbatim `quote`, `page`. Runs with `batch(max_concurrency=8)`.
4. **Verify.** Discard any value whose quote isn't actually in the retrieved text.
5. **Reduce.** Sort the structured rows and answer from that small table, not from raw text.
   The user sees the summary and the full table with quotes and pages.
6. **Cache.** Extractions are cached per (contract, attribute). Asking about the same term again,
   or adding contract 51, only costs the new extractions.

Cost and latency grow linearly with the number of documents, the calls run in parallel, and no
prompt ever holds more than one contract's excerpts. At larger scale the next step is to extract
the common terms **at ingest time** into a SQL table (one row per contract) and answer
comparisons with a query. That's the "structured extraction + text-to-SQL" pattern, and RAG
stays for the long-tail questions.
