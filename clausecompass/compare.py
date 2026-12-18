"""Cross-contract comparison with map-reduce extraction.

Plain top-k RAG fails at "compare X across 50 contracts": k=5 chunks can't cover 50
documents, and stuffing 50 documents into one prompt is slow, expensive and lossy.

Instead:
  1. PLAN    one LLM call turns the question into the attribute to look up.
  2. MAP     for every contract (in parallel), retrieve the top chunks *filtered to that
             contract* and extract the attribute into a typed record with a verbatim quote.
  3. VERIFY  drop the value if its quote isn't actually in the retrieved text.
  4. REDUCE  answer from the small structured table, not from raw text.

Each map call sees ~4 chunks, so the cost grows linearly with the number of contracts and
no prompt ever holds more than one contract. Extractions are cached per
(collection, vendor, attribute), so repeated questions about the same term are instant.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import Settings
from .qa import Answer, format_context
from .retriever import ContractRetriever
from .store import get_llm


class AttributePlan(BaseModel):
    attribute: str = Field(description="Short name of the contract term to compare, e.g. 'termination for convenience notice period'")
    search_query: str = Field(description="A query to find this term in one contract, using contract wording")
    unit: Optional[str] = Field(description="Unit for normalising values, e.g. 'days', 'hours', 'percent', 'months'; null if not numeric")


class Extraction(BaseModel):
    found: bool = Field(description="True only if the excerpts state this term for this contract")
    value: Optional[str] = Field(description="The value as the contract states it, short, e.g. '90 days' or 'not permitted'")
    number: Optional[float] = Field(description="Value as a number in the requested unit, for sorting; null if not numeric or not permitted")
    quote: Optional[str] = Field(description="Exact sentence from the excerpts that states the value, copied verbatim")
    page: Optional[int] = Field(description="Page number from the excerpt label")


PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You plan comparisons across vendor contracts. Identify the single contract term the user "
               "wants compared and how to search for it."),
    ("human", "{question}"),
])

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You extract one term from excerpts of ONE vendor contract ({vendor}). Use only the excerpts. "
               "If the contract says the right doesn't exist (e.g. 'may not terminate for convenience'), set "
               "found=true, value='not permitted', number=null. If the excerpts don't state the term, set "
               "found=false. The quote must be copied verbatim from the excerpts."),
    ("human", "Term: {attribute}\nUnit for `number`: {unit}\n\nExcerpts:\n\n{context}"),
])

REDUCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the comparison table, which was extracted from each contract "
               "with a verified quote. Name vendors explicitly, mention ties, and say which vendors don't state "
               "the term. Be concise."),
    ("human", "Question: {question}\n\nTable (JSON):\n{table}"),
])


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_is_grounded(quote: str | None, context: str) -> bool:
    if not quote:
        return False
    q = _norm(quote).strip(" .\"'")
    return len(q) >= 12 and q in _norm(context)


def to_markdown(rows: list[dict]) -> str:
    lines = ["| Vendor | Value | Page | Quote |", "|---|---|---|---|"]
    for r in rows:
        quote = (r.get("quote") or "").replace("|", "/")
        lines.append(f"| {r['vendor']} | {r.get('value') or '—'} | {r.get('page') or '—'} | {quote[:140]} |")
    return "\n".join(lines)


class ComparePipeline:
    def __init__(self, settings: Settings, retriever: ContractRetriever | None = None):
        self.settings = settings
        self.retriever = retriever or ContractRetriever(settings)
        llm = get_llm(settings)
        self.planner = PLAN_PROMPT | llm.with_structured_output(AttributePlan)
        self.extractor = EXTRACT_PROMPT | llm.with_structured_output(Extraction)
        self.reducer = REDUCE_PROMPT | llm
        self.cache_path = settings.persist_dir / "extraction_cache.json"

    # -- cache -----------------------------------------------------------------
    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            return json.loads(self.cache_path.read_text())
        return {}

    def _save_cache(self, cache: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(cache, indent=1))

    def _key(self, vendor: str, attribute: str) -> str:
        return f"{self.retriever.store._collection.name}|{vendor}|{_norm(attribute)}"

    # -- pipeline --------------------------------------------------------------
    def extract_all(self, plan: AttributePlan, vendors: list[str]) -> list[dict]:
        cache = self._load_cache()
        rows: dict[str, dict] = {}
        todo, inputs, contexts = [], [], []
        for v in vendors:
            key = self._key(v, plan.attribute)
            if key in cache:
                rows[v] = cache[key]
                continue
            docs = self.retriever.retrieve(plan.search_query, k=self.settings.compare_k, vendors=[v])
            ctx = format_context(docs)
            todo.append(v)
            contexts.append(ctx)
            inputs.append({"vendor": v, "attribute": plan.attribute, "unit": plan.unit or "n/a", "context": ctx})

        results = self.extractor.batch(inputs, config={"max_concurrency": self.settings.max_concurrency},
                                       return_exceptions=True) if inputs else []
        for v, ctx, res in zip(todo, contexts, results):
            if isinstance(res, Exception):
                row = {"vendor": v, "found": False, "value": None, "number": None, "quote": None,
                       "page": None, "verified": False, "error": str(res)}
            else:
                row = {"vendor": v, **res.model_dump()}
                row["verified"] = row["found"] and quote_is_grounded(row["quote"], ctx)
                if row["found"] and not row["verified"]:
                    # The model claimed a value it can't back with a real quote: don't trust it.
                    row.update(found=False, value=None, number=None,
                               note="discarded: quote not found in the contract text")
                cache[self._key(v, plan.attribute)] = row
            rows[v] = row
        self._save_cache(cache)
        return [rows[v] for v in vendors]

    def compare(self, question: str, vendors: list[str] | None = None) -> Answer:
        vendors = vendors or self.retriever.detect(question)
        if len(vendors) < 2:
            vendors = self.retriever.vendors  # compare across every contract
        plan: AttributePlan = self.planner.invoke({"question": question})
        rows = self.extract_all(plan, vendors)
        rows.sort(key=lambda r: (r.get("number") is None, -(r.get("number") or 0)))
        slim = [{k: r.get(k) for k in ("vendor", "value", "number", "page", "found")} for r in rows]
        summary = self.reducer.invoke({"question": question, "table": json.dumps(slim, indent=1)}).content
        answer = f"{summary.strip()}\n\n**Compared term:** {plan.attribute}\n\n{to_markdown(rows)}"
        sources = [{"vendor": r["vendor"], "page": r.get("page"), "sections": "", "source": "",
                    "text": r.get("quote") or ""} for r in rows if r.get("verified")]
        return Answer(question, answer, mode="compare", vendors=vendors, sources=sources, table=rows)
