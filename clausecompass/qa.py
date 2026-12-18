"""Single-contract question answering with citations and a citation check."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .retriever import ContractRetriever
from .store import get_llm

NOT_FOUND = "I couldn't find that in the contracts."

SYSTEM = f"""You are a contracts analyst answering questions about vendor agreements signed by Orbital Retail.

Rules:
1. Use ONLY the context excerpts below. Never use outside knowledge or typical industry terms.
2. Each excerpt is labelled with the vendor it comes from. If the question is about a specific vendor,
   use only that vendor's excerpts; numbers in other vendors' contracts are irrelevant.
3. Keep similar terms apart: notice to terminate for convenience, the cure period for breach, and the
   non-renewal notice are three different things.
4. Cite every fact with its excerpt label exactly as written, for example [Bluefin Analytics p.2].
5. Quote the key number or phrase from the contract.
6. If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Context excerpts:\n\n{context}\n\nQuestion: {question}"),
])

# Matches [Vendor p.2] and variants the model adds, like [Vendor p.2, Section 4.2].
CITATION_RE = re.compile(r"\[([^\[\],]+?),? p\.\s?(\d+)[^\[\]]*\]")


@dataclass
class Answer:
    question: str
    answer: str
    mode: str = "lookup"
    vendors: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)
    table: list[dict] | None = None


def label(doc: Document) -> str:
    return f"[{doc.metadata['vendor']} p.{doc.metadata['page']}]"


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(f"{label(d)}\n{d.page_content}" for d in docs)


def source_list(docs: list[Document]) -> list[dict]:
    return [{
        "vendor": d.metadata["vendor"],
        "page": d.metadata["page"],
        "sections": d.metadata.get("sections", ""),
        "source": d.metadata.get("source", ""),
        "text": d.page_content,
    } for d in docs]


def check_citations(answer: str, docs: list[Document]) -> list[str]:
    """Citations in the answer that don't point at a retrieved chunk (a hallucination signal)."""
    allowed = {(d.metadata["vendor"].lower(), int(d.metadata["page"])) for d in docs}
    bad = []
    for vendor, page in CITATION_RE.findall(answer):
        if (vendor.strip().lower(), int(page)) not in allowed:
            bad.append(f"[{vendor} p.{page}]")
    return bad


class QAPipeline:
    def __init__(self, settings: Settings, retriever: ContractRetriever | None = None):
        self.settings = settings
        self.retriever = retriever or ContractRetriever(settings)
        self.chain = PROMPT | get_llm(settings) | StrOutputParser()

    def answer(self, question: str, vendors: list[str] | None = None) -> Answer:
        vendors = self.retriever.detect(question) if vendors is None else vendors
        docs = self.retriever.retrieve(question, vendors=vendors)
        if not docs:
            return Answer(question, NOT_FOUND, vendors=vendors)
        text = self.chain.invoke({"context": format_context(docs), "question": question}).strip()
        bad = check_citations(text, docs)
        if bad:
            text += ("\n\n⚠️ Some citations above don't match the retrieved excerpts "
                     f"({', '.join(bad)}). Check the sources before relying on this answer.")
        return Answer(question, text, vendors=vendors, sources=source_list(docs), unverified_citations=bad)
