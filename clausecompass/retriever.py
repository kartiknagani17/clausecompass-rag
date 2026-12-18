"""Vendor-aware retrieval: detect which contract(s) a question is about, then filter to them."""
from __future__ import annotations

import re

from langchain_core.documents import Document

from .config import Settings
from .store import list_vendors, open_store

# First words too generic to identify a vendor on their own.
GENERIC = {"the", "data", "cloud", "global", "digital", "smart", "first", "united", "general", "my", "our"}


def vendor_aliases(vendor: str) -> list[str]:
    aliases = [vendor.lower()]
    first = vendor.split()[0].lower()
    if first not in GENERIC and len(first) > 2:
        aliases.append(first)
    return aliases


def detect_vendors(question: str, vendors: list[str]) -> list[str]:
    """Vendors named in the question, by full name or distinctive first word ('Bluefin's SLA')."""
    q = question.lower()
    found = []
    for v in vendors:
        if any(re.search(rf"\b{re.escape(a)}\b", q) for a in vendor_aliases(v)):
            found.append(v)
    return found


class ContractRetriever:
    def __init__(self, settings: Settings, collection: str | None = None, use_vendor_filter: bool = True):
        self.settings = settings
        self.store = open_store(settings, collection)
        self.vendors = list_vendors(self.store)
        self.use_vendor_filter = use_vendor_filter

    def detect(self, question: str) -> list[str]:
        return detect_vendors(question, self.vendors)

    def retrieve(self, query: str, k: int | None = None, vendors: list[str] | None = None) -> list[Document]:
        """Top-k chunks. If `vendors` is None they are detected from the query (when filtering is on)."""
        k = k or self.settings.top_k
        if vendors is None:
            vendors = self.detect(query) if self.use_vendor_filter else []
        where = None
        if vendors:
            where = {"vendor": vendors[0]} if len(vendors) == 1 else {"vendor": {"$in": vendors}}
        return self.store.similarity_search(query, k=k, filter=where)
