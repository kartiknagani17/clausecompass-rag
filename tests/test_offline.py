"""Offline tests: no API key needed (deterministic fake embeddings, no LLM calls)."""
from __future__ import annotations

from pathlib import Path

import pytest

from clausecompass.compare import quote_is_grounded
from clausecompass.config import Settings
from clausecompass.ingest import build_index, chunk_contract, clean_page, extract_vendor
from clausecompass.qa import check_citations
from clausecompass.retriever import ContractRetriever, detect_vendors
from clausecompass.router import route

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = ROOT / "data" / "contracts"
VENDORS = ["Bluefin Analytics", "Cedarline Cloud", "Driftwood Data", "Kestrel CRM"]


@pytest.fixture(scope="session", autouse=True)
def corpus():
    if not list(CONTRACTS.glob("*.pdf")):
        from scripts.generate_corpus import generate
        generate()


@pytest.fixture()
def settings(tmp_path):
    return Settings().with_(persist_dir=tmp_path / "chroma", embeddings_provider="fake")


def test_vendor_extracted_from_preamble():
    text = 'This Agreement is made between Bluefin Analytics, Inc.\n("Provider") and Orbital Retail Ltd.'
    assert extract_vendor(text, Path("x.pdf")) == "Bluefin Analytics"
    assert extract_vendor("no preamble", Path("kestrel_crm_msa.pdf")) == "Kestrel Crm"


def test_clean_page_rebuilds_paragraphs():
    raw = "5. Termination\n5.1 Customer may terminate this Agreement for\nconvenience on ninety (90) days'\n5.2 Either party"
    out = clean_page(raw)
    assert "for convenience on ninety (90) days'" in out
    assert "\n\n\n5. Termination" in "\n\n\n" + out.lstrip("\n")
    assert "\n\n5.2 Either party" in out


def test_chunks_have_metadata_headers_and_size(settings):
    chunks = chunk_contract(CONTRACTS / "bluefin_analytics_msa.pdf", settings)
    assert chunks and all(c.metadata["vendor"] == "Bluefin Analytics" for c in chunks)
    assert all(c.page_content.startswith("Contract: Bluefin Analytics") for c in chunks)
    body_lengths = [len(c.page_content.split("\n\n", 1)[1]) for c in chunks]
    assert max(body_lengths) <= settings.chunk_size
    conv = [c for c in chunks if "for convenience on ninety (90) days" in c.page_content]
    assert conv and "5. Termination" in conv[0].metadata["sections"]


def test_chunks_without_headers(settings):
    chunks = chunk_contract(CONTRACTS / "bluefin_analytics_msa.pdf", settings, contextual_headers=False)
    assert not any(c.page_content.startswith("Contract:") for c in chunks)


def test_detect_vendors():
    assert detect_vendors("What uptime does Bluefin commit to?", VENDORS) == ["Bluefin Analytics"]
    assert detect_vendors("Is Kestrel CRM's liability cap lower than Cedarline's?", VENDORS) == ["Cedarline Cloud", "Kestrel CRM"]
    assert detect_vendors("What is the governing law?", VENDORS) == []
    # 'Data' alone is generic and must not match Driftwood Data
    assert detect_vendors("How long is data retained?", VENDORS) == []


@pytest.mark.parametrize("q,vendors,expected", [
    ("What uptime does Bluefin commit to?", ["Bluefin Analytics"], "lookup"),
    ("Which vendor keeps our data the longest?", [], "compare"),
    ("Compare liability caps across all contracts", [], "compare"),
    ("Is Kestrel's cap lower than Cedarline's?", ["Kestrel CRM", "Cedarline Cloud"], "compare"),
    ("What is the governing law?", [], "lookup"),
    ("Which law governs the Bluefin agreement?", ["Bluefin Analytics"], "lookup"),
])
def test_router(q, vendors, expected):
    assert route(q, vendors) == expected


def test_index_and_vendor_filter(settings):
    info = build_index(settings)
    assert info["documents"] == 12 and len(info["vendors"]) == 12
    r = ContractRetriever(settings)
    docs = r.retrieve("What uptime does Granite Payments commit to?", k=5)
    assert docs and {d.metadata["vendor"] for d in docs} == {"Granite Payments"}
    unfiltered = ContractRetriever(settings, use_vendor_filter=False).retrieve("anything", k=20)
    assert len({d.metadata["vendor"] for d in unfiltered}) > 1


def test_rebuild_is_idempotent(settings):
    a = build_index(settings)["chunks"]
    b = build_index(settings)["chunks"]
    r = ContractRetriever(settings)
    assert a == b == len(r.store.get()["ids"])


def test_citation_check_flags_wrong_vendor(settings):
    from langchain_core.documents import Document
    docs = [Document(page_content="x", metadata={"vendor": "Bluefin Analytics", "page": 2})]
    assert check_citations("90 days [Bluefin Analytics p.2]", docs) == []
    assert check_citations("180 days [Granite Payments p.2]", docs) == ["[Granite Payments p.2]"]
    assert check_citations("60 days [Bluefin Analytics p.2, Section 4.2]", docs) == []
    assert check_citations("60 days [Granite Payments p.2, Section 4.2]", docs) == ["[Granite Payments p.2]"]


def test_quote_grounding():
    ctx = "5.1 Customer may terminate this Agreement for convenience on\nninety (90) days' prior written notice."
    assert quote_is_grounded("Customer may terminate this Agreement for convenience on ninety (90) days'", ctx)
    assert not quote_is_grounded("Customer may terminate on thirty (30) days' notice", ctx)
    assert not quote_is_grounded(None, ctx)
