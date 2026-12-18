"""PDF -> clean paragraphs -> recursive character chunks with section metadata -> Chroma.

Two things here exist specifically to stop cross-document mix-ups (the main failure
mode of this project; see docs/DESIGN_DECISIONS.md):
  * every chunk carries `vendor`, `page` and `sections` metadata, so retrieval can be
    filtered to one contract;
  * with contextual headers on (the default), each chunk's text starts with
    "Contract: <vendor> ... Section: <heading>", so the embedding itself knows which
    contract and clause it belongs to, even though the clause text only says "Provider".
"""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import Settings
from .store import open_store, reset_collection

HEADING_LINE = re.compile(r"^(\d{1,2})\.\s+([A-Z][A-Za-z ,&/\-]{2,60})$")
SECTION_BREAK = "\x00"
CLAUSE_START = re.compile(r"^\d{1,2}\.\d{1,2}\s")
VENDOR_RE = re.compile(r"between\s+(.+?)(?:,\s*(?:Inc|LLC|Ltd|Limited|Corp)\.?)?\s*\(\s*\"?Provider", re.I)

# Highest priority first: section break (blank line x2), clause break, line, sentence, clause, word.
SEPARATORS = ["\n\n\n", "\n\n", "\n", ". ", "; ", ", ", " ", ""]


def read_pages(path: Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def extract_vendor(first_page: str, path: Path) -> str:
    """Vendor name from the preamble ('made between X, Inc. ("Provider")'), else from the filename."""
    m = VENDOR_RE.search(" ".join(first_page.split()))
    if m:
        return m.group(1).strip()
    stem = re.sub(r"_(msa|agreement|contract)$", "", path.stem, flags=re.I)
    return stem.replace("_", " ").title()


def clean_page(text: str) -> str:
    """Undo PDF line wrapping: rebuild one paragraph per heading or numbered clause.

    pypdf returns one line per printed line with no blank lines between paragraphs,
    so without this the splitter's "\\n" separator would cut mid-sentence.
    """
    paras: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            paras.append(" ".join(buf))
            buf.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if HEADING_LINE.match(line):
            flush()
            paras.append(SECTION_BREAK + line)
        elif CLAUSE_START.match(line):
            flush()
            buf.append(line)
        else:
            buf.append(line)
    flush()
    # Section headings get an extra blank line so the splitter prefers to cut there.
    return "\n\n".join(paras).replace("\n\n" + SECTION_BREAK, "\n\n\n").replace(SECTION_BREAK, "")


def make_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",
        add_start_index=True,
    )


def chunk_contract(path: Path, settings: Settings, contextual_headers: bool = True) -> list[Document]:
    pages = read_pages(path)
    vendor = extract_vendor(pages[0] if pages else "", path)
    splitter = make_splitter(settings)
    current_section = "Preamble"
    chunks: list[Document] = []

    for page_no, raw in enumerate(pages, start=1):
        text = clean_page(raw)
        headings = [(m.start(), f"{m.group(1)}. {m.group(2).strip()}")
                    for m in re.finditer(HEADING_LINE.pattern, text, flags=re.M)]
        for piece in splitter.create_documents([text]):
            start = piece.metadata["start_index"]
            end = start + len(piece.page_content)
            # Section in force where the chunk starts, plus any section that begins inside it.
            before = [h for pos, h in headings if pos <= start]
            inside = [h for pos, h in headings if start < pos < end]
            sections = [before[-1] if before else current_section] + inside
            sections = list(dict.fromkeys(sections))
            section_label = " | ".join(sections)

            body = piece.page_content.strip()
            content = (f"Contract: {vendor} Master Subscription Agreement\n"
                       f"Section: {section_label}\n\n{body}") if contextual_headers else body
            chunks.append(Document(
                page_content=content,
                metadata={
                    "vendor": vendor,
                    "source": path.name,
                    "page": page_no,
                    "sections": section_label,
                    "chunk_id": f"{path.stem}-p{page_no}-c{len(chunks)}",
                },
            ))
        if headings:
            current_section = headings[-1][1]
    return chunks


def build_index(settings: Settings, contextual_headers: bool = True, collection: str | None = None) -> dict:
    """(Re)build one Chroma collection from every PDF in settings.data_dir."""
    collection = collection or settings.collection
    pdfs = sorted(settings.data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {settings.data_dir}. Run scripts/generate_corpus.py first.")

    reset_collection(settings, collection)
    store = open_store(settings, collection)
    all_chunks: list[Document] = []
    for pdf in pdfs:
        all_chunks.extend(chunk_contract(pdf, settings, contextual_headers))

    for i in range(0, len(all_chunks), 128):
        batch = all_chunks[i:i + 128]
        store.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])

    vendors = sorted({d.metadata["vendor"] for d in all_chunks})
    return {"collection": collection, "documents": len(pdfs), "chunks": len(all_chunks), "vendors": vendors}
