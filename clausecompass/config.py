"""Settings, read from environment variables (and .env) with sensible defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("CONTRACTS_DIR", str(ROOT / "data" / "contracts"))))
    persist_dir: Path = field(default_factory=lambda: Path(_env("CHROMA_DIR", str(ROOT / ".chroma"))))
    collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "contracts"))

    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "gpt-4.1-mini"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "text-embedding-3-small"))
    # "openai" for real use; "fake" gives deterministic offline embeddings for tests only.
    embeddings_provider: str = field(default_factory=lambda: _env("EMBEDDINGS_PROVIDER", "openai"))

    # Chunking: recursive character splitting (see docs/DESIGN_DECISIONS.md for why).
    chunk_size: int = 700
    chunk_overlap: int = 100

    top_k: int = 5             # chunks retrieved for a lookup question
    compare_k: int = 4         # chunks retrieved per document in compare mode
    max_concurrency: int = 8   # parallel per-document extraction calls in compare mode

    def with_(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)
