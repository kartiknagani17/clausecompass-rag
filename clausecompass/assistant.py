"""One entry point that routes each question to lookup or compare."""
from __future__ import annotations

from .compare import ComparePipeline
from .config import Settings
from .qa import Answer, QAPipeline
from .retriever import ContractRetriever
from .router import route


class ContractAssistant:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.retriever = ContractRetriever(self.settings)
        if not self.retriever.vendors:
            raise RuntimeError("The index is empty. Run `python -m clausecompass ingest` first.")
        self.qa = QAPipeline(self.settings, self.retriever)
        self._compare: ComparePipeline | None = None

    @property
    def comparer(self) -> ComparePipeline:
        if self._compare is None:
            self._compare = ComparePipeline(self.settings, self.retriever)
        return self._compare

    def ask(self, question: str, mode: str = "auto") -> Answer:
        vendors = self.retriever.detect(question)
        if mode == "auto":
            mode = route(question, vendors)
        if mode == "compare":
            return self.comparer.compare(question, vendors)
        return self.qa.answer(question, vendors)
