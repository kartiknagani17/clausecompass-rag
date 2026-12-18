"""Evaluate the pipeline against the labelled golden set.

Primary method: measured retrieval metrics. Every lookup question in eval/golden_set.json
is labelled with the contract (vendor) and section that contain its answer, so retrieval
can be scored with no human judgement:

  Hit@1    the top chunk is from the right contract AND the right section
  Hit@5    at least one of the top 5 chunks is
  MRR      mean reciprocal rank of the first correct chunk
  VendorPrecision@5   share of the top 5 chunks that come from the right contract
                      (directly measures cross-contract contamination)

It runs three configurations as an ablation, so you can see what each fix bought:
  A. baseline           plain chunks, no vendor filter
  B. + context headers  chunks prefixed with "Contract: <vendor> / Section: <heading>"
  C. + vendor filter    B plus a metadata filter to the contract named in the question (shipped config)

With --answers it also runs the full pipeline (config C) and scores the answers with
deterministic string checks: expected value present, refusal on unanswerable questions,
and the right vendors named for comparison questions.

  python -m eval.run_eval              # retrieval metrics only (embedding cost only, ~cents)
  python -m eval.run_eval --answers    # plus end-to-end answer checks (LLM calls)
  python -m eval.run_eval --rebuild    # re-index both collections first
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from clausecompass.config import Settings
from clausecompass.ingest import build_index
from clausecompass.retriever import ContractRetriever
from clausecompass.store import collection_exists

HERE = Path(__file__).resolve().parent
HEADERS, BASELINE = "contracts", "contracts_baseline"
CONFIGS = [
    ("A. baseline", BASELINE, False),
    ("B. + context headers", HEADERS, False),
    ("C. + vendor filter (shipped)", HEADERS, True),
]


def relevant(doc, item) -> bool:
    return doc.metadata["vendor"] == item["vendor"] and item["section"] in doc.metadata["sections"]


def score_retrieval(retriever: ContractRetriever, items: list[dict], k: int = 5) -> dict:
    hit1 = hitk = rr = vprec = 0.0
    misses = []
    for item in items:
        docs = retriever.retrieve(item["question"], k=k)
        flags = [relevant(d, item) for d in docs]
        hit1 += bool(flags and flags[0])
        hitk += any(flags)
        rr += next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
        vprec += sum(d.metadata["vendor"] == item["vendor"] for d in docs) / max(len(docs), 1)
        if not any(flags):
            misses.append({"question": item["question"],
                           "got": [f"{d.metadata['vendor']} / {d.metadata['sections']}" for d in docs[:3]]})
    n = len(items)
    return {"Hit@1": hit1 / n, f"Hit@{k}": hitk / n, "MRR": rr / n, f"VendorPrecision@{k}": vprec / n,
            "n": n, "misses": misses}


def score_answers(settings: Settings, golden: dict) -> dict:
    from clausecompass.assistant import ContractAssistant
    from clausecompass.qa import NOT_FOUND

    bot = ContractAssistant(settings)
    out = {"lookup": [], "unanswerable": [], "compare": []}
    for item in golden["lookup"]:
        ans = bot.ask(item["question"], mode="lookup").answer
        ok = any(e.lower() in ans.lower() for e in item["expected_any"])
        out["lookup"].append({"question": item["question"], "ok": ok, "answer": ans})
    for item in golden["unanswerable"]:
        ans = bot.ask(item["question"], mode="lookup").answer
        accepted = [NOT_FOUND] + item.get("also_accept", [])
        ok = any(a.lower() in ans.lower() for a in accepted)
        out["unanswerable"].append({"question": item["question"], "ok": ok, "answer": ans})
    for item in golden["compare"]:
        ans = bot.ask(item["question"], mode="compare").answer
        summary = ans.split("**Compared term:**")[0]
        ok = all(v.lower() in summary.lower() for v in item["expected_vendors"])
        out["compare"].append({"question": item["question"], "ok": ok, "expected": item["expected_vendors"], "answer": ans})
    return {name: {"accuracy": sum(r["ok"] for r in rows) / len(rows), "n": len(rows),
                   "failures": [r for r in rows if not r["ok"]]} for name, rows in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="Also score end-to-end answers (uses the chat model)")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild both index collections first")
    args = ap.parse_args()

    settings = Settings()
    if settings.embeddings_provider == "fake":
        settings = settings.with_(embed_model="FAKE (offline test, scores are meaningless)")
    golden =json.loads((HERE / "golden_set.json").read_text())

    for name, headers in ((HEADERS, True), (BASELINE, False)):
        if args.rebuild or not collection_exists(settings, name):
            print(f"Indexing collection '{name}' (contextual headers={headers}) ...")
            build_index(settings, contextual_headers=headers, collection=name)

    t0 = time.time()
    results = {"run_at": datetime.now().isoformat(timespec="seconds"), "embed_model": settings.embed_model,
               "chat_model": settings.chat_model, "chunk_size": settings.chunk_size,
               "chunk_overlap": settings.chunk_overlap, "retrieval": {}}
    for label, collection, use_filter in CONFIGS:
        r = ContractRetriever(settings, collection=collection, use_vendor_filter=use_filter)
        results["retrieval"][label] = score_retrieval(r, golden["lookup"], k=settings.top_k)

    if args.answers:
        print("Scoring end-to-end answers ...")
        results["answers"] = score_answers(settings, golden)
    results["seconds"] = round(time.time() - t0, 1)

    k = settings.top_k
    lines = [f"# Evaluation results ({results['run_at']})", "",
             f"Embeddings `{settings.embed_model}`, chat `{settings.chat_model}`, "
             f"recursive chunks {settings.chunk_size}/{settings.chunk_overlap}, "
             f"{len(golden['lookup'])} labelled lookup questions over 12 contracts.", "",
             "## Retrieval", "",
             f"| Config | Hit@1 | Hit@{k} | MRR | VendorPrecision@{k} |", "|---|---|---|---|---|"]
    for label, m in results["retrieval"].items():
        lines.append(f"| {label} | {m['Hit@1']:.1%} | {m[f'Hit@{k}']:.1%} | {m['MRR']:.3f} | {m[f'VendorPrecision@{k}']:.1%} |")
    if "answers" in results:
        lines += ["", "## End-to-end answers (config C)", "", "| Question set | Accuracy | n |", "|---|---|---|"]
        for name, m in results["answers"].items():
            lines.append(f"| {name} | {m['accuracy']:.1%} | {m['n']} |")
    report = "\n".join(lines) + "\n"

    (HERE / "results.md").write_text(report, encoding="utf-8")
    (HERE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(report)
    print("Full details (including misses and failed answers): eval/results.json")


if __name__ == "__main__":
    main()
