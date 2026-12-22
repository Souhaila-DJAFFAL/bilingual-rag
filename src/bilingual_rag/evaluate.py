"""Measure retrieval and answers. Usage: python -m bilingual_rag.evaluate [--answers]"""

import argparse
import json
from pathlib import Path

from .config import Settings
from .pipeline import RagPipeline
from .retrieval import MODES, Retriever
from .text import numbers

OTHER = {"ar": "en", "en": "ar"}


def load_questions(path: str = "data/eval/questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def retrieval_scores(retriever: Retriever, questions: list[dict], mode: str, setting: str, k=5):
    """Hit@1, Hit@3 and MRR@5. A hit is a chunk from the section that holds the answer."""
    ranks = []
    for q in questions:
        doc_lang = q["lang"] if setting == "same" else OTHER[q["lang"]]
        found = [h.chunk.section for h in retriever.search(q["question"], k, doc_lang, mode)]
        ranks.append(found.index(q["section"]) + 1 if q["section"] in found else None)
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr@5": sum(1 / r for r in ranks if r) / n,
    }


def answer_scores(pipeline: RagPipeline, questions: list[dict]) -> tuple[dict, list[dict]]:
    """Check answers, citations and refusals over documents in both languages."""
    log = []
    for q in questions:
        result = pipeline.ask(q["question"])
        cited = {s.section for s in result.sources}
        log.append(
            q
            | {
                "answer": result.answer,
                "refused": result.refused,
                "reason": result.reason,
                "cited": sorted(cited),
                "citation_ok": q["section"] in cited,
                "facts_ok": set(q["facts"]) <= numbers(result.answer),
            }
        )
    answerable = [r for r in log if r["section"]]
    unanswerable = [r for r in log if not r["section"]]
    factual = [r for r in answerable if r["facts"]]

    def share(rows, test):
        return sum(map(test, rows)) / len(rows)

    return {
        "answered": share(answerable, lambda r: not r["refused"]),
        "cites the right section": share(answerable, lambda r: r["citation_ok"]),
        "states the right number": share(factual, lambda r: not r["refused"] and r["facts_ok"]),
        "refuses unanswerable": share(unanswerable, lambda r: r["refused"]),
    }, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true", help="also run the generator")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    pipeline = RagPipeline.from_settings(Settings())
    questions = load_questions()
    answerable = [q for q in questions if q["section"]]
    embedder, out = pipeline.retriever.embedder.name, Path(args.out)
    out.mkdir(exist_ok=True)

    lines = [
        f"# Retrieval, embedding model: {embedder}\n",
        "| Documents | Question | Method | Hit@1 | Hit@3 | MRR@5 |",
        "|:--|:--|:--|--:|--:|--:|",
    ]
    for setting in ("same", "other"):
        for lang in ("en", "ar"):
            subset = [q for q in answerable if q["lang"] == lang]
            for mode in MODES:
                s = retrieval_scores(pipeline.retriever, subset, mode, setting)
                cells = " | ".join(f"{v:.2f}" for v in s.values())
                lines.append(f"| {setting} language | {lang} | {mode} | {cells} |")
    (out / f"retrieval_{embedder}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if args.answers:
        scores, log = answer_scores(pipeline, questions)
        name = f"{pipeline.generator.name}_{embedder}".replace(":", "-").replace("/", "-")
        table = [f"# Answers, {pipeline.generator.name} + {embedder}\n", "| Check | Score |"]
        table += ["|:--|--:|"] + [f"| {k} | {v:.2f} |" for k, v in scores.items()]
        (out / f"answers_{name}.md").write_text("\n".join(table) + "\n", encoding="utf-8")
        rows = "\n".join(json.dumps(r, ensure_ascii=False) for r in log)
        (out / f"answers_{name}.jsonl").write_text(rows + "\n", encoding="utf-8")
        print("\n" + "\n".join(table))


if __name__ == "__main__":
    main()
