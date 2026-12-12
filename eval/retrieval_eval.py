"""Retrieval-only Recall@5 over sample_cases/. Makes no LLM calls, so it is free,
deterministic and runnable without an API key.

It isolates the retriever from the agent. If the right assessment is not in the
candidate pool, no amount of prompting can put it in the shortlist, so the pool
coverage number is the ceiling for everything downstream.

    python -m eval.retrieval_eval
"""
import re
import sys

from app.catalog import Catalog
from app.retrieval import BM25
from eval.cases import load_all, recall_at_k

CATALOG = "data/shl_product_catalog.json"
SENTENCE = re.compile(r"[.;!?\n]| - ")


def single_query(case) -> list[str]:
    """Baseline: everything the user said, as one query."""
    return [case.text]


def sentence_queries(case) -> list[str]:
    """Mechanical stand-in for the planner's decomposition: one query per sentence.
    Not as clean as the planner's concept queries, but it needs no LLM, so the
    comparison between the two columns is reproducible by anyone."""
    parts = [p.strip() for p in SENTENCE.split(case.text) if len(p.strip()) > 8]
    return parts or [case.text]


def evaluate(index: BM25, cases, build_queries, k: int = 5, pool: int = 30) -> tuple[float, float]:
    recalls, ceilings = [], []
    for case in cases:
        items = index.search(build_queries(case), k=pool)
        urls = [i.url for i in items]
        recalls.append(recall_at_k(urls, case.expected, k))
        ceilings.append(recall_at_k(urls, case.expected, pool))
    return sum(recalls) / len(recalls), sum(ceilings) / len(ceilings)


def main() -> int:
    catalog = Catalog.load(CATALOG)
    index = BM25(catalog)
    cases = load_all()

    best_possible = sum(min(5, len(c.expected)) / len(c.expected) for c in cases) / len(cases)
    print(f"{len(cases)} cases, {sum(len(c.expected) for c in cases)} expected assessments")
    print(f"Best achievable mean Recall@5 (some cases expect >5 items): {best_possible:.3f}\n")

    print(f"{'retrieval configuration':<42}{'Recall@5':>10}{'pool@30':>10}")
    print("-" * 62)
    for label, builder in (("BM25, single concatenated query", single_query),
                           ("BM25, one query per sentence + RRF", sentence_queries)):
        r5, pool = evaluate(index, cases, builder)
        print(f"{label:<42}{r5:>10.3f}{pool:>10.3f}")

    print("\nper case (one query per sentence):")
    print(f"{'case':<6}{'expected':>9}{'R@5':>7}{'pool@30':>9}  missed from pool")
    for case in cases:
        items = index.search(sentence_queries(case), k=30)
        urls = [i.url for i in items]
        missed = [u.rsplit("/view/", 1)[-1].strip("/") for u in case.expected
                  if u.rstrip("/") not in {x.rstrip("/") for x in urls}]
        print(f"{case.name:<6}{len(case.expected):>9}"
              f"{recall_at_k(urls, case.expected, 5):>7.2f}"
              f"{recall_at_k(urls, case.expected, 30):>9.2f}  {', '.join(missed[:3]) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
