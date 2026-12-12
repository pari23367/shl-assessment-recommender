"""Lexical retrieval over the catalog.

BM25 rather than embeddings, on purpose. With 377 short records the tokens that
discriminate are product nouns -- "Java 8", "OPQ32r", "Verify G+" -- and a sentence
encoder blurs exactly those. Staying lexical also means no index to build at startup
and nothing that can fail when the LLM endpoint is unreachable, which CONTRACT.md
section 3 rule 4 requires /health to survive.
"""
import math
import re
from collections import Counter

from .catalog import Catalog, Item

_TOKEN = re.compile(r"[a-z0-9+#.]+")

# Conversational filler plus words that appear in nearly every catalog record. Left in,
# they make every document look alike and flatten the ranking.
STOP = set("""a an the and or of for to in on at by as with from this that it is are be was were
we i you our your they them he she need needs needed want wants looking hire hiring hired role
roles job jobs candidate candidates test tests testing assessment assessments solution solutions
new please would should could can will about into over under than then there their what which who
how why when where some any all more most other another same such only own very s t don now
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in (w.strip(".") for w in _TOKEN.findall(text.lower()))
            if t and t not in STOP]


class BM25:
    """Standard Okapi BM25 with an inverted index, so scoring touches only the
    documents that contain a query term instead of all 377 every time."""

    def __init__(self, catalog: Catalog, k1: float = 1.5, b: float = 0.75):
        self.catalog, self.k1, self.b = catalog, k1, b
        docs = [tokenize(item.search_text()) for item in catalog.items]
        self.length = [len(d) for d in docs]
        self.avgdl = (sum(self.length) / len(docs)) if docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, doc in enumerate(docs):
            for term, freq in Counter(doc).items():
                self.postings.setdefault(term, []).append((index, freq))
        total = len(docs)
        self.idf = {
            term: math.log(1 + (total - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def score(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = {}
        for term in tokenize(query):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for index, freq in plist:
                norm = 1 - self.b + self.b * self.length[index] / (self.avgdl or 1)
                scores[index] = scores.get(index, 0.0) + \
                    idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        return scores

    def search(self, queries: list[str], k: int = 30, per_query: int = 25,
               wanted_types: set[str] | None = None,
               excluded: list[str] | None = None) -> list[Item]:
        """Fuse one ranked list per need with reciprocal rank fusion.

        The recruiter's "Java developer who works with stakeholders" is two needs. A
        single concatenated query is dominated by the Java tokens and no personality
        test ever surfaces, which costs Recall@5 because the labelled shortlists span
        a technical, a cognitive and a personality item. RRF lets every need put its
        own top items through regardless of the others' absolute scores.
        """
        fused: dict[int, float] = {}
        for query in queries:
            if not query or not query.strip():
                continue
            scores = self.score(query)
            ranked = sorted(scores, key=lambda i: -scores[i])[:per_query]
            for rank, index in enumerate(ranked):
                fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)

        items = [self.catalog.by_id[i] for i in sorted(fused, key=lambda i: -fused[i])]

        if excluded:
            needles = [e.lower().strip() for e in excluded if e and e.strip()]
            items = [i for i in items
                     if not any(n in i.name.lower() for n in needles)]

        if wanted_types:
            # A soft preference, not a filter: a requested type floats to the top but
            # nothing is discarded, so an over-eager type guess cannot empty the list.
            preferred = [i for i in items if set(i.codes) & wanted_types]
            rest = [i for i in items if i not in preferred]
            items = preferred + rest

        return items[:k]
