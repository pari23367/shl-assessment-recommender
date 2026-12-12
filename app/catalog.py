"""Load the SHL product catalog (Individual Test Solutions) into a uniform list of items.

Two things about the supplied scrape drive the choices here:

1. It does not parse with a strict JSON reader: one product name contains a literal
   newline. We read it with ``strict=False`` rather than editing the supplied data.
2. Test types arrive as full names in a ``keys`` array, not the letter codes the API
   schema requires. Deriving the letter from the name's first character is wrong --
   "Assessment Exercises" is E, not A -- so TYPE_CODES is keyed on the exact strings
   that appear in the data, taken from CONTRACT.md section 4.
"""
import json
import re
from dataclasses import dataclass, field

# Exact catalog `keys` value -> letter code. See CONTRACT.md section 4.
TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
# Spelling variants seen in the wild, so a future re-scrape cannot silently drop a type.
TYPE_ALIASES = {
    "biodata & situational judgement": "B",   # British spelling
    "personality & behaviour": "P",
    "development and 360": "D",
}
CODE_NAMES = {v: k for k, v in TYPE_CODES.items()}

_WS = re.compile(r"\s+")


def _clean(value) -> str:
    """Collapse the stray newlines and padding the scrape left in some fields."""
    return _WS.sub(" ", str(value or "")).strip()


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [_clean(v) for v in value if _clean(v)]
    return [s for s in (_clean(p) for p in re.split(r"[,;|]", str(value))) if s]


def type_code(name: str) -> str | None:
    """Letter code for one catalog `keys` value, or None if it is unrecognised."""
    cleaned = _clean(name)
    if cleaned in TYPE_CODES:
        return TYPE_CODES[cleaned]
    if len(cleaned) == 1 and cleaned.upper() in CODE_NAMES:
        return cleaned.upper()
    return TYPE_ALIASES.get(cleaned.lower())


@dataclass
class Item:
    id: int
    name: str
    url: str
    keys: list[str] = field(default_factory=list)
    description: str = ""
    job_levels: list[str] = field(default_factory=list)
    duration: str = ""
    languages: list[str] = field(default_factory=list)
    remote: str = ""
    adaptive: str = ""

    @property
    def codes(self) -> list[str]:
        """Letter codes, de-duplicated, in the canonical A B C D E K P S order."""
        found = {c for c in (type_code(k) for k in self.keys) if c}
        return [c for c in "ABCDEKPS" if c in found]

    @property
    def test_type(self) -> str:
        """The `test_type` string for the API response, e.g. "C, K"."""
        return ", ".join(self.codes)

    def search_text(self) -> str:
        """Field the BM25 index is built over. The name is repeated because an exact
        product-name hit ("Java 8", "OPQ32r") is a much stronger signal than prose."""
        return " ".join([self.name, self.name, " ".join(self.keys),
                         " ".join(self.job_levels), self.description])

    def card(self, max_desc: int = 240) -> str:
        """Compact text shown to the LLM. The only grounding it gets, so no invention."""
        desc = self.description[:max_desc]
        return (f"[{self.id}] {self.name} | types: {self.test_type or '?'}"
                f" | levels: {', '.join(self.job_levels[:5]) or '-'}"
                f" | duration: {self.duration or '-'}\n    {desc}")

    def row(self) -> str:
        """Markdown table row. The shortlist is rendered into `reply` so that the next
        stateless call can recover it by parsing URLs out of the history."""
        langs = ", ".join(self.languages[:4]) or "-"
        if len(self.languages) > 4:
            langs += f" (+{len(self.languages) - 4} more)"
        return (f"| {self.name} | {self.test_type or '-'} | {self.duration or '-'} "
                f"| {langs} | <{self.url}> |")


TABLE_HEADER = ("| Name | Test Type | Duration | Languages | URL |\n"
                "|---|---|---|---|---|")


class Catalog:
    def __init__(self, items: list[Item]):
        self.items = items
        self.by_id = {i.id: i for i in items}
        self.by_url = {i.url: i for i in items}
        self.urls = set(self.by_url)

    def __len__(self) -> int:
        return len(self.items)

    @classmethod
    def load(cls, path: str) -> "Catalog":
        with open(path, encoding="utf-8") as fh:
            raw = json.loads(fh.read(), strict=False)  # strict=False: see module docstring
        if isinstance(raw, dict):
            raw = next((v for v in raw.values() if isinstance(v, list)), [])
        items: list[Item] = []
        seen: set[str] = set()
        for rec in raw:
            if not isinstance(rec, dict):
                continue
            name, url = _clean(rec.get("name")), _clean(rec.get("link") or rec.get("url"))
            if not name or not url or url in seen:
                continue
            seen.add(url)
            items.append(Item(
                id=len(items), name=name, url=url,
                keys=_as_list(rec.get("keys") or rec.get("test_type")),
                description=_clean(rec.get("description")),
                job_levels=_as_list(rec.get("job_levels")),
                duration=_clean(rec.get("duration")),
                languages=_as_list(rec.get("languages")),
                remote=_clean(rec.get("remote")),
                adaptive=_clean(rec.get("adaptive")),
            ))
        return cls(items)

    @staticmethod
    def _initials(name: str) -> str:
        """"Global Skills Assessment" -> "gsa". Used to resolve acronyms the user types."""
        return "".join(w[0] for w in re.findall(r"[A-Za-z0-9]+", name)).lower()

    def find_by_name(self, text: str, limit: int = 5) -> list[Item]:
        """Fuzzy lookup for comparison questions ("OPQ", "GSA", "Verify G+").

        Ordered by how exact the match is: whole-word, then substring, then acronym
        built from word initials, then edit distance. The acronym pass matches
        initials rather than a squashed substring, because "gsa" appears inside
        "Email WritinG SAles" and would otherwise win over Global Skills Assessment.
        """
        import difflib
        needle = _clean(text).lower()
        if not needle:
            return []
        hits: list[Item] = []

        def add(matches: list[Item], cap: int = 3) -> None:
            """Each pass contributes at most `cap` items, so a pass that matches many
            near-identical products cannot crowd out a better match from a later pass."""
            taken = 0
            for item in sorted(matches, key=lambda i: len(i.name)):
                if taken >= cap:
                    return
                if item not in hits:
                    hits.append(item)
                    taken += 1

        word = re.compile(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])")
        add([i for i in self.items if word.search(i.name.lower())])
        # Token prefix, so "OPQ" also reaches the OPQ32r instrument and not only the
        # OPQ-prefixed report products, which are shorter and would otherwise fill the list.
        prefix = re.compile(rf"(?<![a-z0-9]){re.escape(needle)}[a-z0-9]")
        add([i for i in self.items if prefix.search(i.name.lower())])
        add([i for i in self.items if needle in i.name.lower()])
        if needle.isalpha() and 2 <= len(needle) <= 6:
            add([i for i in self.items if self._initials(i.name).startswith(needle)], cap=2)
        if not hits:
            names = {i.name.lower(): i for i in self.items}
            close = difflib.get_close_matches(needle, list(names), n=limit, cutoff=0.6)
            add([names[n] for n in close], cap=limit)
        return hits[:limit]
