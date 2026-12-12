"""Read the sample conversations in sample_cases/ into something scoreable.

Each file is a transcript. The shortlist in the LAST markdown table of a file is the
list the conversation settled on, so that is the ground truth we score Recall@5
against. User turns are the lines quoted under a **User** heading.
"""
import glob
import os
import re
from dataclasses import dataclass

URL = re.compile(r"https?://[^\s<>()\[\]|]+")
TURN = re.compile(r"^\*\*(User|Agent)\*\*\s*$", re.M)


@dataclass
class Case:
    name: str
    user_turns: list[str]
    expected: list[str]        # catalog URLs of the final shortlist

    @property
    def text(self) -> str:
        return " ".join(self.user_turns)


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Split a transcript into (speaker, body) pairs."""
    parts = TURN.split(markdown)
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def _tables(markdown: str) -> list[list[str]]:
    """URLs of every markdown table in the file, in order."""
    tables, current, in_table = [], [], False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            in_table = True
            found = URL.findall(stripped)
            if found:
                current.append(found[0].rstrip(".,;)"))
        elif in_table:
            if current:
                tables.append(current)
            current, in_table = [], False
    if current:
        tables.append(current)
    return tables


def load_case(path: str) -> Case:
    markdown = open(path, encoding="utf-8").read()
    user_turns = [
        " ".join(l.lstrip("> ").strip() for l in body.splitlines() if l.strip().startswith(">"))
        for speaker, body in _blocks(markdown) if speaker == "User"
    ]
    tables = _tables(markdown)
    return Case(
        name=os.path.splitext(os.path.basename(path))[0],
        user_turns=[t for t in user_turns if t],
        expected=tables[-1] if tables else [],
    )


def load_all(directory: str = "sample_cases") -> list[Case]:
    return [load_case(p) for p in sorted(glob.glob(os.path.join(directory, "*.md")),
                                         key=lambda p: (len(p), p))]


def recall_at_k(predicted: list[str], expected: list[str], k: int = 5) -> float:
    """Fraction of the expected shortlist that appears in the first k predictions."""
    if not expected:
        return 0.0
    top = {u.rstrip("/") for u in predicted[:k]}
    return sum(1 for e in expected if e.rstrip("/") in top) / len(expected)
