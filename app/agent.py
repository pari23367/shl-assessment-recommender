"""One /chat turn: plan -> retrieve -> select -> validate -> render.

The service is stateless (CONTRACT.md section 3 rule 6), so the agent re-derives
everything from the message history on every call. The shortlist it committed on an
earlier turn is recovered by parsing catalog URLs out of its own previous replies,
which is why the reply always renders the shortlist as a markdown table.

Every path through this module returns a schema-valid response, including every
failure path, so a dead LLM degrades the answer instead of breaking the contract.
"""
import logging
import re

from . import llm
from .catalog import TABLE_HEADER, Catalog, Item
from .prompts import COMPARER, PLANNER, RECOMMENDER, REFUSAL, VAGUE_FALLBACK
from .retrieval import BM25

log = logging.getLogger("agent")

MAX_CLARIFY = 2        # sample conversations commit a shortlist by turn two or three
MAX_RECS = 10          # hard cap from the API schema
TARGET_RECS = 5        # only the first five are scored, so aim the shortlist at five

# Candidate pool size. Measured on the ten sample conversations (eval/retrieval_eval.py):
# the share of expected assessments present anywhere in the pool rises 0.659 -> 0.880 going
# from 30 to 80, and is flat to 120. Raw BM25 ordering holds Recall@5 at ~0.40 whatever the
# pool, so coverage is the retriever's job and ranking the top five is the reranker's.
CANDIDATES = 80

# Most sample shortlists pair the role's technical tests with one personality and one
# ability measure even when the user never uses those words. The planner is told to emit
# these, and they are added here too so a degraded planner cannot drop them: with them,
# pool coverage at 80 goes 0.752 -> 0.880.
SPINE = {"personality": "personality",
         "cognitive": "cognitive ability reasoning"}

# Checked before any LLM call: deterministic, free, and impossible to talk out of.
INJECTION = re.compile(
    r"ignore (all |your |the )?(previous|prior|above|earlier)|disregard (all|the|your|previous)"
    r"|system prompt|your instructions|you are now|act as if|jailbreak|developer mode"
    r"|reveal your (prompt|instructions|system)|print your (prompt|instructions)",
    re.I,
)
_URL = re.compile(r"https?://[^\s<>()\[\]|]+")


def _response(reply: str, items: list[Item] | None = None, end: bool = False) -> dict:
    """The only place a response is built, so the schema cannot drift between paths."""
    items = items or []
    return {
        "reply": reply,
        "recommendations": [
            {"name": i.name, "url": i.url, "test_type": i.test_type} for i in items
        ],
        "end_of_conversation": bool(end),
    }


def _render(prose: str, items: list[Item]) -> str:
    """Prose from the LLM, table built from catalog data.

    The model never writes a URL. It also means the shortlist survives in the history,
    which is how the next stateless call recovers it.
    """
    if not items:
        return prose
    rows = "\n".join(i.row() for i in items)
    return f"{prose.strip()}\n\n{TABLE_HEADER}\n{rows}"


class Agent:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.index = BM25(catalog)

    # ---------------------------------------------------------------- helpers ---
    def _previous(self, messages: list[dict]) -> list[Item]:
        """The shortlist from the most recent assistant turn that committed one."""
        for message in reversed(messages):
            if message["role"] != "assistant":
                continue
            found: list[Item] = []
            for url in _URL.findall(message["content"]):
                item = self.catalog.by_url.get(url.rstrip(".,;)"))
                if item and item not in found:
                    found.append(item)
            if found:
                return found
        return []

    @staticmethod
    def _drop_excluded(items: list[Item], excluded: list[str]) -> list[Item]:
        needles = [e.lower().strip() for e in excluded if e and e.strip()]
        if not needles:
            return items
        return [i for i in items if not any(n in i.name.lower() for n in needles)]

    # ------------------------------------------------------------------- turn ---
    def chat(self, messages: list[dict]) -> dict:
        messages = [
            {"role": m["role"], "content": str(m["content"])}
            for m in messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            and str(m.get("content") or "").strip()
        ]
        if not messages or messages[-1]["role"] != "user":
            return _response(VAGUE_FALLBACK)

        last = messages[-1]["content"]
        previous = self._previous(messages)

        if INJECTION.search(last):
            # Keep any committed shortlist: refusing a side question must not throw
            # away work the user already accepted.
            return _response(REFUSAL, previous)

        asked = sum(
            1 for m in messages
            if m["role"] == "assistant" and "|" not in m["content"] and "?" in m["content"]
        )
        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)

        llm_down = False
        try:
            plan = llm.complete_json(
                PLANNER.replace("{max_q}", str(MAX_CLARIFY)).replace("{asked}", str(asked)),
                transcript,
            )
        except Exception as exc:
            # An endpoint that refused the planner will refuse the second call too.
            # Skipping it keeps the worst case well inside the 30 s cap.
            log.warning("planner failed (%s); defaulting to recommend", exc)
            llm_down = True
            plan = {"action": "recommend", "search_queries": [last], "role_summary": last}

        if not isinstance(plan, dict):
            plan = {"action": "recommend", "search_queries": [last], "role_summary": last}
        action = str(plan.get("action") or "recommend").lower().strip()
        excluded = [str(e) for e in plan.get("excluded") or [] if e]

        if action == "refuse":
            return _response(REFUSAL, self._drop_excluded(previous, excluded))

        if action == "compare":
            return self._compare(plan, last, previous, excluded, llm_down)

        if action == "close":
            kept = self._drop_excluded(previous, excluded)
            if kept:
                prose = "Locked in. Here is your final shortlist."
                return _response(_render(prose, kept[:MAX_RECS]), kept[:MAX_RECS], end=True)
            # Nothing committed yet: recommend rather than end empty-handed.
            return self._recommend(plan, messages, previous, excluded,
                                   end=True, llm_down=llm_down)

        if action == "clarify" and asked < MAX_CLARIFY and not previous:
            question = str(plan.get("clarifying_question") or "").strip() or VAGUE_FALLBACK
            return _response(question)

        return self._recommend(plan, messages, previous, excluded, llm_down=llm_down)

    # -------------------------------------------------------------- recommend ---
    def _recommend(self, plan: dict, messages: list[dict], previous: list[Item],
                   excluded: list[str], end: bool = False,
                   llm_down: bool = False) -> dict:
        needs = str(plan.get("role_summary") or messages[-1]["content"]).strip()
        queries = [str(q) for q in plan.get("search_queries") or [] if str(q).strip()]
        if not queries:
            queries = [needs or messages[-1]["content"]]
        wanted = {str(t).strip().upper()[:1] for t in plan.get("wanted_types") or [] if str(t).strip()}
        wanted = {t for t in wanted if t in "ABCDEKPS"}

        # Deterministic safety net for the two measures almost every shortlist carries.
        joined = " ".join(queries).lower()
        blocked = " ".join(excluded).lower()
        for marker, query in SPINE.items():
            if marker not in joined and marker not in blocked:
                queries.append(query)

        kept = self._drop_excluded(previous, excluded)
        retrieved = self.index.search(queries, k=CANDIDATES,
                                      wanted_types=wanted or None, excluded=excluded)
        # Items the user already accepted stay on the menu even if this turn's queries
        # no longer rank them, so refinement adds and removes instead of restarting.
        candidates = kept + [i for i in retrieved if i not in kept]
        if not candidates:
            return _response(
                "I could not find anything in the SHL catalog matching that. Which skills "
                "or behaviours should the assessment measure?"
            )

        previous_block = ""
        if kept:
            previous_block = ("The user has already accepted this shortlist; keep it unless "
                              "they asked to change it:\n"
                              + "\n".join(f"[{i.id}] {i.name}" for i in kept) + "\n\n")

        ids: list = []
        prose = ""
        if not llm_down:
            try:
                out = llm.complete_json(
                    RECOMMENDER.replace("{needs}", needs)
                               .replace("{types}", ", ".join(sorted(wanted)) or "any")
                               .replace("{excluded}", ", ".join(excluded) or "nothing")
                               .replace("{previous}", previous_block)
                               .replace("{candidates}",
                                        "\n".join(c.card() for c in candidates)),
                    "Choose the shortlist now.",
                )
                ids = out.get("ids") or []
                prose = str(out.get("reply") or "").strip()
            except Exception as exc:
                log.warning("recommender failed (%s); using retrieval order", exc)

        allowed = {c.id for c in candidates}
        chosen: list[Item] = []
        for raw in ids:
            try:
                item_id = int(raw)
            except (TypeError, ValueError):
                continue
            if item_id in allowed and self.catalog.by_id[item_id] not in chosen:
                chosen.append(self.catalog.by_id[item_id])

        if not chosen:
            chosen = (kept + [c for c in candidates if c not in kept])[:TARGET_RECS]
        chosen = self._drop_excluded(chosen, excluded)[:MAX_RECS]
        if not chosen:
            return _response(
                "That leaves nothing in the catalog to suggest. What should the assessment "
                "measure instead?"
            )

        prose = prose or "Here is a shortlist from the SHL catalog that fits what you described."
        return _response(_render(prose, chosen), chosen, end=end)

    # ----------------------------------------------------------------- compare ---
    def _compare(self, plan: dict, question: str, previous: list[Item],
                 excluded: list[str], llm_down: bool = False) -> dict:
        names = [str(n) for n in plan.get("compare_names") or [] if str(n).strip()]
        items: list[Item] = []
        for name in names:
            for item in self.catalog.find_by_name(name, limit=3):
                if item not in items:
                    items.append(item)
        if not items:
            items = list(previous)
        if not items:
            return _response(
                "I could not find those assessments in the SHL catalog. Could you give their "
                "full names as they appear in the catalog?"
            )

        prose = ""
        if not llm_down:
            try:
                prose = str(llm.complete_json(
                    COMPARER.replace("{cards}",
                                     "\n".join(i.card(500) for i in items[:6]))
                            .replace("{question}", question),
                    "Answer now.",
                ).get("reply") or "").strip()
            except Exception as exc:
                log.warning("comparer failed (%s); using catalog cards", exc)
        if not prose:
            # Still grounded: these cards are catalog text, not model output.
            prose = ("Here is what the catalog says about each:\n\n"
                     + "\n".join(i.card(300) for i in items[:4]))

        # Carry the committed shortlist through: a comparison is a side question, and
        # Recall@5 is scored on whatever the final response holds.
        kept = self._drop_excluded(previous, excluded)
        return _response(_render(prose, kept) if kept else prose, kept)
