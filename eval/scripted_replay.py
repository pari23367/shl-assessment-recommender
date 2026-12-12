"""Replay the sample conversations against the agent, turn by turn.

Unlike eval/replay.py this does not use an LLM to play the user: it feeds each case's
own recorded user turns in order. That makes it deterministic and halves the token
cost, so it is the loop to iterate against. eval/replay.py stays as the closer
imitation of SHL's harness, where the user is simulated and may phrase things
differently.

Recall@5 is scored on the LAST response that carried a shortlist, which is what the
evaluator reads.

    python -m eval.scripted_replay            # needs OPENAI_API_KEY + OPENAI_BASE_URL
    python -m eval.scripted_replay --no-llm   # floor: retrieval only, no API key
"""
import argparse
import os
import sys
import time

from app.agent import Agent
from app.catalog import Catalog
from eval.cases import load_all, recall_at_k

CATALOG = "data/shl_product_catalog.json"


def run_case(agent: Agent, case, verbose: bool = False) -> tuple[float, dict, int]:
    history: list[dict] = []
    final = {"reply": "", "recommendations": [], "end_of_conversation": False}
    turns = 0

    for user_text in case.user_turns:
        history.append({"role": "user", "content": user_text})
        response = agent.chat(history)
        turns += 1

        # the contract's invariants, checked on every single turn
        assert set(response) == {"reply", "recommendations", "end_of_conversation"}
        assert isinstance(response["recommendations"], list)
        assert len(response["recommendations"]) <= 10
        for rec in response["recommendations"]:
            assert set(rec) == {"name", "url", "test_type"}
            assert rec["url"] in agent.catalog.urls, f"off-catalog URL: {rec['url']}"

        history.append({"role": "assistant", "content": response["reply"]})
        if response["recommendations"]:
            final = response
        if verbose:
            print(f"    U: {user_text[:88]}")
            print(f"    A: {response['reply'].splitlines()[0][:88]}"
                  f"   [{len(response['recommendations'])} recs]")

    predicted = [r["url"] for r in final["recommendations"]]
    return recall_at_k(predicted, case.expected, 5), final, turns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true",
                        help="force the retrieval-only fallback path (no API key needed)")
    parser.add_argument("--only", default="", help="e.g. C1,C4")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.no_llm:
        # Point the client at a refused port so every call fails fast and the agent
        # takes its fallback path. This measures the floor: what the system scores
        # with no model at all.
        os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
        os.environ["OPENAI_API_KEY"] = "dummy"
    elif not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENAI_BASE_URL"):
        print("OPENAI_API_KEY and OPENAI_BASE_URL must be set (or pass --no-llm).")
        return 2

    agent = Agent(Catalog.load(CATALOG))
    cases = load_all()
    if args.only:
        wanted = {c.strip().upper() for c in args.only.split(",")}
        cases = [c for c in cases if c.name.upper() in wanted]

    mode = "NO LLM (retrieval fallback)" if args.no_llm else "full pipeline"
    print(f"Scripted replay, {mode}, {len(cases)} cases\n")
    print(f"{'case':<6}{'turns':>6}{'recs':>6}{'R@5':>7}{'secs':>7}  missing from top 5")
    print("-" * 92)

    scores, elapsed_total = [], 0.0
    for case in cases:
        started = time.time()
        try:
            score, final, turns = run_case(agent, case, args.verbose)
        except AssertionError as exc:
            print(f"{case.name:<6}  CONTRACT VIOLATION: {exc}")
            scores.append(0.0)
            continue
        elapsed = time.time() - started
        elapsed_total += elapsed
        got = {r["url"].rstrip("/") for r in final["recommendations"][:5]}
        missing = [u.rsplit("/view/", 1)[-1].strip("/") for u in case.expected
                   if u.rstrip("/") not in got]
        scores.append(score)
        print(f"{case.name:<6}{turns:>6}{len(final['recommendations']):>6}"
              f"{score:>7.2f}{elapsed:>7.1f}  {', '.join(missing[:2]) or '-'}")

    mean = sum(scores) / len(scores) if scores else 0.0
    ceiling = sum(min(5, len(c.expected)) / len(c.expected) for c in cases) / len(cases)
    print("-" * 92)
    print(f"\nMean Recall@5 : {mean:.3f}")
    print(f"Ceiling       : {ceiling:.3f}  (some cases expect more than 5 items)")
    print(f"Share of ceiling reached: {mean / ceiling * 100:.0f}%")
    print(f"Total time    : {elapsed_total:.0f}s for {len(cases)} conversations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
