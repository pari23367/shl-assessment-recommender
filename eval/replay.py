"""End-to-end replay against a running service, mirroring the evaluator.

An LLM plays the hiring manager from each sample case's own user turns, answers
questions truthfully, says it has no preference when asked something the case does
not cover, and stops when the agent commits a shortlist. Recall@5 is scored on the
final response, exactly as the assignment defines it.

Needs OPENAI_API_KEY and OPENAI_BASE_URL, and the service already running:

    uvicorn app.main:app --port 8000          # terminal one
    python -m eval.replay                     # terminal two
"""
import argparse
import json
import sys

import requests

from app import llm
from eval.cases import Case, load_all, recall_at_k

MAX_USER_TURNS = 8        # CONTRACT.md: eight user turns, each followed by a reply

PERSONA = """You are a hiring manager talking to an SHL assessment recommender.

These are the things you know about your own situation, in the order you would
naturally bring them up:
{facts}

Rules:
- Reply with ONE short message, the way a busy person types.
- Answer the agent's question truthfully from the facts above.
- If it asks something the facts do not cover, say you have no strong preference.
- When the agent has given you a shortlist you are happy with, say so and stop.

Return JSON only: {"message": "<your message>", "done": <true|false>}"""


def simulate(case: Case, base_url: str, verbose: bool = False) -> tuple[float, int, dict]:
    facts = "\n".join(f"- {t}" for t in case.user_turns)
    messages: list[dict] = []
    final: dict = {"reply": "", "recommendations": [], "end_of_conversation": False}

    for _ in range(MAX_USER_TURNS):
        if not messages:
            user_text = case.user_turns[0]
        else:
            try:
                turn = llm.complete_json(PERSONA.replace("{facts}", facts),
                                         json.dumps(messages), temperature=0.3)
                user_text = str(turn.get("message") or "").strip()
            except Exception as exc:
                print(f"  [simulated user failed: {exc}]")
                break
            if not user_text:
                break
        messages.append({"role": "user", "content": user_text})

        response = requests.post(f"{base_url}/chat", json={"messages": messages}, timeout=30)
        response.raise_for_status()
        body = response.json()
        assert set(body) == {"reply", "recommendations", "end_of_conversation"}, body
        assert isinstance(body["recommendations"], list), body
        assert len(body["recommendations"]) <= 10, body

        messages.append({"role": "assistant", "content": body["reply"]})
        if body["recommendations"]:
            final = body
        if verbose:
            print(f"    user: {user_text[:90]}")
            print(f"    bot : {body['reply'].splitlines()[0][:90]}"
                  f"  [{len(body['recommendations'])} recs]")
        if body["end_of_conversation"]:
            break

    predicted = [r["url"] for r in final["recommendations"]]
    return recall_at_k(predicted, case.expected, 5), len(messages) // 2, final


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", default="sample_cases")
    parser.add_argument("--only", default="", help="comma-separated case names, e.g. C1,C4")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    cases = load_all(args.cases)
    if args.only:
        wanted = {c.strip().upper() for c in args.only.split(",")}
        cases = [c for c in cases if c.name.upper() in wanted]

    scores = []
    print(f"{'case':<6}{'turns':>6}{'recs':>6}{'R@5':>7}  missing from top 5")
    for case in cases:
        score, turns, final = simulate(case, args.url.rstrip("/"), args.verbose)
        got = {r["url"].rstrip("/") for r in final["recommendations"][:5]}
        missing = [u.rsplit("/view/", 1)[-1].strip("/") for u in case.expected
                   if u.rstrip("/") not in got]
        scores.append(score)
        print(f"{case.name:<6}{turns:>6}{len(final['recommendations']):>6}{score:>7.2f}  "
              f"{', '.join(missing[:3]) or '-'}")

    mean = sum(scores) / len(scores) if scores else 0.0
    print(f"\nMean Recall@5 over {len(scores)} cases: {mean:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
