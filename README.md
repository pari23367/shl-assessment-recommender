# SHL Conversational Assessment Recommender

A stateless FastAPI service that takes a recruiter from a vague intent — *"we need a
solution for senior leadership"* — to a grounded shortlist of SHL Individual Test
Solutions, through conversation.

Built for the SHL Labs live coding assignment. See **[APPROACH.md](APPROACH.md)** for the
design decisions and the measurements behind them, and **[CONTRACT.md](CONTRACT.md)** for
the submission rules this repo follows.

## Results

| Measurement | Result |
|---|---|
| **Mean Recall@5** on the 10 sample conversations | **0.640** (66% of the 0.971 ceiling) |
| Retrieval-only baseline (no reranking) | 0.402 |
| Degraded floor (LLM unreachable) | 0.211 |
| Candidate pool coverage @80 | 0.880 |
| `scripts/validate_submission.sh` | **READY** — 23 passed, 0 failed, 0 warnings |
| Unit probes | 25 / 25 passing |
| Contract compliance over 38 replayed turns | 0 schema violations, 0 off-catalog URLs |
| `/health` with the LLM unreachable | 200 in ~2 s (limit 120 s) |
| Worst-case `/chat` latency, LLM unreachable | 4.7 s (limit 30 s) |
| Docker image | builds in 37 s, 0.05 GB |

The reranker closes **59%** of the gap between raw retrieval (0.402) and what the
candidate pool allows (0.820). That measurement is why the pipeline has two LLM calls.

## How it works

One turn, at most two LLM calls:

1. **Guard** — a regex refuses obvious prompt injection before any LLM call.
2. **Planner (LLM)** — reads the whole history, returns an action (clarify / recommend /
   compare / refuse / close), a running summary of the role, and one short search query
   per distinct need.
3. **Retrieve (BM25)** — each query is scored separately over the 377 assessments and the
   ranked lists are fused with reciprocal rank fusion into a pool of 80.
4. **Rerank (LLM)** — the model picks ids from a numbered menu of that pool. It never
   sees the catalog.
5. **Validate** — unknown ids dropped, duplicates removed, capped at 10, then names and
   URLs are looked up **by id**. The model never emits a URL, so returning one that is not
   in the catalog is structurally impossible.

The reply renders the shortlist as a markdown table. That is deliberate: the service
stores nothing, so the next call recovers the current shortlist by parsing catalog URLs
out of its own previous reply. That is how *"drop the OPQ32r"* edits a list rather than
restarting one.

Retrieval is lexical, not vector-based — the discriminating tokens here are product names
("Java 8", "OPQ32r", "Verify G+") and a sentence encoder blurs exactly those. The index
builds in 12 ms and queries in under 1 ms, so there is nothing to rebuild at startup and
nothing that can fail when the LLM endpoint is down.

## Run it

```bash
cp .env.example .env          # add your key and base URL
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

Interactive API docs at `http://localhost:8000/docs`.

With Docker, exactly as the evaluator runs it:

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e PORT=8000 \
  -e OPENAI_API_KEY=... -e OPENAI_BASE_URL=... shl-recommender
```

## API

| Route | Purpose |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `POST /chat` | `{"messages": [...]}` -> `{"reply", "recommendations", "end_of_conversation"}` |

```bash
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hiring a mid-level Java developer"}]}'
```

`recommendations` is always an array: `[]` while clarifying or refusing, 1–10 items once
the agent commits. `test_type` is the comma-separated letter code derived from the item's
catalog `keys`.

## Layout

```
app/catalog.py           catalog loading, test-type letter mapping, fuzzy name lookup
app/retrieval.py         BM25 index and reciprocal rank fusion
app/agent.py             one turn: plan -> retrieve -> select -> validate -> render
app/prompts.py           planner, recommender and comparer prompts
app/llm.py               client for the OpenAI-compatible endpoint
app/main.py              FastAPI routes and the response schema

eval/cases.py            parses sample_cases/ into scoreable ground truth
eval/retrieval_eval.py   retrieval-only ablation, no LLM calls, free to run
eval/scripted_replay.py  full pipeline over each case's recorded user turns
eval/replay.py           full pipeline with an LLM-simulated recruiter

tests/                   25 behaviour probes with a mocked LLM
```

Four runtime dependencies: `fastapi`, `uvicorn`, `pydantic`, `openai`. BM25, rank fusion
and the catalog index are standard library.

## Checks

```bash
pip install -r requirements-dev.txt

pytest -q                               # 25 probes: no network, no API key
python -m eval.retrieval_eval           # retrieval ablation: no API key
python -m eval.scripted_replay --no-llm # degraded floor: no API key
python -m eval.scripted_replay          # the real number; needs the key
./scripts/validate_submission.sh        # contract check; needs docker, curl, jq
```

`eval/scripted_replay.py` asserts the response schema, the 10-item cap and catalog-only
URLs on **every** turn, not just the last one.
