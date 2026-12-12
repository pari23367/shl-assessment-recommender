# Approach

A **stateless** FastAPI service. The recruiter describes a role in plain words, the agent
asks a question if it needs one, then returns a shortlist of SHL assessments with catalog
URLs. Every `POST /chat` carries the full history; the service stores nothing.

## How one turn works

A **RAG** pipeline with an LLM at both ends:

1. **Guard.** A regex catches obvious **prompt injection** before any LLM call.
2. **Planner (LLM).** Reads the history, returns structured JSON: an action (clarify /
   recommend / compare / refuse / close), a running summary of the role, and one short
   **search query per need**.
3. **Retrieve (BM25).** Each query is scored separately and the ranked lists merged with
   **reciprocal rank fusion**, giving a **candidate pool** of 80.
4. **Rerank (LLM).** The model picks ids from that pool only. It never sees the catalog.
5. **Validate.** Unknown ids dropped, duplicates removed, capped at 10. URLs are looked up
   by id, never generated, so a **hallucinated** URL is structurally impossible.

The reply renders the shortlist as a markdown table. That is deliberate: the service is
stateless, so the next call recovers the shortlist by parsing catalog URLs out of its own
previous reply. That is how "drop the OPQ32r" edits a list instead of restarting.

## The catalog, and a bug worth reporting

377 assessments, 8 test types. Types arrive as full names (`Knowledge & Skills`) but the
API wants letters (`K`). My first mapping took each name's **first letter**. It looked
right and passed my hand-written fixtures. On the real catalog it was wrong:

| mapping | letters produced | items with no type |
|---|---|---|
| first letter of the name | A C D K P S — **no B, no E** | 10 |
| explicit lookup table | A B C D E K P S | 0 |

`Assessment Exercises` is **E**, not A; and the catalog spells it `Biodata & Situational
Judgment` where the docs spell it `Judgement`, so 17 items matched nothing. I found it by
printing the letter distribution and noticing B and E were absent. A test now asserts all
eight resolve.

## Retrieval: BM25, chosen on evidence

The useful tokens here are product names — "Java 8", "OPQ32r", "Verify G+" — and a
sentence encoder blurs exactly those ("Java" near "JavaScript"). BM25 rewards the exact
token, builds in 12 ms, answers in under 1 ms, avoids the contract's Chroma rules, and
cannot fail at startup.

I scored against the 10 sample conversations (43 expected assessments), treating the final
table in each file as ground truth. The first four rows need no API key, so they are free
to rerun: `python -m eval.retrieval_eval`.

| configuration | Recall@5 | pool coverage |
|---|---|---|
| no LLM at all, retrieval fallback | 0.211 | — |
| BM25, single concatenated query, pool 30 | 0.402 | 0.684 |
| BM25, one query per sentence, pool 30 | 0.362 | 0.690 |
| + personality/cognitive queries, pool 80 | 0.402 | **0.880** |
| **full pipeline, LLM reranked** | **0.640** | 0.880 |
| perfect reranking of that pool | 0.820 | — |
| ceiling (some cases expect >5 items) | 0.971 | — |

Three findings drove the design. **Pool coverage rose 0.684 → 0.880** by widening the pool
to 80 and always adding a "personality" and a "cognitive ability" query — OPQ32r is in
most expected shortlists even when the user never says the word. **Raw Recall@5 stayed
near 0.40** whatever I changed in retrieval, so retrieval's job is coverage and ordering
the top five is the reranker's. And **the reranker closes 59%** of the gap between raw
retrieval and what the pool allows, which is what justifies the second LLM call.

Classifying all 43 expected assessments by why they were missed says where the headroom
is: 47% were **in the pool but ranked below 5** (OPQ32r sat at rank 9, 39 and 50 in three
cases), only 14% were **absent from the pool**, and 5% are unreachable because the case
expects more than five items. The remaining work is mostly in the reranker, not the
retriever. Hybrid retrieval with `text-embedding-3-small` would target that 14%; the
fusion code already supports a second ranking.

A caveat I would rather state than have found: pool size and the spine queries were tuned
on these ten public cases, so I expect the holdout traces to score lower.

## Guardrails

- **Refuse** off-topic, legal and injection attempts, but keep an agreed shortlist: a
  HIPAA side question (case C7) should not throw away accepted work.
- **Clarify** at most twice, then commit. The samples settle a shortlist by turn 2–3.
- **The closing turn keeps the shortlist.** Recall@5 is scored on the final response, so
  closing with `recommendations: []` scores zero on every polite goodbye. Every sample
  case repeats its table on close, and so does this agent.
- **Every failure path returns valid JSON.** If the planner cannot reach the endpoint the
  second call is skipped, cutting the worst case from **9.6 s to 4.7 s**, inside the 30 s
  cap; the agent falls back to retrieval order and still answers.

## How I tested

**Unit probes** — `pytest -q`, 25 tests, mocked LLM, no network: schema on every path,
catalog-only URLs, hallucinated ids dropped, injection refused without an LLM call, the
clarify budget, refinement, the closing-turn shortlist. All pass.

**Contract checks** — started exactly as the validator does (dummy key, unreachable LLM,
port 8937). `/health` returned 200 in **2 s** against a 120 s limit; malformed bodies
returned 422; the OpenAPI model is exactly `reply, recommendations, end_of_conversation`
with items `name, url, test_type`.

**End-to-end** — `eval/scripted_replay.py` replays each case's recorded user turns through
the full pipeline, asserting the schema and catalog-only URLs on **every** turn: 38 turns,
zero violations. `eval/replay.py` does the same with an LLM-simulated recruiter, closer to
the real harness but non-deterministic.

## What didn't work

- **Splitting the user's text into sentences** made it *worse* (0.402 → 0.362). Long noisy
  sentences are not concept queries; decomposition only helps when each query is one short
  concept, which is why the planner is told to write them that way.
- **Folding the spine queries into one combined query** dropped Recall@5 to 0.272 while
  still raising coverage — more evidence that ordering belongs to the reranker.
- **Trusting hand-written fixtures** for the type mapping, as above.

## AI tools

Claude Code (Opus) scaffolded the FastAPI app, the BM25 index and the test suite, and ran
the ablations. I set the architecture, wrote the prompts, and chose the pool size and
spine queries from the measurements above.
