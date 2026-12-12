# Approach

## What it does

A **stateless** FastAPI service. The recruiter describes a role in plain words, the agent
asks a question if it needs one, then returns a shortlist of SHL assessments with catalog
URLs. Every `POST /chat` carries the full history; the service stores nothing.

## How one turn works

It is a **RAG** pipeline with an LLM at both ends:

1. **Guard.** A regex catches obvious **prompt injection** before any LLM call.
2. **Planner (LLM).** Reads the whole history, returns structured JSON: an action
   (clarify / recommend / compare / refuse / close), a running summary of the role, and
   one short **search query per need**.
3. **Retrieve (BM25).** Each query is scored separately and the ranked lists are merged
   with **reciprocal rank fusion (RRF)**, producing a **candidate pool** of 80.
4. **Rerank (LLM).** The model picks ids from that pool only. It never sees the catalog.
5. **Validate.** Unknown ids dropped, duplicates removed, capped at 10. URLs are looked
   up by id, never generated, so a **hallucinated** URL is structurally impossible.

The reply renders the shortlist as a markdown table. That is deliberate: because the
service is stateless, the next call recovers the current shortlist by parsing catalog
URLs out of its own previous reply. That is how "drop the OPQ32r" edits a list instead of
starting over.

## Step 1: the catalog, and a bug worth reporting

377 assessments, 8 test types. Types arrive as full names (`Knowledge & Skills`), but the
API wants letters (`K`).

My first mapping took each name's **first letter**. It looked right and passed my
hand-written fixtures. On the real catalog it was wrong:

| | letters produced | items with no type |
|---|---|---|
| first-letter mapping | A C D K P S — **no B, no E** | 10 |
| explicit lookup table | A B C D E K P S | 0 |

Two causes. `Assessment Exercises` is **E**, not A. And the catalog spells it
`Biodata & Situational Judgment` while the docs spell it `Judgement`, so 17 items matched
nothing. I found it by printing the letter distribution and noticing B and E were absent.
There is now a test asserting all eight resolve.

## Step 2: retrieval, measured not guessed

I used **BM25**, not embeddings. The useful tokens here are product names — "Java 8",
"OPQ32r", "Verify G+" — and a sentence encoder blurs those ("Java" near "JavaScript").
BM25 rewards the exact token, builds in 12 ms, and answers in under 1 ms. It also avoids
the contract's Chroma/embedding rules and cannot fail at startup.

I scored retrieval alone against the 10 sample conversations (43 expected assessments),
using the final table in each file as ground truth. **No LLM calls, so anyone can rerun
it:** `python -m eval.retrieval_eval`.

| retrieval configuration | Recall@5 | pool coverage |
|---|---|---|
| single concatenated query, pool 30 | 0.402 | 0.684 |
| one query per sentence + RRF, pool 30 | 0.362 | 0.690 |
| + personality/cognitive queries, pool 80 | 0.402 | **0.880** |

Ceiling is 0.971, because some cases expect more than 5 items.

Two things came out of this. **Pool coverage rose 0.684 → 0.880** by widening the pool to
80 and always adding a "personality" and a "cognitive ability" query — OPQ32r is in most
expected shortlists even when the user never says the word. And raw Recall@5 stayed near
0.40 whatever I changed. So retrieval's job is **coverage**, and ordering the top five is
the **reranker's** job. That is why the architecture splits the two.

## Step 3: guardrails

- **Refuse** off-topic, legal and injection attempts — but keep an agreed shortlist, so a
  HIPAA side question (case C7) does not throw away accepted work.
- **Clarify** at most twice, then commit. The samples settle a shortlist by turn 2–3.
- **Closing turn keeps the shortlist.** Recall@5 is scored on the final response, so
  closing with `recommendations: []` would score zero on every polite goodbye. Every
  sample case repeats its table on close, and so does this agent.
- **Every failure path returns valid JSON.** If the planner cannot reach the endpoint the
  second call is skipped, which cut the worst case from **9.6 s to 4.7 s**, well inside
  the 30 s cap. The agent then falls back to retrieval order and still answers.

## How I tested

**1. Unit probes** — `pytest -q`, 25 tests, mocked LLM, no network or API key. They cover
the schema on every path, catalog-only URLs, hallucinated ids dropped, injection refused
without an LLM call, the clarify budget, refinement, long histories, and the closing-turn
shortlist. All 25 pass.

**2. Retrieval ablation** — the table above, deterministic and free.

**3. Contract checks** — the service was started exactly as the validator does (dummy key,
unreachable LLM, port 8937). `/health` returned 200 in **2 s** against a 120 s limit; all
three malformed bodies returned 422; `GET /chat` returned 405; the OpenAPI response model
is exactly `reply, recommendations, end_of_conversation` with items `name, url, test_type`.

**4. End-to-end** — `eval/replay.py` runs an LLM-simulated recruiter against the live
service and scores Recall@5 on the final response, as the real harness does.
<!-- Run `python -m eval.replay` with your key and paste the mean Recall@5 here. -->

## What didn't work

- **Splitting the user's text into sentences** made things *worse* (0.402 → 0.362). Long
  noisy sentences are not concept queries. Decomposition only helps when each query is one
  short concept, which is why the planner is told to write them that way.
- **Adding the personality/cognitive queries to a single combined query** dropped
  Recall@5 to 0.272 while raising coverage. More evidence that ordering belongs to the
  reranker, not to retrieval.
- **Trusting hand-written fixtures** for the type mapping, as above.

## AI tools

Claude Code (Opus) was used to scaffold the FastAPI app, the BM25 index and the test
suite, and to run the ablations. I set the architecture, wrote the prompts, and chose the
pool size and spine queries from the measurements above.
