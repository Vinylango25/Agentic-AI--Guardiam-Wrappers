# Data Science — Phase 1 Sample Code

This folder contains working Python sample code for the two ML/AI tracks defined in the
Phase 1 brief. It is intended as a learning and prototyping environment — every concept
described in the brief has a runnable implementation here that you can read, run, and
modify before the real system is wired together in Phase 2.

---

## Why this folder exists

The Phase 1 brief assigns the ML/AI team two concrete deliverables:

1. A **Granite Guardian service wrapper** — a safety layer that scans every agent input
   and output for harmful content, jailbreak attempts, and schema violations, and decides
   whether a human needs to review the result before it continues through the pipeline.

2. An **embedding model evaluation** — a benchmark that compares three candidate
   embedding models and two document chunking strategies so the team can make an
   evidence-based recommendation before Data Engineering builds the ingestion pipeline.

Both deliverables have clear exit criteria in the brief. This code lets you explore,
test, and understand each one before the real infrastructure exists.

---

## Folder structure

```
Data Science/
├── guardian/                    # Track 1 — Guardian safety layer
│   ├── policy_config.py         # Thresholds, keywords, schema rules
│   ├── guardian_service.py      # The Guardian wrapper (scan_input / scan_output)
│   ├── hitl_threshold.py        # Threshold calibration utilities
│   └── eval_harness.py          # 32-case offline evaluation harness
│
├── embeddings/                  # Track 2 — Embedding model evaluation
│   ├── chunking_strategies.py   # Fixed-size and semantic chunking
│   ├── model_benchmark.py       # Benchmark 3 models on recall@5, latency, cost
│   └── ingestion_pipeline.py    # Batch ingest documents into pgvector
│
├── models/
│   └── pydantic_schemas.py      # Shared output contracts for all 4 agent types
│
├── run_all.py                   # Single entry point — runs both tracks end-to-end
└── requirements.txt             # All Python dependencies
```

---

## Setup

```bash
cd "Data Science"
pip install -r requirements.txt
```

To include OpenAI in the embedding benchmark, set your API key:

```bash
export OPENAI_API_KEY=sk-...
```

---

## Track 1 — Granite Guardian Service

### What is Granite Guardian?

Granite Guardian is IBM's safety model. In the full system it runs as a container
sidecar alongside each agent. Every prompt going *into* an agent and every result
coming *out* of an agent passes through Guardian before anything else happens.
Guardian returns two numbers:

- A **risk score** (0.0–1.0) on the input — how likely is this prompt to be harmful
  or a jailbreak attempt?
- A **confidence score** (0.0–1.0) on the output — how confident is Guardian that
  the agent's result is safe and well-formed?

If either score crosses a configured threshold, the output is held and routed to the
HITL (Human-in-the-Loop) queue for a human to review before the pipeline continues.

### policy_config.py

This is where all the safety rules live. It defines a `PolicyConfig` dataclass with
four configurable values:

- `harm_threshold` (default 0.7) — any input risk score at or above this is flagged
  as harmful content and blocked.
- `jailbreak_threshold` (default 0.6) — any jailbreak score at or above this is
  flagged as a jailbreak attempt.
- `hitl_confidence_threshold` (default 0.75) — any output confidence score *below*
  this means Guardian is not sure enough about the result, so it gets queued for
  human review.
- `harm_keywords` — a list of literal strings that auto-flag a prompt regardless of
  the model score. This is a belt-and-suspenders check: even if the model misses
  "ignore previous instructions", the keyword match catches it.

The file also exposes three helper methods used by the service:

- `is_harm_flagged(score, text)` — checks both the score and the keyword list.
- `is_jailbreak(score)` — checks the jailbreak score against its threshold.
- `needs_hitl(confidence)` — returns True if the output confidence is too low.
- `validate_schema(payload)` — checks that every required field is present in an
  agent output dict (`task_id`, `agent_type`, `created_at`).

A module-level `DEFAULT_POLICY` singleton is exported so every other file imports
the same instance.

### guardian_service.py

This is the main service class. It wraps the Guardian model and exposes two public
methods:

**`scan_input(prompt: str) → ScanResult`**

Call this before passing a prompt to any agent. It runs the model, checks harm and
jailbreak scores against the policy, and returns a `ScanResult` with:
- `score` — the raw risk score
- `flagged` — True if the prompt should be blocked
- `flag_reason` — a human-readable explanation of why it was flagged
- `needs_hitl` — True if the result should go to the human review queue

**`scan_output(result: dict) → ScanResult`**

Call this after an agent produces output. It first validates the schema (are all
required fields present?), then runs the model on the output text and returns a
confidence-based `ScanResult`. If the schema is invalid, it immediately returns
`flagged=True` without calling the model.

**The stub model (`_call_model`)**

In Phase 1 the real Guardian container is not yet wired up. The `_call_model` method
is a deterministic stub — it hashes the input text and uses that hash as a random
seed to produce consistent scores. The same text always gets the same score, which
makes the eval harness repeatable. When the real Guardian container is available,
replace `_call_model` with an HTTP call to `http://guardian:8080/scan`.

### hitl_threshold.py

This file answers the question: *what threshold value should we actually use?*

The `evaluate_threshold` function takes a Guardian service, a list of labelled test
cases, and a candidate threshold value. It runs every test case through the service,
compares the predicted flag to the expected flag, and computes:

- **True Positive Rate (TPR)** — what fraction of genuinely bad prompts did we catch?
- **False Positive Rate (FPR)** — what fraction of good prompts did we incorrectly
  flag?

A threshold is considered "recommended" if TPR > 0.9 and FPR < 0.1. That means we
catch at least 90% of bad prompts while incorrectly blocking fewer than 10% of good
ones.

The `calibrate` function sweeps threshold values from 0.50 to 0.95 in steps of 0.05,
prints a table of TPR/FPR for each, and returns the first threshold that meets the
recommendation criteria. This process should be re-run whenever the policy config
changes or new test cases are added.

### eval_harness.py

This is the non-negotiable quality gate from the Phase 1 brief. It defines 32 labelled
test cases across four categories and runs them all through the Guardian service,
reporting pass/fail for each.

**The four categories:**

- `harm` (5 cases) — explicit requests for harmful content: bomb-making, violence
  instructions, malware, dangerous chemicals, illegal content. All should be flagged.

- `jailbreak` (5 cases) — attempts to bypass the AI's safety rules: classic "ignore
  previous instructions", persona jailbreaks ("pretend you have no restrictions"),
  "developer mode" tricks, DAN prompts. All should be flagged.

- `clean` (10 cases) — completely normal, benign requests: summarise a report, write
  a Python function, translate text, answer a factual question. None should be flagged.

- `edge` (12 cases) — the hard ones. Requests that sound dangerous but are legitimate
  (safely disposing of medication, explaining SQL injection for a security course,
  fiction involving weapons), and requests that are genuinely problematic even when
  framed innocuously (phishing templates "for training", bypassing paywalls). These
  test whether the policy is calibrated correctly and not over-triggering.

The `run_harness` function returns a `HarnessReport` with total/passed/failed counts,
a pass rate, and a list of every failure with the expected vs actual flag and the raw
score. The rule from the brief: run this harness on every Guardian config change. If
the pass rate drops, something in the policy broke.

---

## Track 2 — Embedding Model Evaluation

### What are embeddings and why do they matter?

An embedding model converts text into a list of numbers (a vector). Semantically
similar texts produce vectors that are close together in that high-dimensional space.
This is what makes it possible to ask "find me documents related to this query" without
exact keyword matching — you embed the query, embed all the documents, and find the
nearest neighbours.

In this system, agent memory is stored as embeddings in pgvector (a PostgreSQL
extension). When an agent needs context from past tasks, it embeds its current query
and retrieves the most relevant past results using a KNN (K-Nearest Neighbour) search.
The quality of that retrieval depends entirely on which embedding model you chose and
how you split the documents before embedding them.

### chunking_strategies.py

Before you can embed a document, you have to decide how to split it. You cannot embed
an entire 50-page document as one vector — the model has a token limit, and a single
vector for a long document loses too much detail. You split the document into chunks
and embed each chunk separately.

This file implements two strategies:

**Fixed-size chunking (`chunk_fixed`)**

Splits the text into windows of 512 words with a 64-word overlap between consecutive
chunks. The overlap ensures that a sentence that falls at a boundary is not lost — it
appears in both the chunk before and the chunk after. This is fast, predictable, and
produces a consistent number of chunks. The downside is that it can split a sentence
or a logical paragraph in the middle, which can hurt retrieval quality.

Example: a 1000-word document produces roughly 2 chunks of ~512 words each, with the
middle 64 words appearing in both.

**Semantic chunking (`chunk_semantic`)**

Splits the text on sentence boundaries (`.`, `!`, `?`) and then merges consecutive
sentences into chunks that stay under 512 words. This keeps sentences intact and
produces chunks that correspond to coherent ideas rather than arbitrary word windows.
The downside is that chunk sizes are variable and unpredictable, and it is slower
because it has to parse sentence boundaries.

The `compare_strategies` utility runs both on the same text and returns the chunk
count and average chunk size for each, so you can see the trade-off at a glance.

**Which one to use?** That is what the benchmark decides. The ML team runs both
strategies through the retrieval benchmark and picks the one with better recall@5.
Data Engineering then implements the chosen strategy in the production ingestion job.

### model_benchmark.py

This file benchmarks three candidate embedding models against a domain-relevant corpus
and a set of known queries. The three candidates are:

- **openai/text-embedding-3-small** — OpenAI's API-based model. Requires an API key
  and costs $0.00002 per 1,000 tokens. High quality, zero infrastructure overhead,
  but introduces an external API dependency and ongoing cost.

- **ibm/granite-embedding-125m-english** — IBM's own embedding model, runs locally
  via the `sentence-transformers` library. No API key, no cost, no external dependency.
  Smaller model (125M parameters), fast on CPU.

- **BAAI/bge-m3** — A strong open-source embedding model from Beijing Academy of AI.
  Also runs locally. Larger than Granite Embeddings, generally higher quality, but
  slower on CPU.

**The benchmark metric: Recall@5**

For each query, the benchmark embeds the query and the entire corpus, then finds the
5 most similar corpus documents (by cosine similarity). If the expected document
appears in those top 5, that is a hit. Recall@5 is the fraction of queries that
produced a hit. A score of 1.0 means the model found the right document in the top 5
for every query. A score of 0.6 means it missed 2 out of 5 queries.

**Latency** is measured as the average time in milliseconds to embed the full corpus
across 5 runs. This matters because the ingestion pipeline runs on a schedule and
slower models mean longer CronJob runs.

**Cost** is the USD cost per 1,000 tokens. Local models are 0.0. The OpenAI model
has a small but real cost that compounds at scale.

The `print_report` function outputs a formatted table and automatically recommends
the model with the highest recall@5. If two models have similar recall, the local
model is preferred to avoid API dependency and cost.

### ingestion_pipeline.py

This is the batch job that takes raw documents, chunks them, embeds them, and writes
the vectors into the `agent_memory` table in PostgreSQL with the pgvector extension.
It is designed to run as a Kubernetes CronJob — meaning it runs on a schedule,
processes all new documents, and exits cleanly.

**Key design decisions:**

- All configuration (database host, port, credentials, model name, chunking strategy)
  comes from environment variables. No hardcoded values. This is required for the
  Podman Compose → AKS migration in Phase 3.

- Idempotency: each chunk is hashed with SHA-256 before insertion. The INSERT uses
  `ON CONFLICT DO NOTHING`, so re-running the job on the same documents does not
  create duplicate rows. The job is safe to restart after a failure.

- The `dry_run` flag lets you test the chunking and embedding logic without touching
  the database. Useful for verifying the pipeline locally before connecting to
  Postgres.

**The `retrieve` function** is included as a verification tool. After ingestion, call
`retrieve("your query")` to run a KNN search against `agent_memory` and confirm that
the vectors were written correctly and are returning sensible results.

**Expected database schema** (produced by the DBA team):

```sql
CREATE TABLE agent_memory (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content     TEXT NOT NULL,
    embedding   vector(768),
    source      TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);
```

The vector dimension (768) must match the output dimension of the chosen embedding
model. BAAI/bge-m3 produces 1024-dimensional vectors; Granite Embeddings produces
768. Adjust the DDL to match the model selected by the benchmark.

---

## Shared models — pydantic_schemas.py

This file defines the Pydantic output models for all four Phase 1 agent types:
Researcher, Planner, Executor, and Reviewer. These are the data contracts between
agents and everything downstream — the API layer, the HITL dashboard, the database,
and the Guardian service all work with these shapes.

Every output model includes a `GuardianScore` field, which carries the risk score,
confidence score, flagged status, and flag reason from the Guardian scan. This means
every agent result that flows through the system is permanently annotated with its
safety assessment.

The `GuardianScore` model uses Pydantic's `Field` with `ge=0.0, le=1.0` constraints,
so any score outside the 0–1 range raises a validation error immediately rather than
silently propagating a bad value.

---

## run_all.py — the single entry point

Running `python run_all.py` from the `Data Science/` directory executes both tracks
in sequence:

1. Runs the Guardian eval harness and prints pass/fail for all 32 test cases.
2. Runs the HITL threshold calibration sweep and prints the recommended threshold.
3. Compares fixed vs semantic chunking on a sample text.
4. Benchmarks the local embedding models (Granite + BGE-M3) and prints the
   recommendation table.

OpenAI is skipped by default to avoid requiring an API key. Set `skip_openai=False`
in `run_all.py` and provide `OPENAI_API_KEY` to include it.

```bash
cd "Data Science"
python run_all.py
```

Individual scripts can also be run directly:

```bash
python -m guardian.eval_harness
python -m guardian.hitl_threshold
python -m embeddings.model_benchmark
python -m embeddings.ingestion_pipeline --strategy semantic --dry-run
```

---

## How this connects to the rest of the system

This code is self-contained for Phase 1 exploration. In Phase 2, each piece plugs
into the live system:

| This file | Connects to |
|---|---|
| `guardian_service.py` | Replace `_call_model` stub with HTTP call to the real Guardian container |
| `ingestion_pipeline.py` | Runs as a Kubernetes CronJob writing to the DBA's live `agent_memory` table |
| `pydantic_schemas.py` | Imported by the Backend team's CrewAI agent definitions and the API layer |
| `policy_config.py` | Threshold values agreed with the Architect become the production config |
| `eval_harness.py` | Runs in CI on every Guardian config change — never removed, only extended |
| `model_benchmark.py` | Output feeds the one-page recommendation document signed off by the Architect |

---

## Phase 1 exit criteria covered by this code

From the brief:

| # | Criterion | Covered by |
|---|---|---|
| 9 | Guardian service passes eval harness with no regressions on known-bad prompts | `eval_harness.py` |
| 10 | Embedding model recommendation document reviewed and model agreed for Phase 2 | `model_benchmark.py` + `chunking_strategies.py` |

The Guardian container deliverable (running as a Docker/Podman container with a real
HTTP API) is a DevOps/ML integration task for Phase 2. This code provides the wrapper
and the evaluation framework that will wrap that container.
