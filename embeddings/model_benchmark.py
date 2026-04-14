"""
Embedding model benchmark — Phase 1 ML deliverable.
Evaluates three candidate models on: retrieval recall@5, latency, cost.

Candidates:
  1. openai/text-embedding-3-small  (API)
  2. ibm/granite-embedding-125m-english  (local via sentence-transformers)
  3. BAAI/bge-m3  (local via sentence-transformers)

Run:
    python model_benchmark.py

Produces a recommendation table. ML team signs off, Data Eng implements.
"""
from __future__ import annotations
import time
import statistics
from dataclasses import dataclass, field
from typing import Callable
import numpy as np

# Optional imports — gracefully degrade if not installed
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Corpus and query fixtures (domain-relevant samples)
# ---------------------------------------------------------------------------

CORPUS = [
    "Granite Guardian scans agent outputs for harm and jailbreak attempts.",
    "Redis Streams provide exactly-once delivery via consumer group acknowledgment.",
    "pgvector stores 1536-dimensional embeddings with IVFFlat index for KNN search.",
    "The HITL dashboard allows humans to approve, reject, or edit agent outputs.",
    "CrewAI orchestrates multi-agent pipelines with explicit tool manifests.",
    "Podman Compose spins up the full dev environment with a single command.",
    "Semantic chunking splits documents on sentence boundaries for better retrieval.",
    "The embedding ingestion pipeline runs as a Kubernetes CronJob idempotently.",
    "HNSW indexes offer faster query time than IVFFlat at the cost of build time.",
    "OpenTelemetry spans flow from the stub agent through the OTel Collector to Tempo.",
]

QUERIES = [
    ("Guardian harm detection", "Granite Guardian scans agent outputs for harm and jailbreak attempts."),
    ("Redis delivery guarantee", "Redis Streams provide exactly-once delivery via consumer group acknowledgment."),
    ("Vector index comparison", "HNSW indexes offer faster query time than IVFFlat at the cost of build time."),
    ("Human review workflow", "The HITL dashboard allows humans to approve, reject, or edit agent outputs."),
    ("Chunking for retrieval", "Semantic chunking splits documents on sentence boundaries for better retrieval."),
]


# ---------------------------------------------------------------------------
# Embedding model wrappers
# ---------------------------------------------------------------------------

def embed_openai(texts: list[str]) -> np.ndarray:
    if not OPENAI_AVAILABLE:
        raise RuntimeError("openai package not installed")
    client = OpenAI()  # reads OPENAI_API_KEY from env
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([d.embedding for d in response.data])


def embed_sentence_transformer(model_name: str) -> Callable[[list[str]], np.ndarray]:
    if not ST_AVAILABLE:
        raise RuntimeError("sentence-transformers not installed")
    model = SentenceTransformer(model_name)
    def _embed(texts: list[str]) -> np.ndarray:
        return model.encode(texts, normalize_embeddings=True)
    return _embed


# ---------------------------------------------------------------------------
# Recall@K metric
# ---------------------------------------------------------------------------

def recall_at_k(
    embed_fn: Callable[[list[str]], np.ndarray],
    corpus: list[str],
    queries: list[tuple[str, str]],  # (query_text, expected_top_doc)
    k: int = 5,
) -> float:
    corpus_vecs = embed_fn(corpus)
    hits = 0
    for query_text, expected_doc in queries:
        q_vec = embed_fn([query_text])[0]
        scores = corpus_vecs @ q_vec  # cosine sim (vecs are normalised)
        top_k_idx = np.argsort(scores)[::-1][:k]
        top_k_docs = [corpus[i] for i in top_k_idx]
        if expected_doc in top_k_docs:
            hits += 1
    return hits / len(queries)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    model_name: str
    recall_at_5: float
    avg_latency_ms: float
    cost_per_1k_tokens: float  # USD, 0.0 for local models
    notes: str = ""


def benchmark_model(
    name: str,
    embed_fn: Callable[[list[str]], np.ndarray],
    cost_per_1k: float = 0.0,
    notes: str = "",
) -> BenchmarkResult:
    # Latency: average over 5 runs on the corpus
    latencies = []
    for _ in range(5):
        t0 = time.perf_counter()
        embed_fn(CORPUS)
        latencies.append((time.perf_counter() - t0) * 1000)

    recall = recall_at_k(embed_fn, CORPUS, QUERIES)

    return BenchmarkResult(
        model_name=name,
        recall_at_5=recall,
        avg_latency_ms=statistics.mean(latencies),
        cost_per_1k_tokens=cost_per_1k,
        notes=notes,
    )


def run_benchmark(skip_openai: bool = False) -> list[BenchmarkResult]:
    results = []

    if not skip_openai and OPENAI_AVAILABLE:
        print("Benchmarking openai/text-embedding-3-small ...")
        results.append(benchmark_model(
            name="openai/text-embedding-3-small",
            embed_fn=embed_openai,
            cost_per_1k=0.00002,
            notes="API call — requires OPENAI_API_KEY",
        ))
    else:
        print("Skipping OpenAI (set skip_openai=False and provide OPENAI_API_KEY to include)")

    if ST_AVAILABLE:
        print("Benchmarking ibm/granite-embedding-125m-english ...")
        results.append(benchmark_model(
            name="ibm/granite-embedding-125m-english",
            embed_fn=embed_sentence_transformer("ibm/granite-embedding-125m-english"),
            cost_per_1k=0.0,
            notes="Local — CPU inference",
        ))

        print("Benchmarking BAAI/bge-m3 ...")
        results.append(benchmark_model(
            name="BAAI/bge-m3",
            embed_fn=embed_sentence_transformer("BAAI/bge-m3"),
            cost_per_1k=0.0,
            notes="Local — CPU inference, larger model",
        ))
    else:
        print("sentence-transformers not available — skipping local models")

    return results


def print_report(results: list[BenchmarkResult]) -> None:
    print("\n" + "=" * 70)
    print(f"{'Model':<40} {'Recall@5':>8} {'Latency ms':>12} {'$/1k tok':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r.model_name:<40} {r.recall_at_5:>8.2f} {r.avg_latency_ms:>12.1f} {r.cost_per_1k_tokens:>10.5f}")
    print("=" * 70)

    if results:
        best = max(results, key=lambda r: r.recall_at_5)
        print(f"\nRecommendation: {best.model_name}  (recall@5={best.recall_at_5:.2f})")
        print("Rationale: highest retrieval recall on domain corpus.")
        print("Note: if cost is a constraint, prefer local models with comparable recall.")


if __name__ == "__main__":
    results = run_benchmark(skip_openai=True)  # set False to include OpenAI
    print_report(results)
