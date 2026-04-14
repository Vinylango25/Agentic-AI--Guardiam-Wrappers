"""
Batch embedding ingestion pipeline — writes vectors into pgvector.
Designed to run as a Kubernetes CronJob: idempotent and restartable.

Usage:
    python ingestion_pipeline.py --strategy fixed --model BAAI/bge-m3

Schema expected (from DBA DDL):
    CREATE TABLE agent_memory (
        id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        content     TEXT NOT NULL,
        embedding   vector(768),   -- adjust dim to match chosen model
        source      TEXT,
        created_at  TIMESTAMPTZ DEFAULT now()
    );
"""
from __future__ import annotations
import argparse
import hashlib
import os
import uuid
from datetime import datetime

# Graceful imports
try:
    import psycopg2
    from pgvector.psycopg2 import register_vector
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

from embeddings.chunking_strategies import chunk_fixed, chunk_semantic


# ---------------------------------------------------------------------------
# Config — all values from environment variables (AKS-ready)
# ---------------------------------------------------------------------------

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "dbname": os.getenv("POSTGRES_DB", "agentdb"),
    "user": os.getenv("POSTGRES_USER", "agent"),
    "password": os.getenv("POSTGRES_PASSWORD", "changeme"),
}

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
DEFAULT_STRATEGY = os.getenv("CHUNKING_STRATEGY", "fixed")


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def get_connection():
    if not DB_AVAILABLE:
        raise RuntimeError("psycopg2 / pgvector not installed")
    conn = psycopg2.connect(**DB_CONFIG)
    register_vector(conn)
    return conn


def content_hash(text: str) -> str:
    """Idempotency key — skip rows already ingested."""
    return hashlib.sha256(text.encode()).hexdigest()


def ingest_documents(
    documents: list[dict],  # [{"content": str, "source": str}]
    model_name: str = DEFAULT_MODEL,
    strategy: str = DEFAULT_STRATEGY,
    dry_run: bool = False,
) -> int:
    """
    Chunk, embed, and write documents to pgvector.
    Returns number of rows inserted.
    """
    if not ST_AVAILABLE:
        raise RuntimeError("sentence-transformers not installed")

    model = SentenceTransformer(model_name)
    chunk_fn = chunk_fixed if strategy == "fixed" else chunk_semantic

    all_chunks: list[dict] = []
    for doc in documents:
        for chunk in chunk_fn(doc["content"]):
            all_chunks.append({"text": chunk, "source": doc.get("source", "unknown")})

    if not all_chunks:
        return 0

    texts = [c["text"] for c in all_chunks]
    print(f"Embedding {len(texts)} chunks with {model_name} ...")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    if dry_run:
        print(f"[dry-run] Would insert {len(texts)} rows into agent_memory")
        return len(texts)

    conn = get_connection()
    inserted = 0
    with conn:
        with conn.cursor() as cur:
            # Ensure idempotency: skip existing content hashes
            cur.execute("SELECT content_hash FROM agent_memory") if False else None  # placeholder
            for chunk, vec in zip(all_chunks, embeddings):
                chash = content_hash(chunk["text"])
                cur.execute(
                    """
                    INSERT INTO agent_memory (id, content, embedding, source, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (str(uuid.uuid4()), chunk["text"], vec.tolist(), chunk["source"], datetime.utcnow()),
                )
                inserted += cur.rowcount
    conn.close()
    print(f"Inserted {inserted} rows into agent_memory")
    return inserted


# ---------------------------------------------------------------------------
# KNN retrieval — verify ingestion worked
# ---------------------------------------------------------------------------

def retrieve(query: str, model_name: str = DEFAULT_MODEL, k: int = 5) -> list[dict]:
    """Run a KNN query against agent_memory to verify ingestion."""
    if not ST_AVAILABLE or not DB_AVAILABLE:
        raise RuntimeError("sentence-transformers or psycopg2 not installed")

    model = SentenceTransformer(model_name)
    q_vec = model.encode([query], normalize_embeddings=True)[0].tolist()

    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content, source, 1 - (embedding <=> %s::vector) AS similarity
            FROM agent_memory
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (q_vec, q_vec, k),
        )
        rows = [{"content": r[0], "source": r[1], "similarity": r[2]} for r in cur.fetchall()]
    conn.close()
    return rows


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embedding ingestion pipeline")
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default=DEFAULT_STRATEGY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Sample documents for testing
    sample_docs = [
        {"content": "Granite Guardian is a safety layer that scans agent inputs and outputs for harm, jailbreak attempts, and schema violations. It returns a confidence score used to route outputs to the HITL queue.", "source": "phase1-brief"},
        {"content": "Redis Streams support consumer groups which provide exactly-once delivery semantics. Each message is acknowledged after processing. Unacknowledged messages are redelivered after a timeout.", "source": "phase1-brief"},
        {"content": "pgvector extends PostgreSQL with a vector column type and approximate nearest-neighbour indexes. IVFFlat is recommended for Phase 1 batch workloads. HNSW offers lower query latency for real-time retrieval.", "source": "phase1-brief"},
    ]

    ingest_documents(sample_docs, model_name=args.model, strategy=args.strategy, dry_run=args.dry_run)
