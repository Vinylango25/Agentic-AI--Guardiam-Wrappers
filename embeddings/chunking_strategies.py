"""
Two chunking strategies for the embedding ingestion pipeline.
Fixed-size (512 tokens, 64 overlap) and semantic chunking.
Data Engineering implements the chosen strategy based on ML team recommendation.
"""
from __future__ import annotations
import re


# ---------------------------------------------------------------------------
# Fixed-size chunking — 512 tokens, 64 token overlap
# ---------------------------------------------------------------------------

def chunk_fixed(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text into fixed-size word-token chunks with overlap.
    Uses whitespace tokenisation as a proxy for token count (fast, no model needed).
    Swap for tiktoken if exact token counts are required.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Semantic chunking — split on sentence / paragraph boundaries
# ---------------------------------------------------------------------------

def chunk_semantic(text: str, max_tokens: int = 512) -> list[str]:
    """
    Split text on sentence boundaries, then merge short sentences into
    chunks that stay under max_tokens. Produces more coherent retrieval units
    than fixed-size but is slower and less predictable in chunk count.
    """
    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current_len + word_count > max_tokens and current:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += word_count

    if current:
        chunks.append(" ".join(current))

    return chunks


# ---------------------------------------------------------------------------
# Quick comparison utility
# ---------------------------------------------------------------------------

def compare_strategies(text: str) -> dict:
    fixed = chunk_fixed(text)
    semantic = chunk_semantic(text)
    return {
        "fixed": {"count": len(fixed), "avg_words": sum(len(c.split()) for c in fixed) / len(fixed)},
        "semantic": {"count": len(semantic), "avg_words": sum(len(c.split()) for c in semantic) / len(semantic)},
    }


if __name__ == "__main__":
    sample = " ".join(["This is a sample sentence about agentic AI systems."] * 200)
    stats = compare_strategies(sample)
    print("Fixed  :", stats["fixed"])
    print("Semantic:", stats["semantic"])
