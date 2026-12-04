"""Plain keyword search baseline over storage/chunks.json."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from generator import _generate_with_retry
from ingest import tokenize

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
_PAGE_TAG_RE = re.compile(r"\[Page\s+(\d+)\]")


@lru_cache(maxsize=4)
def _load_chunks_cached(storage_dir_str: str, mtime_ns: int) -> list[dict]:
    with (Path(storage_dir_str) / "chunks.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_chunks(storage_dir: str | Path = "storage") -> list[dict]:
    storage_path = Path(storage_dir)
    mtime_ns = (storage_path / "chunks.json").stat().st_mtime_ns
    return _load_chunks_cached(str(storage_path), mtime_ns)


def search_baseline(query: str, top_k: int = 5, storage_dir: str | Path = "storage") -> dict:
    """Rank chunks by plain case-insensitive keyword overlap and term frequency."""
    chunks = _load_chunks(storage_dir)
    query_tokens = tokenize(query)
    if not chunks or not query_tokens:
        return {"query": query, "chunks": [], "top_score": 0.0}

    unique_q = set(query_tokens)
    scored: list[tuple[float, dict]] = []

    for chunk in chunks:
        text_lower = chunk["text"].lower()
        doc_tokens = tokenize(text_lower)
        if not doc_tokens:
            continue

        # Count distinct query term matches + total term occurrences + exact phrase bonus
        distinct_hits = sum(1 for qt in unique_q if qt in doc_tokens)
        if distinct_hits == 0:
            continue
        tf_hits = sum(doc_tokens.count(qt) for qt in unique_q)
        phrase_bonus = 1.0 if query.strip().lower() in text_lower else 0.0
        score = float(distinct_hits * 10 + tf_hits + phrase_bonus * 5)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_items = scored[:top_k]

    results = [
        {
            "chunk_id": chunk["chunk_id"],
            "page_num": chunk["page_num"],
            "score": float(score),
            "text": chunk["text"],
        }
        for score, chunk in top_items
    ]
    top_score = float(results[0]["score"]) if results else 0.0
    return {
        "query": query,
        "chunks": results,
        "top_score": top_score,
    }


def answer_query(query: str, top_k: int = 5, storage_dir: str | Path = "storage") -> dict:
    """Run plain keyword search + unguarded LLM generation as a baseline."""
    res = search_baseline(query, top_k=top_k, storage_dir=storage_dir)
    chunks = res.get("chunks", [])
    if not chunks:
        return {
            "answer": "No keyword matches found in baseline search.",
            "cited_pages": [],
            "verified_pages": [],
            "refused": True,
            "sources": [],
        }

    context = "\n\n".join(f"[Page {c['page_num']}] {c['text']}" for c in chunks)
    client = genai.Client()
    resp = _generate_with_retry(
        client,
        model=MODEL_NAME,
        contents=(
            "Answer the question using these excerpts and cite [Page X].\n\n"
            f"{context}\n\nQuestion: {query}"
        ),
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            temperature=0.3,
        ),
    )
    ans = (resp.text or "").strip()
    cited = sorted({int(p) for p in _PAGE_TAG_RE.findall(ans)})
    return {
        "answer": ans,
        "cited_pages": cited,
        "verified_pages": cited,
        "refused": False,
        "sources": chunks,
    }
