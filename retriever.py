"""Hybrid retriever combining NumPy L2-normalized dense search and BM25 via RRF (k=60)."""

from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer

from ingest import MODEL_NAME, tokenize

RRF_K = 60


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, model_kwargs={"use_kernels": False}, local_files_only=True)


@lru_cache(maxsize=4)
def _load_index(storage_dir_str: str, mtime_ns: int) -> tuple[list[dict], np.ndarray, object]:
    storage_path = Path(storage_dir_str)
    with (storage_path / "chunks.json").open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(storage_path / "embeddings.npy").astype(np.float32)
    with (storage_path / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)
    return chunks, embeddings, bm25


def _load_resources(storage_dir: str | Path = "storage") -> tuple[list[dict], np.ndarray, object, SentenceTransformer]:
    storage_path = Path(storage_dir)
    mtime_ns = (storage_path / "chunks.json").stat().st_mtime_ns
    chunks, embeddings, bm25 = _load_index(str(storage_path), mtime_ns)
    return chunks, embeddings, bm25, _get_model()


def search(query: str, top_k: int = 5, storage_dir: str | Path = "storage") -> dict:
    """Search manual chunks using dense cosine similarity + BM25 fused via RRF (k=60)."""
    chunks, embeddings, bm25, model = _load_resources(storage_dir)
    n_chunks = len(chunks)
    if n_chunks == 0 or not query.strip():
        return {"query": query, "chunks": [], "top_score": 0.0}

    # Dense cosine similarity (embeddings are L2-normalized)
    query_vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)[0]
    dense_scores = embeddings @ query_vec
    dense_order = np.argsort(-dense_scores)

    # Sparse BM25 scores
    query_tokens = tokenize(query)
    bm25_scores = np.asarray(bm25.get_scores(query_tokens), dtype=np.float64)
    bm25_order = np.argsort(-bm25_scores)

    rrf_scores = np.zeros(n_chunks, dtype=np.float64)
    for rank, idx in enumerate(dense_order, start=1):
        rrf_scores[idx] += 1.0 / (RRF_K + rank)

    bm25_rank = 0
    for idx in bm25_order:
        if bm25_scores[idx] <= 0.0:
            break
        bm25_rank += 1
        rrf_scores[idx] += 1.0 / (RRF_K + bm25_rank)

    top_indices = np.argsort(-rrf_scores)[:top_k]
    results = [
        {
            "chunk_id": chunks[i]["chunk_id"],
            "page_num": chunks[i]["page_num"],
            "score": float(rrf_scores[i]),
            "text": chunks[i]["text"],
        }
        for i in top_indices
    ]

    top_score = float(results[0]["score"]) if results else 0.0
    return {
        "query": query,
        "chunks": results,
        "top_score": top_score,
    }
