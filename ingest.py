"""Ingest INVT manual PDF into page-locked chunks, NumPy embeddings, and BM25 index."""

from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pdfplumber
import pymupdf
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PDF_PATH = Path("data/INVT_XD7-10KTL User Manual 20241112.pdf")
STORAGE_DIR = Path("storage")
CHUNKS_PATH = STORAGE_DIR / "chunks.json"
EMBEDDINGS_PATH = STORAGE_DIR / "embeddings.npy"
BM25_PATH = STORAGE_DIR / "bm25.pkl"

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 450
CHUNK_OVERLAP = 80
PRINTED_PAGE_OFFSET = 2  # PDF index 3 == printed page 1
TOTAL_PRINTED_PAGES = 61


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric/hyphenated terms (keeps fault codes intact)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def chunk_page_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split a single page's text into overlapping ~450-char chunks without crossing pages."""
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer breaking on a newline or space near the end of the window
            split_at = max(text.rfind("\n", start + chunk_size // 2, end), text.rfind(" ", start + chunk_size // 2, end))
            if split_at > start:
                end = split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _clean_cell(val: str | None) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", val).strip()


def _is_header_row(cells: list[str]) -> bool:
    joined = " ".join(cells).lower()
    return ("fault" in joined and ("code" in joined or "type" in joined or "information" in joined)) or joined in {
        "type code information",
        "no. fault type fault code fault information actions",
        "no. fault type fault code fault information displayed information",
    }


def extract_fault_table_chunks(pdf: pdfplumber.PDF, start_printed: int = 51, end_printed: int = 57) -> dict[int, list[str]]:
    """Extract fault tables on printed pages 51-57 with forward-filled merged cells."""
    page_entries: dict[int, list[dict[str, str]]] = {}
    last_no = ""
    last_type = ""
    last_action = ""
    prev_table_group = None
    last_entry: dict[str, str] | None = None

    for printed_page in range(start_printed, end_printed + 1):
        # Table 10-1 spans 51-55; Table 10-2 spans 56-57
        table_group = "10-1" if printed_page <= 55 else "10-2"
        if table_group != prev_table_group:
            last_no = ""
            last_type = ""
            last_action = ""
            last_entry = None
            prev_table_group = table_group

        pdf_idx = printed_page + PRINTED_PAGE_OFFSET
        tables = pdf.pages[pdf_idx].extract_tables()
        page_entries[printed_page] = []

        for table in tables:
            for raw_row in table:
                cells = [_clean_cell(c) for c in raw_row]
                if not any(cells) or _is_header_row(cells):
                    continue

                # Map columns by table layout
                if len(cells) >= 15:  # Table 10-2 main page (p56)
                    no_val, type_val, code_val, info_val, action_val = (
                        cells[0],
                        cells[3],
                        cells[6],
                        cells[9],
                        cells[12],
                    )
                elif len(cells) >= 11:  # Table 10-1 (p51-55)
                    no_val, type_val, code_val, info_val, action_val = (
                        cells[0],
                        cells[1],
                        cells[4],
                        cells[7],
                        cells[10],
                    )
                elif len(cells) == 4:  # Table 10-2 continuation (p57)
                    no_val, type_val, code_val, info_val, action_val = (
                        cells[0],
                        cells[1],
                        cells[2],
                        cells[3],
                        "",
                    )
                else:
                    non_empty = [c for c in cells if c]
                    page_entries[printed_page].append({"raw": " | ".join(non_empty)})
                    continue

                if no_val:
                    last_no = no_val
                if type_val:
                    last_type = type_val
                if action_val:
                    last_action = action_val

                # Wrapped continuation row without a fault code
                if not code_val and last_entry is not None:
                    if info_val:
                        last_entry["info"] = f"{last_entry['info']} {info_val}".strip()
                    if action_val:
                        last_entry["action"] = f"{last_entry['action']} {action_val}".strip()
                        last_action = last_entry["action"]
                    continue

                entry = {
                    "no": last_no,
                    "type": last_type,
                    "code": code_val,
                    "info": info_val,
                    "action": last_action,
                }
                page_entries[printed_page].append(entry)
                last_entry = entry

    page_chunks: dict[int, list[str]] = {}
    for printed_page, entries in page_entries.items():
        chunks: list[str] = []
        for entry in entries:
            if "raw" in entry:
                text = entry["raw"]
            else:
                parts = []
                if entry["type"]:
                    parts.append(f"Fault Type: {entry['type']}")
                if entry["code"]:
                    parts.append(f"Fault Code: {entry['code']}")
                if entry["info"]:
                    parts.append(f"Fault Information: {entry['info']}")
                if entry["action"]:
                    parts.append(f"Actions: {entry['action']}")
                text = " | ".join(parts)
            if len(text) > CHUNK_SIZE:
                chunks.extend(chunk_page_text(text))
            elif text:
                chunks.append(text)
        page_chunks[printed_page] = chunks
    return page_chunks


def build_chunks(pdf_path: Path = PDF_PATH) -> list[dict]:
    """Extract and chunk all printed pages (1-61) from the manual PDF."""
    all_chunks: list[dict] = []

    with pymupdf.open(pdf_path) as doc, pdfplumber.open(pdf_path) as pdf:
        fault_table_chunks = extract_fault_table_chunks(pdf, start_printed=51, end_printed=57)

        for printed_page in range(1, TOTAL_PRINTED_PAGES + 1):
            pdf_idx = printed_page + PRINTED_PAGE_OFFSET
            if pdf_idx >= len(doc):
                break

            if printed_page in fault_table_chunks:
                page_texts = fault_table_chunks[printed_page]
            else:
                raw_text = doc[pdf_idx].get_text()
                page_texts = chunk_page_text(raw_text)

            for c_idx, text in enumerate(page_texts, start=1):
                all_chunks.append(
                    {
                        "chunk_id": f"p{printed_page}_c{c_idx}",
                        "page_num": printed_page,
                        "text": text,
                    }
                )

    return all_chunks


def _save_index(chunks: list[dict], out_dir: Path) -> None:
    """Compute L2-normalized embeddings and BM25Okapi index and persist to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / "chunks.json"
    embeddings_path = out_dir / "embeddings.npy"
    bm25_path = out_dir / "bm25.pkl"

    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    texts = [c["text"] for c in chunks]
    model = SentenceTransformer(MODEL_NAME, model_kwargs={"use_kernels": False}, local_files_only=True)
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(embeddings_path, embeddings)

    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with bm25_path.open("wb") as f:
        pickle.dump(bm25, f)


def ingest_uploaded_pdf(pdf_bytes: bytes, out_dir: str | Path = "storage_uploaded") -> dict:
    """Extract every page (1 to N) from uploaded PDF bytes, chunk, embed, and save to out_dir."""
    all_chunks: list[dict] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        num_pages = len(doc)
        for page_num in range(1, num_pages + 1):
            raw_text = doc[page_num - 1].get_text()
            page_texts = chunk_page_text(raw_text)
            for c_idx, text in enumerate(page_texts, start=1):
                all_chunks.append(
                    {
                        "chunk_id": f"p{page_num}_c{c_idx}",
                        "page_num": page_num,
                        "text": text,
                    }
                )

    if not all_chunks:
        raise ValueError("No extractable text found in the uploaded PDF.")

    out_path = Path(out_dir)
    _save_index(all_chunks, out_path)
    return {"num_pages": num_pages, "num_chunks": len(all_chunks), "out_dir": str(out_path)}


def main() -> None:
    print(f"Parsing {PDF_PATH}...")
    chunks = build_chunks(PDF_PATH)
    print(f"Built {len(chunks)} page-locked chunks across printed pages 1-{TOTAL_PRINTED_PAGES}.")

    print(f"Loading SentenceTransformer('{MODEL_NAME}', use_kernels=False) and saving index to {STORAGE_DIR}...")
    _save_index(chunks, STORAGE_DIR)
    print(f"Saved chunks, embeddings, and BM25 index to {STORAGE_DIR}")


if __name__ == "__main__":
    main()
