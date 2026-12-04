# AGENTS.md

## Project Overview
**ManualMate** is a hybrid RAG (Retrieval-Augmented Generation) application for querying technical user manuals (e.g., `data/INVT_XD7-10KTL User Manual 20241112.pdf`).

## Tech Stack
- **PDF Parsing:** `pymupdf` (`fitz`), `pdfplumber`
- **Retrieval:** NumPy L2-normalized dense embeddings (`storage/embeddings.npy`, exact cosine similarity via dot product; `faiss-cpu` is not used because Windows Application Control blocks `_swigfaiss`), `rank-bm25` (`storage/bm25.pkl`), `sentence-transformers` (`all-MiniLM-L6-v2`)
- **LLM:** `google-genai` (configured via `GEMINI_API_KEY` in `.env`)
- **UI & Data:** `streamlit`, `pandas`, `python-dotenv`

## Directory Structure
- `data/` — Source PDF manuals.
- `storage/` — Persisted indexes, embeddings, and processed chunks (gitignored).
- `.venv/` — Python virtual environment (gitignored).
- `.env` — Environment variables (`GEMINI_API_KEY`) (gitignored).

## Development Setup
Activate the virtual environment on Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

Run Streamlit apps using the `.venv` Python:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Guidelines for Agents
- Always use `.\.venv\Scripts\python.exe` (or activated `.venv`) when running Python scripts or installing packages.
- Do not commit `.env`, `.venv/`, `__pycache__/`, or `storage/`.
- Keep API keys out of source files; load them via `python-dotenv`.
- Set `os.environ["HF_HUB_OFFLINE"] = "1"` before importing `sentence_transformers`, and initialize `SentenceTransformer("all-MiniLM-L6-v2", model_kwargs={"use_kernels": False}, local_files_only=True)` (loads instantaneously from local cache without retrying `huggingface.co`, and `kernels` was uninstalled because Windows Application Control policy blocks `kernels._rust`).
## ManualMate Strict Data Contract & PDF Rules
- **LLM Model:** Use `gemini-3.5-flash-lite` (fallback `gemini-3.1-flash-lite`) via the `google-genai` SDK (`from google import genai`). Set `thinking_level="LOW"` in `GenerateContentConfig` for fast, low-token RAG answers.
- **Printed Page Numbers:** Map every chunk to its **printed footer page number** (`1` to `61`, starting at PDF page 4). Skip cover and TOC pages (`I`–`III`).
- **Page-Locked Chunking:** Split text into ~450-character overlapping chunks (80-char overlap) strictly **within** single pages. Never cross a page boundary.
- **Fault Tables (Pages 50–57):** Use `pdfplumber` on printed pages `50`–`57` (`Table 10-1` and `Table 10-2`) and forward-fill merged `Actions` cells so every fault code (`01-01` to `47-02`) carries its troubleshooting action.
- **Shared Schemas:**
  - `storage/chunks.json` item: `{"chunk_id": "p53_c1", "page_num": 53, "text": "..."}`
  - `retriever.search(query, top_k=5)` returns: `{"query": str, "chunks": [{"chunk_id": str, "page_num": int, "score": float, "text": str}], "top_score": float}`
  - `generator.answer_query(query)` returns: `{"answer": str, "cited_pages": list[int], "verified_pages": list[int], "refused": bool, "sources": list[dict]}`
- **Guardrails:**
  - Two-stage refusal: (1) Refuse immediately without calling the LLM if `top_score` is below the calibrated threshold; (2) Instruct `gemini-3.5-flash-lite` to output `"INSUFFICIENT_CONTEXT"` if the retrieved snippets do not directly answer the question.
  - Citation validator: Extract all `[Page X]` tags via regex and remove/flag any page number not present in the retrieved `chunks`.