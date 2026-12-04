"""Grounded answer generator for ManualMate.

Implements:
- google-genai SDK (`from google import genai`, `from google.genai import types`)
- `gemini-4-hydrogen` with `thinking_config=types.ThinkingConfig(thinking_level="LOW")`
- Two-stage refusal gate:
  1. Pre-LLM retrieval score threshold gate (`REFUSAL_THRESHOLD`)
  2. LLM `"INSUFFICIENT_CONTEXT"` refusal gate
- Regex `[Page X]` citation validator that removes unverified page tags
  not present in the retrieved `chunks`.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import retriever

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
RPM_THROTTLE_SECONDS = 4.5
REFUSAL_THRESHOLD = 0.026
TOP_K = 5

REFUSAL_MESSAGE = (
    "I cannot answer this question based on the INVT XD7-10KTL User Manual. "
    "The retrieved sections do not contain sufficient information to provide a "
    "verified technical answer."
)

SYSTEM_INSTRUCTION = (
    "You are ManualMate, a strict technical assistant for the INVT XD7-10KTL "
    "Hybrid Inverter User Manual. Follow these rules without exception:\n"
    "1. Answer ONLY using facts explicitly stated in the provided manual snippets.\n"
    "2. Cite every factual statement or troubleshooting step inline using the exact "
    "format [Page X], where X is the printed page number of the snippet.\n"
    "3. Never guess, extrapolate, or use outside knowledge.\n"
    "4. If the provided snippets do not directly answer the technician's question, "
    "output ONLY the exact token: INSUFFICIENT_CONTEXT"
)

_PAGE_TAG_RE = re.compile(r"\[Page\s+(\d+)\]")


def _get_client() -> genai.Client:
    """Create a Gemini API client using GEMINI_API_KEY from the environment."""
    return genai.Client()


def _generate_with_retry(
    client: genai.Client,
    *,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    max_attempts: int = 6,
) -> types.GenerateContentResponse:
    """Call generate_content with model fallback on 429 and 4.5s RPM throttle sleep."""
    models = [model] + [m for m in FALLBACK_MODELS if m != model]
    for attempt in range(1, max_attempts + 1):
        for candidate_model in models:
            try:
                return client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
            except errors.ClientError as exc:
                if exc.code != 429:
                    raise
            except errors.ServerError as exc:
                if exc.code != 503:
                    raise
        if attempt == max_attempts:
            raise RuntimeError(f"All models {models} failed after {max_attempts} attempts.")
        time.sleep(RPM_THROTTLE_SECONDS)
    raise RuntimeError("Unreachable")


def validate_citations(raw_answer: str, valid_pages: set[int]) -> tuple[str, list[int], list[int]]:
    """Extract [Page X] tags via regex and remove any page not in valid_pages.

    Returns:
        (cleaned_answer, cited_pages, verified_pages)
    """
    cited_pages = sorted({int(m) for m in _PAGE_TAG_RE.findall(raw_answer)})
    verified_pages = [p for p in cited_pages if p in valid_pages]
    unverified_pages = [p for p in cited_pages if p not in valid_pages]

    if not unverified_pages:
        return raw_answer, cited_pages, verified_pages

    def _replace_tag(match: re.Match[str]) -> str:
        page = int(match.group(1))
        if page in valid_pages:
            return match.group(0)
        return ""

    cleaned = _PAGE_TAG_RE.sub(_replace_tag, raw_answer)
    # Collapse extra spaces left behind by removed tags
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned).strip()
    cleaned += (
        f"\n\n*(Note: Removed unverified page citation(s) not in retrieved context: "
        f"{', '.join(f'Page {p}' for p in unverified_pages)}.)*"
    )
    return cleaned, cited_pages, verified_pages


def answer_query(query: str, top_k: int = TOP_K, storage_dir: str | Path = "storage") -> dict:
    """Retrieve relevant manual chunks and generate a strictly grounded answer."""
    is_default = Path(storage_dir) == Path("storage")
    refusal_msg = (
        REFUSAL_MESSAGE
        if is_default
        else (
            "I cannot answer this question based on the uploaded equipment manual. "
            "The retrieved sections do not contain sufficient information to provide a "
            "verified technical answer."
        )
    )
    sys_instruction = (
        SYSTEM_INSTRUCTION
        if is_default
        else SYSTEM_INSTRUCTION.replace(
            "the INVT XD7-10KTL Hybrid Inverter User Manual",
            "the uploaded equipment manual",
        )
    )

    if not query or not query.strip():
        return {
            "answer": "Please enter a technician question.",
            "cited_pages": [],
            "verified_pages": [],
            "refused": True,
            "sources": [],
        }

    retrieval = retriever.search(query, top_k=top_k, storage_dir=storage_dir)
    chunks: list[dict] = retrieval.get("chunks", [])
    top_score: float = float(retrieval.get("top_score", 0.0))

    # Stage 1 Refusal Gate: skip LLM call if retrieval confidence is below threshold
    if not chunks or top_score < REFUSAL_THRESHOLD:
        return {
            "answer": refusal_msg,
            "cited_pages": [],
            "verified_pages": [],
            "refused": True,
            "sources": chunks,
        }

    context_blocks = "\n\n".join(
        f"[Page {c['page_num']}] (chunk {c['chunk_id']}, score {c['score']}):\n{c['text']}"
        for c in chunks
    )
    user_prompt = (
        f"Retrieved Manual Snippets:\n{context_blocks}\n\n"
        f"Technician Question: {query}\n\n"
        "Remember: cite using [Page X] and output INSUFFICIENT_CONTEXT if the snippets "
        "do not directly answer the question."
    )

    client = _get_client()
    response = _generate_with_retry(
        client,
        model=MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_instruction,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            temperature=0.1,
        ),
    )

    raw_answer = (response.text or "").strip()

    # Stage 2 Refusal Gate: model determined retrieved context does not answer query
    if not raw_answer or "INSUFFICIENT_CONTEXT" in raw_answer:
        return {
            "answer": refusal_msg,
            "cited_pages": [],
            "verified_pages": [],
            "refused": True,
            "sources": chunks,
        }

    valid_pages = {int(c["page_num"]) for c in chunks}
    cleaned_answer, cited_pages, verified_pages = validate_citations(raw_answer, valid_pages)

    return {
        "answer": cleaned_answer,
        "cited_pages": cited_pages,
        "verified_pages": verified_pages,
        "refused": False,
        "sources": chunks,
    }
