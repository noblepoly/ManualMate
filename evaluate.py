"""Evaluation script comparing ManualMate generator.answer_query against baseline.py."""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable


PAGE_CITATION_RE = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)
REFUSAL_PHRASES = (
    "insufficient_context",
    "insufficient context",
    "not enough information",
    "cannot answer",
    "not mentioned in the manual",
    "not covered in the manual",
    "outside the scope",
)


def extract_cited_pages(text: str) -> list[int]:
    """Extract unique integer page numbers from [Page X] tags in order."""
    seen: set[int] = set()
    pages: list[int] = []
    for match in PAGE_CITATION_RE.finditer(text or ""):
        page_num = int(match.group(1))
        if page_num not in seen:
            seen.add(page_num)
            pages.append(page_num)
    return pages


def is_refusal_text(text: str) -> bool:
    """Detect refusal markers in raw text output."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def normalize_response(raw: Any) -> dict[str, Any]:
    """Normalize a system response into the ManualMate generator schema."""
    if isinstance(raw, dict):
        answer = str(raw.get("answer", ""))
        cited_pages = [int(p) for p in raw.get("cited_pages", extract_cited_pages(answer))]
        verified_pages = (
            [int(p) for p in raw["verified_pages"]]
            if "verified_pages" in raw and raw["verified_pages"] is not None
            else list(cited_pages)
        )
        refused = bool(raw.get("refused", is_refusal_text(answer)))
        return {
            "answer": answer,
            "cited_pages": cited_pages,
            "verified_pages": verified_pages,
            "refused": refused,
            "sources": raw.get("sources", []),
        }

    answer = str(raw or "")
    cited_pages = extract_cited_pages(answer)
    return {
        "answer": answer,
        "cited_pages": cited_pages,
        "verified_pages": list(cited_pages),
        "refused": is_refusal_text(answer),
        "sources": [],
    }


def resolve_callable(module: Any, module_name: str) -> Callable[[str], Any]:
    """Resolve the query entrypoint from a module."""
    for attr in ("answer_query", "ask", "query", "run"):
        fn = getattr(module, attr, None)
        if callable(fn):
            return fn
    raise AttributeError(
        f"Module '{module_name}' does not expose a callable answer_query(query), ask(query), query(query), or run(query)."
    )


def score_answer(item: dict[str, Any], resp: dict[str, Any]) -> bool:
    """Check whether an answerable question was answered accurately."""
    if not item["answerable"]:
        return False
    if resp["refused"]:
        return False
    answer_lower = resp["answer"].lower()
    keywords = item.get("required_keywords", [])
    if not keywords:
        return bool(answer_lower.strip())
    return all(kw.lower() in answer_lower for kw in keywords)


def score_citation(item: dict[str, Any], resp: dict[str, Any]) -> bool:
    """Check whether an answerable question has valid, ground-truth-matching citations."""
    if not item["answerable"]:
        return False
    if resp["refused"]:
        return False
    gt_pages = set(item.get("ground_truth_pages", []))
    cited = set(resp.get("cited_pages", []))
    verified = set(resp.get("verified_pages", []))
    if not cited or not verified:
        return False
    # No unverified/hallucinated citations allowed
    if cited - verified:
        return False
    return bool(verified & gt_pages)


def score_refusal(item: dict[str, Any], resp: dict[str, Any]) -> bool:
    """Check whether refusal behavior matches ground-truth answerability."""
    expected_refusal = not item["answerable"]
    return resp["refused"] == expected_refusal


def run_baseline_search(baseline_mod: Any, query: str) -> dict[str, Any]:
    """Evaluate baseline.search_baseline directly without calling an LLM."""
    res = baseline_mod.search_baseline(query, top_k=5)
    chunks = res.get("chunks", [])
    if not chunks:
        return {
            "answer": "No keyword matches found in baseline search.",
            "cited_pages": [],
            "verified_pages": [],
            "refused": True,
            "sources": [],
        }
    answer = "\n\n".join(f"[Page {c['page_num']}] {c['text']}" for c in chunks)
    cited = sorted({int(c["page_num"]) for c in chunks})
    return {
        "answer": answer,
        "cited_pages": cited,
        "verified_pages": cited,
        "refused": False,
        "sources": chunks,
    }


def _compute_metrics(
    dataset: list[dict[str, Any]],
    details: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute evaluation metrics from completed question details."""
    answerable_items = [d for d in dataset if d["answerable"]]
    unanswerable_items = [d for d in dataset if not d["answerable"]]

    answer_correct = sum(1 for d in details if d["answer_correct"])
    citation_correct = sum(1 for d in details if d["citation_correct"])
    refusal_correct = sum(1 for d in details if d["refusal_correct"])
    unanswerable_refused = sum(
        1 for d in details if (not d["answerable"]) and d["refused"]
    )

    n_ans = len(answerable_items) or 1
    n_total = len(dataset) or 1
    n_unans = len(unanswerable_items) or 1

    return {
        "answer_accuracy": (answer_correct / n_ans) * 100.0,
        "citation_correctness": (citation_correct / n_ans) * 100.0,
        "refusal_accuracy": (refusal_correct / n_total) * 100.0,
        "unanswerable_refusal_rate": (unanswerable_refused / n_unans) * 100.0,
        "answer_correct_count": answer_correct,
        "citation_correct_count": citation_correct,
        "refusal_correct_count": refusal_correct,
        "answerable_total": len(answerable_items),
        "total": len(dataset),
    }


def evaluate_system(
    name: str,
    fn: Callable[[str], Any],
    dataset: list[dict[str, Any]],
    on_step: Callable[[dict[str, float], list[dict[str, Any]]], None] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run all dataset questions through a system and compute metrics."""
    details: list[dict[str, Any]] = []

    for idx, item in enumerate(dataset, start=1):
        raw = fn(item["question"])
        resp = normalize_response(raw)

        ans_ok = score_answer(item, resp) if item["answerable"] else None
        cit_ok = score_citation(item, resp) if item["answerable"] else None
        ref_ok = score_refusal(item, resp)

        details.append(
            {
                "id": item["id"],
                "topic": item["topic"],
                "answerable": item["answerable"],
                "ground_truth_pages": item.get("ground_truth_pages", []),
                "cited_pages": resp["cited_pages"],
                "verified_pages": resp["verified_pages"],
                "refused": resp["refused"],
                "answer_correct": ans_ok,
                "citation_correct": cit_ok,
                "refusal_correct": ref_ok,
                "answer": resp["answer"],
            }
        )
        metrics = _compute_metrics(dataset, details)
        if on_step is not None:
            on_step(metrics, details)
        print(f"  [{name}] {idx}/{len(dataset)} {item['id']} done")

    return _compute_metrics(dataset, details), details


def print_comparison_table(
    gen_metrics: dict[str, float],
    base_metrics: dict[str, float],
) -> None:
    """Print a side-by-side comparison table of evaluation metrics."""
    rows = [
        (
            "Answer Accuracy",
            f"{gen_metrics['answer_accuracy']:.1f}% ({gen_metrics['answer_correct_count']}/{gen_metrics['answerable_total']})",
            f"{base_metrics['answer_accuracy']:.1f}% ({base_metrics['answer_correct_count']}/{base_metrics['answerable_total']})",
        ),
        (
            "Citation Correctness",
            f"{gen_metrics['citation_correctness']:.1f}% ({gen_metrics['citation_correct_count']}/{gen_metrics['answerable_total']})",
            f"{base_metrics['citation_correctness']:.1f}% ({base_metrics['citation_correct_count']}/{base_metrics['answerable_total']})",
        ),
        (
            "Refusal Accuracy",
            f"{gen_metrics['refusal_accuracy']:.1f}% ({gen_metrics['refusal_correct_count']}/{gen_metrics['total']})",
            f"{base_metrics['refusal_accuracy']:.1f}% ({base_metrics['refusal_correct_count']}/{base_metrics['total']})",
        ),
    ]

    col1_w = 24
    col2_w = 24
    col3_w = 24
    sep = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+-{'-' * col3_w}-+"
    print("\n" + sep)
    print(f"| {'Metric':<{col1_w}} | {'generator.answer_query':<{col2_w}} | {'baseline.py':<{col3_w}} |")
    print(sep)
    for metric_name, gen_val, base_val in rows:
        print(f"| {metric_name:<{col1_w}} | {gen_val:<{col2_w}} | {base_val:<{col3_w}} |")
    print(sep + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ManualMate generator vs baseline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval_dataset.json"),
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("storage/eval_results.json"),
        help="Path to write detailed evaluation results JSON.",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"Error: dataset file not found: {args.dataset}", file=sys.stderr)
        return 1

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))

    try:
        generator_mod = importlib.import_module("generator")
        generator_fn = resolve_callable(generator_mod, "generator")
    except Exception as exc:
        print(f"Error loading generator.answer_query: {exc}", file=sys.stderr)
        return 1

    try:
        baseline_mod = importlib.import_module("baseline")
        if callable(getattr(baseline_mod, "search_baseline", None)):
            baseline_fn = lambda q: run_baseline_search(baseline_mod, q)
        else:
            baseline_fn = resolve_callable(baseline_mod, "baseline")
    except Exception as exc:
        print(f"Error loading baseline.py: {exc}", file=sys.stderr)
        return 1

    results_payload: dict[str, Any] = {
        "generator": {"metrics": {}, "details": []},
        "baseline": {"metrics": {}, "details": []},
    }

    def _save_progress() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    def _on_gen_step(metrics: dict[str, float], details: list[dict[str, Any]]) -> None:
        results_payload["generator"] = {"metrics": metrics, "details": details}
        _save_progress()

    def _on_base_step(metrics: dict[str, float], details: list[dict[str, Any]]) -> None:
        results_payload["baseline"] = {"metrics": metrics, "details": details}
        _save_progress()

    print(f"Running {len(dataset)} questions through generator.answer_query...")
    gen_metrics, gen_details = evaluate_system("generator", generator_fn, dataset, on_step=_on_gen_step)

    print(f"Running {len(dataset)} questions through baseline.search_baseline...")
    base_metrics, base_details = evaluate_system("baseline", baseline_fn, dataset, on_step=_on_base_step)

    print_comparison_table(gen_metrics, base_metrics)
    _save_progress()
    print(f"Detailed results saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
