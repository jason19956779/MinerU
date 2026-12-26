"""Offline benchmark & candidate extraction harness for Hybrid-mode paragraph linking."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCVORTEX_ROOT = _REPO_ROOT.parent / "DocVortex"


def _ensure_docvortex_tools_on_path() -> None:
    """Ensure DocVortex repo root is importable for tools.replay_pdf_integrated."""
    docvortex_str = str(_DOCVORTEX_ROOT)
    if _DOCVORTEX_ROOT.is_dir() and docvortex_str not in sys.path:
        sys.path.append(docvortex_str)
    docvortex_tools = str(_DOCVORTEX_ROOT / "tools")
    existing_tools = sys.modules.get("tools")
    if existing_tools is not None and hasattr(existing_tools, "__path__"):
        if _DOCVORTEX_ROOT.is_dir() and docvortex_tools not in existing_tools.__path__:
            existing_tools.__path__.append(docvortex_tools)


def _load_paragraph_resolvers() -> Any:
    """Load MinerU/tools/paragraph_resolvers.py explicitly without DocVortex/tools shadowing."""
    module_path = Path(__file__).resolve().parent / "paragraph_resolvers.py"
    spec = importlib.util.spec_from_file_location("_mineru_paragraph_resolvers", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load paragraph_resolvers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prepare_model_for_project(raw_model: dict[str, Any]) -> Any:
    """Construct a ModelJson suitable for replay_pdf_integrated.project (clearing extensions)."""
    from docvortex.schema import ModelJson

    cleaned = dict(raw_model)
    cleaned["extensions"] = {}
    return ModelJson.model_validate(cleaned)


def extract_from_model_paths(model_paths: list[Path]) -> list[dict[str, Any]]:
    """Extract all ParagraphCandidate records across one or more ModelJson files."""
    _ensure_docvortex_tools_on_path()
    from tools.replay_pdf_integrated import project

    records: list[dict[str, Any]] = []
    for path in model_paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        model = _prepare_model_for_project(raw)
        _, report = project(model, resolver_mode="disabled")
        for candidate in report["paragraph_links"]["candidates"]:
            records.append({"source_file": str(path), **candidate})
    return records


def compute_metrics(
    gold_records: list[dict[str, Any]],
    predictions: dict[tuple[str, str, str], bool],
    latencies_ms: list[float],
) -> dict[str, Any]:
    """Compute precision, recall, F1, per-regime recall, hard-negative FMR, and latency percentiles."""
    tp = fp = fn = tn = 0
    regime_stats: dict[str, dict[str, int]] = {}
    errors: list[dict[str, Any]] = []

    for gold in gold_records:
        key_tuple = (str(gold["source_file"]), str(gold["key"]), str(gold["candidate"]))
        expected = bool(int(gold["label"]))
        predicted = bool(predictions.get(key_tuple, False))
        regime = str(gold.get("regime") or ("positive" if expected else "hard_negative"))
        bucket = regime_stats.setdefault(regime, {"total": 0, "correct": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0})
        bucket["total"] += 1

        if expected and predicted:
            tp += 1
            bucket["tp"] += 1
            bucket["correct"] += 1
        elif not expected and predicted:
            fp += 1
            bucket["fp"] += 1
            errors.append({"error": "FP", **gold, "predicted": 1})
        elif expected and not predicted:
            fn += 1
            bucket["fn"] += 1
            errors.append({"error": "FN", **gold, "predicted": 0})
        else:
            tn += 1
            bucket["tn"] += 1
            bucket["correct"] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    neg_total = fp + tn
    fmr = fp / neg_total if neg_total > 0 else 0.0

    per_regime: dict[str, dict[str, Any]] = {}
    for regime, counts in sorted(regime_stats.items()):
        pos = counts["tp"] + counts["fn"]
        neg = counts["fp"] + counts["tn"]
        per_regime[regime] = {
            **counts,
            "recall": round(counts["tp"] / pos, 4) if pos > 0 else None,
            "fmr": round(counts["fp"] / neg, 4) if neg > 0 else None,
        }

    sorted_lat = sorted(latencies_ms)
    if sorted_lat:
        p50 = sorted_lat[len(sorted_lat) // 2]
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
    else:
        p50 = 0.0
        p95 = 0.0

    return {
        "total": len(gold_records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_merge_rate": round(fmr, 4),
        "per_regime": per_regime,
        "latency_ms_p50": round(p50, 3),
        "latency_ms_p95": round(p95, 3),
        "errors": errors,
    }


def _local_capture_suite() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Assemble built-in evaluation captures and curated gold labels from local repo fixtures."""
    models: dict[str, Any] = {}
    gold: list[dict[str, Any]] = []

    paper_path = _REPO_ROOT / "benchmark/archive/legacy/paper-boundaries-2-7" / "model.json"
    if paper_path.is_file():
        models[str(paper_path)] = _prepare_model_for_project(json.loads(paper_path.read_text(encoding="utf-8")))
        gold.extend(
            [
                # Three Report 1 mid-sentence boundaries + one same-paragraph inter-sentence boundary + confirmed joins
                {"source_file": str(paper_path), "key": "2/3", "candidate": "1/14", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "4/5", "candidate": "3/15", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "6/5", "candidate": "4/20", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "1/7", "candidate": "1/6", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "2/8", "candidate": "2/7", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "3/3", "candidate": "2/10", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "3/8", "candidate": "3/7", "label": 1, "regime": "mid_sentence"},
                {"source_file": str(paper_path), "key": "4/14", "candidate": "4/13", "label": 1, "regime": "mid_sentence"},
                {
                    "source_file": str(paper_path),
                    "key": "6/15",
                    "candidate": "6/14",
                    "label": 1,
                    "regime": "inter_sentence_same_para",
                },
            ]
        )

    for sci_sub in ("sci-candidate-txt", "sci-candidate-ocr"):
        sci_path = _REPO_ROOT / "benchmark/archive/legacy/pipeline-f2" / sci_sub / "model.json"
        if sci_path.is_file():
            models[str(sci_path)] = _prepare_model_for_project(json.loads(sci_path.read_text(encoding="utf-8")))
            gold.extend(
                [
                    {"source_file": str(sci_path), "key": "4/8", "candidate": "4/7", "label": 0, "regime": "hard_negative"},
                    {"source_file": str(sci_path), "key": "5/2", "candidate": "4/10", "label": 1, "regime": "mid_sentence"},
                    {"source_file": str(sci_path), "key": "5/7", "candidate": "5/6", "label": 1, "regime": "mid_sentence"},
                    {"source_file": str(sci_path), "key": "6/4", "candidate": "5/12", "label": "1", "regime": "mid_sentence"},
                    {"source_file": str(sci_path), "key": "6/8", "candidate": "6/5", "label": 1, "regime": "mid_sentence"},
                ]
            )

    samples_path = _DOCVORTEX_ROOT / "tests" / "fixtures" / "paragraph_uppercase_continuation_samples.json"
    if samples_path.is_file():
        samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
        for name, expected_joins in [
            ("emnlp", [("7/0", "6/13")]),
            ("demo1", [("9/7", "9/6")]),
            ("demo1_basic_page7", [("6/8", "6/5")]),
        ]:
            if name in samples:
                source_id = f"{samples_path}#{name}"
                models[source_id] = _prepare_model_for_project(samples[name]["model"])
                for key, cand in expected_joins:
                    regime = "inter_sentence_same_para" if name == "demo1_basic_page7" else "mid_sentence"
                    gold.append({"source_file": source_id, "key": key, "candidate": cand, "label": 1, "regime": regime})

    return models, gold


def _check_regression_fixtures(resolver_mode: str, continuation_resolver: Any) -> dict[str, Any]:
    """Verify 0 false merges on the 5 curated layout regression pages in DocVortex."""
    from docvortex.postprocess.paragraphs import merge_para_text_blocks
    from docvortex.postprocess.pdf_figures import is_figure_page
    from tools.replay_pdf_paragraphs import extract_paragraph_candidates, resolve_paragraph_continuations
    from tools.replay_pdf_views import _trace

    reg_path = _DOCVORTEX_ROOT / "tests" / "fixtures" / "paragraph_uppercase_layout_regressions.json"
    if not reg_path.is_file():
        return {"checked": 0, "false_merges": []}

    cases = json.loads(reg_path.read_text(encoding="utf-8"))["cases"]
    false_merges: list[dict[str, Any]] = []
    checked = 0
    for case in cases:
        pages = [json.loads(json.dumps(case["page"]))]
        figures = {p["page_idx"] for p in pages if is_figure_page(p["blocks"])}
        full = _trace(pages, figures, filtered=False)
        filtered = _trace(pages, figures, filtered=True)
        candidates = extract_paragraph_candidates(pages, figures, full, filtered)
        merge_para_text_blocks(pages, figure_pages=figures)
        resolve_paragraph_continuations(
            pages,
            candidates,
            full=full,
            filtered=filtered,
            resolver=continuation_resolver,
            mode=resolver_mode,
        )
        for index in case["expected_independent_indices"]:
            checked += 1
            block = next(b for b in pages[0]["blocks"] if b["index"] == index)
            if block.get("continues_prev"):
                false_merges.append({"case": case["name"], "index": index})
    return {"checked": checked, "false_merges": false_merges}


def _load_page_containers(
    gold: list[dict[str, Any]],
    models: dict[str, Any],
    *,
    pdf_dir: Path | None,
    capture_summary_path: Path | None,
) -> dict[str, dict[int, list[list[float]]]]:
    """Extract Stage 1B shaded container rects once per txt PDF when PDF paths are supplied."""
    if pdf_dir is None or capture_summary_path is None or not capture_summary_path.is_file():
        return {}
    _ensure_docvortex_tools_on_path()
    from docvortex.document.pdf import PDFDocument
    from tools.replay_pdf_stage1b import extract_shaded_container_rects

    summary = json.loads(capture_summary_path.read_text(encoding="utf-8"))
    pdf_by_slug = {str(e["slug"]): pdf_dir / str(e["source_pdf"]) for e in summary}
    slug_by_source: dict[str, str] = {}
    for row in gold:
        if row.get("mode") == "txt" and row.get("slug"):
            slug_by_source[str(row["source_file"])] = str(row["slug"])

    containers_by_source: dict[str, dict[int, list[list[float]]]] = {}
    for source_id, slug in slug_by_source.items():
        pdf_path = pdf_by_slug.get(slug)
        model = models.get(source_id)
        if pdf_path is None or not pdf_path.is_file() or model is None:
            continue
        doc = PDFDocument(str(pdf_path))
        try:
            rects = extract_shaded_container_rects(doc, model.resolved_page_indices)
        finally:
            doc.close()
        if rects:
            containers_by_source[source_id] = rects
    return containers_by_source


def _evaluate_policy(
    policy: str,
    models: dict[str, Any],
    gold: list[dict[str, Any]],
    *,
    model_dir: Path | None = None,
    local_files_only: bool = False,
    check_regressions: bool = False,
    containers_by_source: dict[str, dict[int, list[list[float]]]] | None = None,
) -> dict[str, Any]:
    """Run one policy across all models and return metrics + optional regression check."""
    _ensure_docvortex_tools_on_path()
    from tools.replay_pdf_integrated import project

    resolvers = _load_paragraph_resolvers()
    resolver_mode, base_resolver = resolvers.build_resolver(
        policy,
        model_dir=model_dir,
        local_files_only=local_files_only,
    )

    latencies_ms: list[float] = []

    def timed_resolver(candidate: Any) -> Any:
        assert base_resolver is not None
        t0 = perf_counter()
        result = base_resolver(candidate)
        latencies_ms.append((perf_counter() - t0) * 1000.0)
        return result

    wrapped_resolver = timed_resolver if base_resolver is not None else None
    predictions: dict[tuple[str, str, str], bool] = {}
    gold_triples: set[tuple[str, str, str]] = set()
    gold_neg_by_block: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in gold:
        src = str(row["source_file"])
        k = str(row["key"])
        c = str(row["candidate"])
        gold_triples.add((src, k, c))
        if int(row["label"]) == 0:
            gold_neg_by_block.setdefault((src, k), []).append(row)
            gold_neg_by_block.setdefault((src, c), []).append(row)

    restored_body_links: list[dict[str, Any]] = []
    stage1b_reclassified = 0
    seen_restored: set[tuple[str, str, str]] = set()

    for source_id, model in models.items():
        page_containers = (
            containers_by_source.get(source_id)
            if (containers_by_source is not None and resolver_mode != "disabled")
            else None
        )
        middle, report = project(
            model,
            continuation_resolver=wrapped_resolver,
            resolver_mode=resolver_mode,
            page_containers=page_containers,
        )
        stage1b = report.get("stage1b_roles") or {}
        isolated_items = list(stage1b.get("isolated", []))
        stage1b_reclassified += len(stage1b.get("reclassified", [])) + len(isolated_items) + len(
            stage1b.get("visual_labels", [])
        )
        removed_ids = (
            {entry["id"] for entry in stage1b.get("reclassified", [])}
            | {entry["id"] for entry in isolated_items}
            | set(stage1b.get("visual_labels", []))
        )
        cand_map = {row["key"]: row["candidate"] for row in report["paragraph_links"]["candidates"]}
        for page in middle.pages:
            for block in page.blocks:
                if block.type != "text":
                    continue
                key = f"{page.page_idx}/{block.index}"
                cand: str | None = None
                if block.continues_prev is True:
                    cand = cand_map.get(key)
                elif getattr(block, "continues_from", None) is not None:
                    target = block.continues_from
                    cand = f"{target.page_idx}/{target.block_index}"
                if cand is not None:
                    predictions[(source_id, key, cand)] = True
                    if (source_id, key, cand) not in gold_triples:
                        for old_neg in gold_neg_by_block.get((source_id, key), []) + gold_neg_by_block.get(
                            (source_id, cand), []
                        ):
                            if str(old_neg["candidate"]) in removed_ids or str(old_neg["key"]) in removed_ids:
                                rkey = (source_id, key, cand)
                                if rkey not in seen_restored:
                                    seen_restored.add(rkey)
                                    restored_body_links.append(
                                        {
                                            "source_file": source_id,
                                            "slug": old_neg.get("slug"),
                                            "key": key,
                                            "old_leaked_pair": f"{old_neg['candidate']}->{old_neg['key']}",
                                            "restored_candidate": cand,
                                        }
                                    )

    metrics = compute_metrics(gold, predictions, latencies_ms)
    metrics["stage1b_reclassified"] = stage1b_reclassified
    metrics["restored_body_links"] = restored_body_links
    if check_regressions:
        metrics["layout_regressions"] = _check_regression_fixtures(resolver_mode, wrapped_resolver)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_cmd = subparsers.add_parser("extract", help="Extract ParagraphCandidate records to JSONL")
    extract_cmd.add_argument("inputs", nargs="+", type=Path, help="ModelJson paths")
    extract_cmd.add_argument("--output", required=True, type=Path, help="Output JSONL path")

    eval_cmd = subparsers.add_parser("evaluate", help="Evaluate linking policies on gold JSONL and/or local captures")
    eval_cmd.add_argument("--gold", type=Path, default=None, help="Optional labeled gold JSONL file")
    eval_cmd.add_argument("--suite", choices=["local-captures"], default=None, help="Built-in capture suite")
    eval_cmd.add_argument(
        "--policies",
        nargs="+",
        default=["baseline", "hybrid"],
        choices=["baseline", "hybrid", "sat-onnx", "sat-onnx-only", "encoder-onnx", "encoder-onnx-only"],
    )
    eval_cmd.add_argument("--model-dir", type=Path, default=None, help="Local ONNX model directory")
    eval_cmd.add_argument("--pdf-dir", type=Path, default=None, help="Optional PDF directory for Stage 1B vector containers")
    eval_cmd.add_argument("--capture-summary", type=Path, default=None, help="Capture summary JSON mapping slug to source PDF")
    eval_cmd.add_argument("--local-files-only", action="store_true")
    eval_cmd.add_argument("--output", type=Path, default=None, help="Optional JSON report path")

    args = parser.parse_args()
    resolvers = _load_paragraph_resolvers()

    if args.command == "extract":
        records = extract_from_model_paths(args.inputs)
        written = resolvers.write_candidates_jsonl(args.output, records)
        print(f"Extracted {written} candidates -> {args.output}")
        return

    if args.gold is None and args.suite is None:
        parser.error("Specify --gold and/or --suite")

    _ensure_docvortex_tools_on_path()
    models: dict[str, Any] = {}
    gold: list[dict[str, Any]] = []
    if args.suite == "local-captures":
        suite_models, suite_gold = _local_capture_suite()
        models.update(suite_models)
        gold.extend(suite_gold)
    if args.gold is not None:
        gold_rows = resolvers.read_candidates_jsonl(args.gold)
        gold.extend(gold_rows)
        for row in gold_rows:
            src = str(row["source_file"])
            if src not in models:
                path = Path(src.replace(chr(92), "/"))
                if path.parent.parent == Path("experiment/benchpdf-hybrid"):
                    path = args.gold.parent / path.parent.name / path.name
                models[src] = _prepare_model_for_project(json.loads(path.read_bytes()))

    containers_by_source = _load_page_containers(
        gold,
        models,
        pdf_dir=args.pdf_dir,
        capture_summary_path=args.capture_summary,
    )

    report: dict[str, Any] = {"policies": {}}
    for policy in args.policies:
        res = _evaluate_policy(
            policy,
            models,
            gold,
            model_dir=args.model_dir,
            local_files_only=args.local_files_only,
            check_regressions=(args.suite == "local-captures"),
            containers_by_source=containers_by_source,
        )
        report["policies"][policy] = res
        reg_msg = ""
        if "layout_regressions" in res:
            lr = res["layout_regressions"]
            reg_msg = f" reg_false_merges={len(lr['false_merges'])}/{lr['checked']}"
        restored_msg = f" restored={len(res['restored_body_links'])}" if res["restored_body_links"] else ""
        print(
            f"[{policy}] P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f} "
            f"FMR={res['false_merge_rate']:.4f} tp={res['tp']} fp={res['fp']} fn={res['fn']} tn={res['tn']}"
            f"{reg_msg}{restored_msg}"
        )
        for err in res["errors"]:
            print(f"  {err['error']}: {Path(err['source_file']).name} {err['candidate']}->{err['key']} ({err.get('regime')})")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
