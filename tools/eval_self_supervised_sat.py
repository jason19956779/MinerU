"""Verified known-ground-truth self-supervised evaluator for SaT ONNX paragraph/sentence splitting."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCVORTEX_ROOT = _REPO_ROOT.parent / "DocVortex"

_ABBREV_PATTERN = re.compile(
    r"\b(?:et al\.|Figs?\.|Eqs?\.|Tables?\.|Sec\.|vs\.|e\.g\.|i\.e\.|No\.|Dr\.|Prof\.|al\.|cf\.|approx\.)\s+",
)
_DIGIT_SPLIT_PATTERN = re.compile(r"\s+(?=\d)")
_STOP_PUNCT_PATTERN = re.compile(r"[)）”’\"];?\s+|;\s+")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_ABBREV_TAIL = ("et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "vs.", "e.g.", "i.e.", "No.", "Dr.", "Prof.", "cf.", "approx.")
_LIST_START_RE = re.compile(r"^(?:[-*+•●○▪▫◦‣⁃–—]\s|[\[(]?\d{1,2}[.)\]]\s)")


def _ensure_docvortex_on_path() -> None:
    docvortex_str = str(_DOCVORTEX_ROOT)
    if _DOCVORTEX_ROOT.is_dir() and docvortex_str not in sys.path:
        sys.path.append(docvortex_str)


def _load_paragraph_resolvers() -> Any:
    module_path = Path(__file__).resolve().parent / "paragraph_resolvers.py"
    spec = importlib.util.spec_from_file_location("_mineru_paragraph_resolvers", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load paragraph_resolvers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalize_text_with_math(block: dict[str, Any]) -> str:
    """Extract plain text from raw ModelJson/RawPage block, normalizing equation_inline to <MATH>."""
    content = block.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for span in content:
        if not isinstance(span, dict):
            continue
        stype = span.get("type")
        if stype == "equation_inline":
            parts.append("<MATH>")
        elif stype in {"text", "code_inline"}:
            txt = span.get("content")
            if isinstance(txt, str):
                parts.append(txt)
        elif stype == "hyperlink":
            children = span.get("content")
            if isinstance(children, list):
                for child in children:
                    if isinstance(child, dict) and isinstance(child.get("content"), str):
                        parts.append(child["content"])
    return "".join(parts).strip()


def _starts_bold(block: dict[str, Any]) -> bool:
    content = block.get("content")
    if not isinstance(content, list):
        return False
    for span in content:
        if not isinstance(span, dict):
            continue
        txt = span.get("content")
        if isinstance(txt, str) and not txt.strip():
            continue
        styles = span.get("styles")
        return bool(isinstance(styles, list) and "bold" in styles)
    return False


def _x_overlap_ratio(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    ix1 = min(a[2], b[2])
    if ix1 <= ix0:
        return 0.0
    min_w = min(a[2] - a[0], b[2] - b[0])
    return (ix1 - ix0) / min_w if min_w > 0 else 0.0


def _collect_interior_splits(slug: str, page_idx: int, block_idx: int, text: str) -> dict[str, list[dict[str, Any]]]:
    """Extract verified interior paragraph splits across 5 linguistic strata."""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if len(text) < 80:
        return out

    def add(stratum: str, label: int, pos_left_end: int, pos_right_start: int) -> None:
        left = text[:pos_left_end].rstrip()
        right = text[pos_right_start:].lstrip()
        if len(left) >= 25 and len(right) >= 25:
            out[stratum].append(
                {
                    "slug": slug,
                    "page_idx": page_idx,
                    "block_index": block_idx,
                    "stratum": stratum,
                    "label": label,
                    "left": left[-300:],
                    "right": right[:300],
                }
            )

    # 1. Abbreviation period splits
    for match in _ABBREV_PATTERN.finditer(text):
        add("mid_sentence_abbrev", 1, match.start() + len(match.group(0).rstrip()), match.end())

    # 2. Numeric continuation splits (e.g., "... 2019)", "... 1.5×", "... 49%")
    for match in _DIGIT_SPLIT_PATTERN.finditer(text):
        if match.start() > 0 and text[match.start() - 1] not in ".!?:;":
            add("mid_sentence_digit", 1, match.start(), match.end())

    # 3. Stop-punctuation continuation splits (after ")", "”", ";")
    for match in _STOP_PUNCT_PATTERN.finditer(text):
        add("mid_sentence_stop_punct", 1, match.start() + 1, match.end())

    # 4. General mid-sentence splits (sample up to 2 per block to avoid dominating)
    general_positions: list[tuple[int, int]] = []
    for match in re.finditer(r"(?<=[^\s.!?:;)”\"])\s+(?=[^\d\s])", text):
        if 30 <= match.start() <= len(text) - 30:
            general_positions.append((match.start(), match.end()))
    if general_positions:
        mid_idx = len(general_positions) // 2
        s, e = general_positions[mid_idx]
        add("mid_sentence_general", 1, s, e)

    # 5. State 2: true inter-sentence split within the same intact paragraph
    for match in _SENTENCE_SPLIT_PATTERN.finditer(text):
        prefix = text[: match.start() + 1]
        if prefix.endswith(_ABBREV_TAIL):
            continue
        add("inter_sentence_same_para", 1, match.start() + 1, match.end())

    return out


def extract_known_ground_truth(
    corpus_dir: Path,
    slugs: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Extract verified positives (interior splits) and verified negatives (same-column distinct paragraphs)."""
    _ensure_docvortex_on_path()
    from docvortex.postprocess import pages as pipeline
    from docvortex.schema import BlockType, ModelJson

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for slug in slugs:
        model_path = corpus_dir / slug / "model.json"
        if not model_path.is_file():
            continue
        raw = json.loads(model_path.read_text(encoding="utf-8"))
        raw["extensions"] = {}
        model = ModelJson.model_validate(raw)
        raw_pages = [
            pipeline._blocks_to_raw_page_info(page_blocks, page_idx=pidx, use_bbox=True)
            for page_blocks, pidx in zip(model.pages, model.resolved_page_indices, strict=True)
        ]
        pipeline.repair_pdf_layout(raw_pages)

        for page in raw_pages:
            pidx = page["page_idx"]
            blocks = [
                b
                for b in page["blocks"]
                if isinstance(b, dict)
                and b.get("type") == BlockType.TEXT
                and not b.get("_caption_fragment")
                and b.get("_reference_start") is None
                and len(b.get("lines") or []) >= 2
                and isinstance(b.get("bbox"), list)
                and len(b["bbox"]) == 4
            ]
            # Interior paragraph positives (verified single paragraph blocks)
            for b in blocks:
                text = _normalize_text_with_math(b)
                for key, items in _collect_interior_splits(slug, pidx, int(b["index"]), text).items():
                    strata[key].extend(items)

            # Same-column consecutive distinct paragraphs (verified paragraph breaks)
            for prev, curr in zip(blocks, blocks[1:]):
                if curr["index"] - prev["index"] > 2:
                    continue
                pb, cb = prev["bbox"], curr["bbox"]
                if _x_overlap_ratio(pb, cb) < 0.80:
                    continue
                pw = max(pb[2] - pb[0], 1e-6)
                cw = max(cb[2] - cb[0], 1e-6)
                if min(pw, cw) / max(pw, cw) < 0.70:
                    continue
                vgap = cb[1] - pb[3]
                if not (-0.005 <= vgap <= 0.08):
                    continue
                left = _normalize_text_with_math(prev)
                right = _normalize_text_with_math(curr)
                if len(left) < 30 or len(right) < 30:
                    continue
                is_hard = (
                    left.endswith((":", ")", "）", "”", '"', ";"))
                    or bool(_LIST_START_RE.match(right))
                    or right[:1].isdigit()
                    or _starts_bold(curr)
                )
                stratum = "true_para_break_hard" if is_hard else "true_para_break_general"
                strata[stratum].append(
                    {
                        "slug": slug,
                        "page_idx": pidx,
                        "block_index": f"{prev['index']}->{curr['index']}",
                        "stratum": stratum,
                        "label": 0,
                        "left": left[-300:],
                        "right": right[:300],
                    }
                )
    return strata


def evaluate_self_supervised(
    corpus_dir: Path,
    slugs: list[str],
    *,
    max_per_stratum: int = 150,
    seed: int = 42,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Sample verified pairs per stratum and benchmark SaTOnnxResolver."""
    resolvers = _load_paragraph_resolvers()
    resolver = resolvers.SaTOnnxResolver(local_files_only=local_files_only)
    resolver({"previous_tail": "Warmup sentence.", "next_head": "Next sentence."})

    all_strata = extract_known_ground_truth(corpus_dir, slugs)
    rng = random.Random(seed)
    sampled: dict[str, list[dict[str, Any]]] = {}
    for name, items in sorted(all_strata.items()):
        if len(items) <= max_per_stratum:
            sampled[name] = list(items)
        else:
            sampled[name] = rng.sample(items, max_per_stratum)

    latencies_ms: list[float] = []
    stratum_summary: dict[str, dict[str, Any]] = {}
    fp_examples: list[dict[str, Any]] = []
    fn_examples: list[dict[str, Any]] = []

    tp = fp = fn = tn = 0
    for name, items in sampled.items():
        counts = {"continue": 0, "uncertain": 0, "separate": 0}
        p_sum = 0.0
        for item in items:
            t0 = perf_counter()
            res = resolver({"previous_tail": item["left"], "next_head": item["right"]})
            latencies_ms.append((perf_counter() - t0) * 1000.0)
            dec = res["decision"]
            p_val = float(res["p_boundary"])
            counts[dec] += 1
            p_sum += p_val

            if name.startswith("mid_sentence_"):
                if dec == "continue":
                    tp += 1
                else:
                    fn += 1
                    if len(fn_examples) < 12:
                        fn_examples.append({**item, "decision": dec, "p_boundary": p_val})
            elif name.startswith("true_para_break_"):
                if dec == "continue":
                    fp += 1
                    if len(fp_examples) < 12:
                        fp_examples.append({**item, "decision": dec, "p_boundary": p_val})
                else:
                    tn += 1

        n = len(items)
        stratum_summary[name] = {
            "pool_size": len(all_strata[name]),
            "evaluated": n,
            "continue": counts["continue"],
            "uncertain": counts["uncertain"],
            "separate": counts["separate"],
            "continue_rate": round(counts["continue"] / n, 4) if n else 0.0,
            "separate_or_uncertain_rate": round((counts["separate"] + counts["uncertain"]) / n, 4) if n else 0.0,
            "mean_p_boundary": round(p_sum / n, 4) if n else 0.0,
        }

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fmr = fp / (fp + tn) if (fp + tn) else 0.0
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    p95 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))] if latencies_ms else 0.0

    return {
        "slugs_count": len(slugs),
        "max_per_stratum": max_per_stratum,
        "mid_sentence_vs_true_para_break": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_merge_rate": round(fmr, 4),
        },
        "latency_ms_p50": round(p50, 3),
        "latency_ms_p95": round(p95, 3),
        "strata": stratum_summary,
        "fp_examples": fp_examples,
        "fn_examples": fn_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_dir", type=Path, help="Directory containing <slug>/model.json captures")
    parser.add_argument("--slugs-file", type=Path, default=None, help="JSON list of active slugs to evaluate")
    parser.add_argument("--max-per-stratum", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.slugs_file is not None:
        slugs = json.loads(args.slugs_file.read_text(encoding="utf-8"))
    else:
        slugs = sorted(p.parent.name for p in args.corpus_dir.glob("*/model.json"))

    report = evaluate_self_supervised(
        args.corpus_dir,
        slugs,
        max_per_stratum=args.max_per_stratum,
        seed=args.seed,
    )
    agg = report["mid_sentence_vs_true_para_break"]
    print(
        f"MidSentence vs TrueParaBreak: P={agg['precision']:.4f} R={agg['recall']:.4f} "
        f"F1={agg['f1']:.4f} FMR={agg['false_merge_rate']:.4f} "
        f"(tp={agg['tp']} fp={agg['fp']} fn={agg['fn']} tn={agg['tn']}) "
        f"latency_p50={report['latency_ms_p50']:.2f}ms p95={report['latency_ms_p95']:.2f}ms"
    )
    for name, st in report["strata"].items():
        print(
            f"  {name:26s}: pool={st['pool_size']:4d} eval={st['evaluated']:3d} "
            f"cont={st['continue']:3d} unc={st['uncertain']:2d} sep={st['separate']:3d} "
            f"cont_rate={st['continue_rate']:.4f} mean_p={st['mean_p_boundary']:.4f}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
