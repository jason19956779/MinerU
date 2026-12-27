"""Report differences from G10 source transcriptions without overwriting the original notes."""

import argparse
import json
import re
from pathlib import Path

from ...benchmark_lab import ROOT, digest
from ..common import read_json, write_json
from .prepare_transcription import PACK
from .score import _bbox_close
from .score_g08 import indexed

_GREEK_INLINE_RE = re.compile(
    r"\$(\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|"
    r"pi|varpi|rho|varrho|sigma|varsigma|tau|upsilon|phi|varphi|chi|psi|omega|"
    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega))\$"
)


def distance(reference: str, text: str) -> int:
    """Character insertions, deletions and substitutions at unit cost."""
    previous = list(range(len(text) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(text, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def transcription(note: str) -> str:
    """Decode G10 reviewer annotations only. Preserve punctuation and errors for adjudication."""
    return " ".join(note.removesuffix("[end]").split(" (Note: I have ", 1)[0].replace("[newline]", " ").split())


def normalized(text: str) -> str:
    """Compare inline math as LaTeX content while preserving escaped currency markers."""
    text = re.sub(r"\\footnotemark\[(\d+)\]", r"^{\1}", text)
    text = _GREEK_INLINE_RE.sub(r"\1", text)
    return " ".join(text.split())


def page_loss(page: dict) -> bool:
    """Flag pages consisting entirely of page furniture with substantial prose for PDF inspection."""
    blocks = page["blocks"]
    if any(b["type"] not in {"header", "footer", "page_number"} for b in blocks):
        return False
    return (
        sum(
            len(s["content"])
            for b in blocks
            for s in b.get("content", [])
            if isinstance(s, dict) and isinstance(s.get("content"), str)
        )
        >= 200
    )


def load_decisions(pack: Path, adjudication: dict) -> list[dict]:
    tasks = indexed([json.loads(x) for x in (pack / "tasks.jsonl").read_text(encoding="utf8").splitlines()])
    answers = indexed([json.loads(x) for x in (pack / "gold.jsonl").read_text(encoding="utf8").splitlines()])
    excluded = adjudication["excluded"]
    if digest(pack / "gold.jsonl") != adjudication["answers"] or not excluded.keys() <= answers.keys():
        raise ValueError("Invalid adjudication revision")
    if tasks.keys() != answers.keys():
        raise ValueError("Incomplete G10")
    sources = read_json(pack / "sources.json")
    archived = ROOT / "archive/v2-review-01"
    prior = {r["stable_id"]: r for name in ("score.json", "score_g08.json") for r in read_json(archived / name)["regions"]}
    rows = []
    for sid, task in tasks.items():
        answer = answers[sid]
        old = sid.removeprefix("G10:")
        source = sources[old]
        if digest(archived / source["score"]) != source["sha256"]:
            raise ValueError("Changed archived results")
        for field in ("crop_image_path", "full_page_image_path"):
            if digest(pack / "images" / Path(task[field]).name) != source[field]:
                raise ValueError("Changed source evidence")
        if any(task[k] != answer[k] for k in ("sha256", "item_key", "page_1based", "case_index", "pack_id", "split")):
            raise ValueError(sid)
        ref = normalized(transcription(answer["review_note"])) if answer["gold_label"] == 1 and sid not in excluded else None
        if ref == "":
            raise ValueError("Empty transcription")
        row = prior[old]
        text = row["live"]["text"] if "live" in row else row["candidate"]["transcript"]
        rows.append(
            {
                "source_id": old,
                "excluded": excluded.get(sid),
                "reference": ref,
                "historical": text,
                "historical_distance": distance(ref, normalized(text)) if ref is not None else None,
                "case": task["case_index"] + 1,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    root = args.study
    pack = ROOT / "archive/g10-original/hybrid_series/gold_verification" / PACK
    rows = load_decisions(pack, read_json(root / "adjudication.json"))
    scan = read_json(root / "input/plan.json")["cases"]["scan"]["sha256"]
    (source,) = (ROOT / "archive/legacy/hybrid_series/gold_verification").glob("G08_*")
    keys = read_json(source / "candidate_key.json")["candidate_key"]
    losses = []
    for path in sorted((root / "runs").glob("*/*/*/*/middle.json")):
        doc = read_json(path)
        run = path.parent.relative_to(root).as_posix()
        for page in doc["pages"]:
            if page_loss(page):
                losses.append([run, page["page_idx"] + 1])
        if path.parts[-5] != "scan":
            continue
        for row in rows:
            sid = row["source_id"]
            if not sid.startswith("G08:" + scan + ":") or row["reference"] is None:
                continue
            box = keys[sid]["normalized_bbox"]
            page_num = int(sid.split(":")[2])
            (page,) = [p for p in doc["pages"] if p["page_idx"] == page_num - 1]
            blocks = list(page["blocks"])
            for parent in page["blocks"]:
                if parent["type"] in ("image", "table", "chart"):
                    blocks.extend(parent["content"])
            hits = [b for b in blocks if _bbox_close(b.get("bbox"), box)]
            if len(hits) != 1:
                raise ValueError(f"Check missing or ambiguous region {sid} manually")
            text = normalized("".join(s["content"] for s in hits[0]["content"]))
            result = {"distance": distance(row["reference"], text), "text": text, "role": hits[0]["type"]}
            for mode in ("full", "default"):
                result[mode] = text in normalized((path.parent / f"{mode}.md").read_text(encoding="utf8"))
            row.setdefault("live", {})[run] = result
    write_json(root / "transcription.json", {"rows": rows, "page_loss_flags": losses, "answers": digest(pack / "gold.jsonl")})
    print(
        "Scored",
        sum(r["reference"] is not None for r in rows),
        "of",
        len(rows),
        "G10 historical cases and flagged",
        len(losses),
        "pages",
    )


if __name__ == "__main__":
    main()
