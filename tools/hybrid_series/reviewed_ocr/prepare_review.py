"""Build a development review queue from paired fast OCR replays."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from docvortex.document.pdf import PDFDocument


from .score import normalized

from tools.hybrid_series.common import BENCHPDF_DIR, REPO_ROOT, SERIES_ROOT, read_json, sha256_file, write_json
from tools.hybrid_series.prepare_gold_tasks import _draw_box

PACK = "G08_hybrid_v2_ocr_controls"
SEED = 20261222


def render_images(path: Path, page: int, bbox: list[float], folder: Path, index: int) -> tuple[str, str]:
    document = PDFDocument(path.read_bytes())
    crop_path = folder / f"{index:02}_crop.png"
    full_path = folder / f"{index:02}_page.png"
    try:
        with document.render_page(page - 1, scale=240 / 72).pil_image as image:
            w, h = image.size
            x0, y0, x1, y1 = [round(v * dim) for v, dim in zip(bbox, (w, h, w, h), strict=True)]
            # Draw just beyond the target so the frame does not obscure the scan.
            _draw_box(image, [(x0 - 4) / w, (y0 - 4) / h, (x1 + 4) / w, (y1 + 4) / h], "", (41, 126, 187), width_px=2)
            with image.crop((max(0, x0 - 40), max(0, y0 - 40), min(w, x1 + 40), min(h, y1 + 40))) as crop:
                crop.save(crop_path)
            image.save(full_path)
    finally:
        document.close()
    return crop_path.relative_to(REPO_ROOT).as_posix(), full_path.relative_to(REPO_ROOT).as_posix()


def identity(row: dict[str, Any]) -> str:
    return f"{row['sha256']}:{row['page']}:{row['index']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    root = SERIES_ROOT / "gold_verification"
    previous = root / "G07_hybrid_v2_ocr_review"
    pack = root / PACK
    key = read_json(previous / "candidate_key.json")
    formerly_truncated = {item["case"] for item in key["excluded"]}
    before = read_json(args.before / "replay.json")
    after = read_json(args.after / "replay.json")
    if before["documents"] != after["documents"] or not before["rows"]:
        raise ValueError("Replay manifests differ or are empty")
    docs = {doc["sha256"]: doc for doc in after["documents"]}
    groups = {k: [] for k in ("rerouted", "recovered", "rejected", "agreement", "disagreement")}
    changes = []
    for old, row in zip(before["rows"], after["rows"], strict=True):
        sid = identity(row)
        if identity(old) != sid or any(old[k] != row[k] for k in ("bbox", "type", "fast", "vlm")):
            raise ValueError(f"Unpaired region {sid}")
        doc = docs[row["sha256"]]
        case = f"{doc['slug']}/p{row['page']}/b{row['index']}"
        changed = old["accepted"] != row["accepted"]
        different = normalized(row["fast"]) != normalized(row["vlm"])
        if changed:
            changes.append({"region": sid, "type": row["type"], "disagreement": different})
        if f"G07:{sid}" in key["candidate_key"] or not row["fast"] or not row["vlm"]:
            continue
        if case in formerly_truncated:
            group = "recovered"
        elif changed and different:
            group = "rerouted"
        elif not old["accepted"] and different:
            group = "rejected"
        elif row["accepted"] and 15 <= len(row["fast"]) <= 160:
            group = "disagreement" if different else "agreement"
        else:
            continue
        groups[group].append(row)
    if len(groups["recovered"]) != len(formerly_truncated):
        raise ValueError("Missing previously truncated transcripts")
    rng = random.Random(SEED)
    for name in ("agreement", "disagreement"):
        pool = groups[name]
        rng.shuffle(pool)
        unique = {row["sha256"]: row for row in pool}
        groups[name] = rng.sample(list(unique.values()), 4)
    queue = [(group, row) for group, group_rows in groups.items() for row in group_rows]
    rng.shuffle(queue)
    order = ["fast_ocr", "vlm"] * ((len(queue) + 1) // 2)
    rng.shuffle(order)
    tasks, mapping = [], {}
    for doc in docs.values():
        if sha256_file((BENCHPDF_DIR / Path((doc["source"]).replace(chr(92), "/")).name)) != doc["sha256"]:
            raise ValueError(f"Changed document {doc['slug']}")
    images = pack / "images"
    images.mkdir(parents=True, exist_ok=False)
    for i, (group, row) in enumerate(queue):
        doc = docs[row["sha256"]]
        sid = "G08:" + identity(row)
        crop, full = render_images(
            (BENCHPDF_DIR / Path((doc["source"]).replace(chr(92), "/")).name), row["page"], row["bbox"], images, i + 1
        )
        a = order[i]
        b = "vlm" if a == "fast_ocr" else "fast_ocr"
        texts = {"fast_ocr": normalized(row["fast"]), "vlm": normalized(row["vlm"])}
        tasks.append(
            {
                "stable_id": sid,
                "case_index": i,
                "pack_id": PACK,
                "split": "dev",
                "sha256": row["sha256"],
                "slug": doc["slug"],
                "page_1based": row["page"],
                "item_key": str(row["index"]),
                "review_tier": 1,
                "subtask": "transcript_comparison",
                "proposal_label": -1,
                "proposal_rationale": "",
                "evidence_summary": f"Physical PDF page {row['page']}",
                "evidence_detail": f"Transcript A\n{texts[a]}\n\nTranscript B\n{texts[b]}",
                "crop_image_path": crop,
                "full_page_image_path": full,
            }
        )
        mapping[sid] = {
            "A": a,
            "B": b,
            "group": group,
            "normalized_bbox": row["bbox"],
            "capture_sha256": doc["capture_sha256"],
            "route": "fast_ocr" if row["accepted"] else "vlm",
        }
    schema = read_json(previous / "schema.json")
    schema.update(
        pack_id=PACK,
        experiment_id="N07",
        title="Hybrid v2 OCR follow-up",
        question=(
            "Compare both transcripts to the outlined source. If they agree, check both against the page. "
            "Record corrections before labeling. Skip unreadable cases."
        ),
    )
    write_json(pack / "schema.json", schema)
    with (pack / "tasks.jsonl").open("x", encoding="utf-8") as out:
        for task in tasks:
            out.write(json.dumps(task, ensure_ascii=False) + "\n")
    write_json(
        pack / "candidate_key.json",
        {"seed": SEED, "replay_sha256": sha256_file(args.after / "replay.json"), "candidate_key": mapping},
    )
    summary = {
        "docs": len(docs),
        "pages": sum(len(d["pages"]) for d in docs.values()),
        "blocks": len(after["rows"]),
        "before": sum(r["accepted"] for r in before["rows"]),
        "after": sum(r["accepted"] for r in after["rows"]),
        "rerouted": len(changes),
        "changed_disagreements": sum(c["disagreement"] for c in changes),
        "review_counts": Counter(g for g, _ in queue),
        "review_documents": len({t["sha256"] for t in tasks}),
    }
    write_json(pack / "comparison.json", {"summary": summary, "changes": changes, "baseline": args.before.name})
    print(summary)


if __name__ == "__main__":
    main()
