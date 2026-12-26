import argparse
import io
import json
import os
import time
from pathlib import Path

from docvortex.render.contracts import RenderMode
from docvortex.render.markdown import render_markdown
from pypdf import PdfReader, PdfWriter

from mineru.backend.analyze import doc_analyze
from mineru.config import get_config
from mineru.model.vlm.selector import resolve_vlm_engine
from tools.hybrid_series.common import BENCHPDF_DIR, collect_provenance, create_run_dir, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reviewed source regions in live Hybrid OCR output.")
    parser.add_argument("--candidate-only", action="store_true")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--g08-replay", type=Path, help="Use G08 and the replay.json used to build it.")
    review.add_argument("--g09-replay", type=Path, help="Use G09 and the replay.json used to build it.")
    parser.add_argument("--cases", type=int, nargs="+", help="One-based review numbers")
    args = parser.parse_args()
    flags = ["1"] if args.candidate_only else ["1", "0"]
    name = "G08_hybrid_v2_ocr_controls" if args.g08_replay else "G07_hybrid_v2_ocr_review"
    if args.g09_replay:
        name = "G09_hybrid_v2_footnote_markers"
    pack = Path("benchmark/work/review/hybrid_series/gold_verification") / name
    mapping_path = pack / ("source.json" if args.g09_replay else "candidate_key.json")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if args.g09_replay and sha256_file(pack / "tasks.jsonl") != mapping["tasks_sha256"]:
        raise ValueError("Changed G09 review tasks")
    replay_path = args.g08_replay or args.g09_replay
    sources = {}
    if replay_path:
        if sha256_file(replay_path) != mapping["replay_sha256"]:
            raise ValueError("Incorrect source replay")
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
        sources = {d["sha256"]: d["source"] for d in replay["documents"]}
    tasks = [json.loads(line) for line in (pack / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.cases and (min(args.cases) < 1 or max(args.cases) > len(tasks)):
        raise ValueError("Use one-based case numbers")
    selected = [tasks[n - 1] for n in args.cases] if args.cases else tasks
    tag = name[:3].lower() + ("_candidate" if args.candidate_only else "_paired")
    out = create_run_dir(Path("benchmark/work/N07_reviewed_ocr"), tag=tag)
    print(out, flush=True)
    if get_config().model.vlm.server_url:
        raise ValueError("This experiment requires local models")
    provenance = collect_provenance()
    provenance["engine"] = resolve_vlm_engine()
    provenance["router"] = sha256_file(Path("mineru/backend/analysis/pdf/dual_tier_ocr.py"))
    provenance["hybrid_candidate"] = sha256_file(Path("mineru/backend/analysis/pdf/hybrid_candidate.py"))
    provenance["tasks"] = sha256_file(pack / "tasks.jsonl")
    provenance["gold"] = sha256_file(pack / "gold.jsonl")
    provenance["regions"] = [task["stable_id"] for task in selected]
    write_json(out / "provenance.json", provenance)
    os.environ["MINERU_DUAL_TIER_OCR_MIN_CONF"] = "0.95"
    pages = {}
    for sid in provenance["regions"]:
        _, digest, page, _ = sid.split(":")
        pages[(digest, int(page))] = (
            BENCHPDF_DIR
            / Path((sources[digest] if replay_path else mapping["candidate_key"][sid]["source_pdf"]).replace(chr(92), "/")).name
        )
    for (digest, page), path in pages.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Changed source PDF {path}")
        writer = PdfWriter()
        writer.add_page(PdfReader(str(path)).pages[page - 1])
        buffer = io.BytesIO()
        writer.write(buffer)
        for flag in flags:
            os.environ["MINERU_DUAL_TIER_OCR"] = flag
            start = time.perf_counter()
            mid, model = doc_analyze(
                buffer.getvalue(), effort="hybrid", parse_mode="ocr", page_index_map=[page - 1], image_analysis=False
            )
            elapsed = time.perf_counter() - start
            if len(mid.pages) != 1 or len(model.pages) != 1 or mid.pages[0].page_idx != page - 1:
                raise ValueError(f"Page mismatch for {path} page {page}")
            base = out / f"{digest[:8]}-p{page}-{flag}"
            write_json(base / "model.json", model.to_dict())
            write_json(base / "middle.json", mid.model_dump(mode="json", by_alias=True, exclude_none=True))
            for mode in (RenderMode.DEFAULT, RenderMode.FULL):
                (base / f"{mode.value}.md").write_text(render_markdown(mid, mode=mode), encoding="utf-8")
            print(base.name, round(elapsed, 2), len(model.pages[0]), flush=True)


if __name__ == "__main__":
    main()
