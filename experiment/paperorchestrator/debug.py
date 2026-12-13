import json, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from mineru.kit.main import main

root = Path(__file__).resolve().parent
pdf = next(Path.cwd().glob("2026_scifig*.pdf"))


def capture(frame, event, _arg):
    if event != "call":
        return
    if frame.f_code.co_name == "_group_page_spans_by_block":
        pages = [str(frame.f_locals["page_model_list"])[:800],[(s.bbox,s.content) for s in frame.f_locals["page_spans"] if s.bbox[1]<280]]
        (root / f"{label}-pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf8")
        sys.setprofile(None)


if __name__ == "__main__":
    tier, mode, prefix = sys.argv[1:]
    label = f"debug-{prefix}-{tier}-{mode}"
    if prefix == "before":
        sys.setprofile(capture)
    sys.argv = [
        "mineru-kit", "parse", str(pdf), "--tier", tier, "--ocr-mode", mode,
        "--pages", "5", "--format", "zip", "-o", str(root / f"{label}.zip"),
    ]
    main()



