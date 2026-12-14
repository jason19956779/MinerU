import json, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from mineru.kit.main import main

import os
root = Path(__file__).resolve().parent
root = Path(os.environ.get("MINERU_CASE_OUTPUT", root))
pdf = next(Path.cwd().glob("PaperOrchestrator*.pdf"))


def capture(frame, event, _arg):
    if event != "call":
        return
    if frame.f_code.co_name == "repair_pdf_layout":
        pages = frame.f_locals["pages"]
        (root / f"{label}-pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf8")
        sys.setprofile(None)


if __name__ == "__main__":
    tier, mode, prefix = sys.argv[1:]
    label = f"{prefix}-{tier}-{mode}"
    if prefix == "before":
        sys.setprofile(capture)
    sys.argv = [
        "mineru-kit", "parse", str(pdf), "--tier", tier, "--ocr-mode", mode,
        "--pages", "12-16", "--format", "zip", "-o", str(root / f"{label}.zip"),
    ]
    main()
