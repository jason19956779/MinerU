import json
import sys
from pathlib import Path

root = Path(__file__).parent

def save(name, data):
    (root / name).write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf8")

def capture(frame, event, arg):
    if event != "call":
        return
    name = frame.f_code.co_name
    if name == "_prepare_window_result":
        state = frame.f_locals["state"]
        save("standard-layout.json", {
            "sizes": [image.size for image in state.images_pil_list],
            "local": state.images_layout_res,
            "vlm": [[{k: b.get(k) for k in ("type", "bbox")} for b in p]
                    for p in frame.f_locals["window_model_list"]],
        })
    elif name == "merge_para_text_blocks":
        save("standard-before-paragraphs.json", frame.f_locals["pages"])
        sys.setprofile(None)

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    from mineru.kit.main import main
    sys.setprofile(capture)
    sys.argv = ["mineru-kit", "parse", "./Reimagining research papers as interactive and reliable AI agents.pdf",
                "--tier", "standard", "--ocr-mode", "txt", "--pages", "all",
                "--format", "zip", "-o", str(root / "standard.zip")]
    main()
