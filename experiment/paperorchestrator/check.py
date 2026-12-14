import json
import subprocess
import sys
import zipfile
from pathlib import Path

import os
root = Path(__file__).resolve().parent
root = Path(os.environ.get("MINERU_CASE_OUTPUT", root))


def check(doc, md, trace):
    assert doc["extensions"]["mineru"]["tier"] in ("standard", "advanced")
    for number, page_idx in [(4, 12), (6, 14)]:
        expected = [line for line in md.splitlines() if line.lstrip("*").startswith(f"Fig. {number} ")]
        target = "PaperOrchestrator occupies the outermost layer" if number == 4 else "are the two most time-consuming stages"
        assert len(expected) == 1 and target in expected[0], expected
        caption = next(el for el in trace.select("p.docvortex-caption") if el.get_text().startswith(f"Fig. {number} "))
        sources = json.loads(caption["data-docvortex-sources"])
        assert len(sources) == 2 and all(ref["page_idx"] == page_idx for ref in sources), sources
        assert sources[0]["bbox"][2] < sources[1]["bbox"][0]
        blocks = next(page["blocks"] for page in doc["pages"] if page["page_idx"] == page_idx)
        left, right = sources
        for ref in sources:
            owner = next(b for b in blocks if b["index"] == ref["block_index"])
            fragment = owner["content"][ref["child_path"][0]]
            assert fragment["bbox"] == ref["bbox"] and fragment["type"].endswith("_caption")
        owner = next(b for b in blocks if b["index"] == right["block_index"])
        tail = owner["content"][right["child_path"][0]]
        assert tail["continues_from"] == {"page_idx": page_idx, "block_index": left["block_index"], "child_index": left["child_path"][0]}
    assert "fabricated quantitative results (31%)" in md
    assert "fabricated quantitative results most time-consuming" not in md


def cli_checks():
    from bs4 import BeautifulSoup
    from docvortex.render import render_html
    from docvortex.schema import MiddleJson

    for tier, mode in [("standard", "txt"), ("standard", "ocr"), ("advanced", "ocr")]:
        label = f"after-{tier}-{mode}"
        with (root / f"{label}.log").open("wb") as log:
            subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).with_name("parse.py")), tier, mode, "after"], stdout=log, stderr=subprocess.STDOUT, check=True)
        with zipfile.ZipFile(root / f"{label}.zip") as z:
            doc = json.loads(z.read("middle_json.json"))
            assert doc["extensions"]["mineru"] == {"tier": tier, "parse_mode": mode}
            trace = BeautifulSoup(render_html(MiddleJson.from_dict(doc), include_source_map=True), "html.parser")
            check(doc, z.read("markdown.md").decode(), trace)
        print("CLI PASS", tier, mode, flush=True)


def smoke(demo, *, server_name, server_port, output_root):
    from bs4 import BeautifulSoup
    from gradio_client import Client, handle_file
    from mineru.kit.gradio.artifacts import RunArtifacts, render_download

    demo.launch(server_name=server_name, prevent_thread_lock=True, allowed_paths=[str(output_root)], **demo._mineru_kit_launch_kwargs)
    try:
        client = Client(demo.local_url, verbose=False)
        slider = next(c for c in demo.config["components"] if c["type"] == "slider" and c["props"].get("maximum", 0) >= 2)
        maximum = int(slider["props"]["maximum"])
        pdf = next(Path.cwd().glob("PaperOrchestrator*.pdf"))
        for tier, position in [("standard", maximum - 1), ("advanced", maximum)]:
            reply = client.predict(handle_file(str(pdf)), position, "12-16", False, api_name="/convert_handler")
            frames = [item for item in reply if isinstance(item, str) and "mineru-rendered-html-frame" in item]
            assert len(frames) == 1, str(reply)[:900]
            trace = BeautifulSoup(BeautifulSoup(frames[0], "html.parser").iframe["srcdoc"], "html.parser")
            f = max(output_root.glob("gradio/*/middle_json.json"), key=lambda p: p.stat().st_mtime)
            doc = json.loads(f.read_bytes())
            assert doc["extensions"]["mineru"]["tier"] == tier
            p = f.parent
            artifacts = RunArtifacts(p, p.name.rsplit("_", 1)[0], f, p/"markdown.md", p/"structured_content.json", p/"downloads", "pdf")
            download = render_download(artifacts.as_state(), "markdown", allowed_root=output_root)
            with zipfile.ZipFile(download) as z:
                check(doc, z.read(artifacts.stem+".md").decode(), trace)
            print("GRADIO PASS", tier, p, flush=True)
    finally:
        demo.close()


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    if sys.argv[1] == "cli":
        cli_checks()
    else:
        from mineru.kit.gradio import app
        app._launch_gradio_app = smoke
        app.launch_gradio(api_url=None, api_key=None, server_name="127.0.0.1", server_port=None, output_dir=str(root/"webui"), enable_example=False, enable_api=True, tier="advanced", api_server_disable_image_analysis=False, api_server_preload_models=False)
