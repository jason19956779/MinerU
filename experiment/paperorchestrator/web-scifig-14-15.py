import json
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent


def check(doc, md, trace):
    assert doc["extensions"]["mineru"]["tier"] in ("standard", "advanced")
    assert doc["extensions"]["mineru"] == {"tier": "standard", "parse_mode": "txt"}
    joined = "Gemini-3.1-Pro, GPT-5.2, and Qwen3-VL answer questions"
    assert joined in md
    target = next(b for b in doc["pages"][1]["blocks"] if b["type"] == "text")
    assert target["continues_prev"] is True
    paragraph = next(el for el in trace.select("[data-docvortex-sources]") if joined in el.get_text())
    refs = json.loads(paragraph["data-docvortex-sources"])
    assert [ref["page_idx"] for ref in refs] == [13, 14], refs


def cli_checks():
    from bs4 import BeautifulSoup
    from docvortex.render import render_html
    from docvortex.schema import MiddleJson

    for tier, mode in [("standard", "txt"), ("standard", "ocr"), ("advanced", "ocr")]:
        label = f"after-{tier}-{mode}"
        with (root / f"{label}.log").open("wb") as log:
            subprocess.run([sys.executable, "-X", "utf8", str(root / "parse.py"), tier, mode, "after"], stdout=log, stderr=subprocess.STDOUT, check=True)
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
        for pattern,tier,position,pages in [("2026_scifig*", "standard", maximum-1, "14-15")]:
            pdf=next(Path.cwd().glob(pattern+".pdf"))
            reply = client.predict(handle_file(str(pdf)), position, pages, False, api_name="/convert_handler")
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
        app.launch_gradio(api_url=None, api_key=None, server_name="127.0.0.1", server_port=None, output_dir=str(root/"webui8"), enable_example=False, enable_api=True, tier="advanced", api_server_disable_image_analysis=False, api_server_preload_models=False)

