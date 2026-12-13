import json
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent


def check(doc, md, trace):
    assert doc["extensions"]["mineru"]["tier"] in ("standard", "advanced")
    if len(doc["pages"])==5 and doc["pages"][0]["page_idx"]==0:
        for phrase in ["2025; Mondal","Nano Banana Pro (DeepMind","over PaperBanana","keeps labels"]:
            assert phrase in md, phrase
        image,chart=doc["pages"][2]["blocks"][:2]
        assert image["content"][1]["type"]=="image_caption" and chart["content"][1]["type"]=="chart_caption"
        assert "37 domains." in md and "words, median 1219)." in md
        assert doc["pages"][-1]["blocks"][-4]["type"]=="table" or any(c.get("type")=="table_caption" for b in doc["pages"][-1]["blocks"] if b["index"]==6 for c in b["content"])
        return
    assert "Stage 7: Template Rendering)" in md
    for number, page_idx in [(2,5),(4,12),(6,14)]:
        if number==2:
            el=next(el for el in trace.select("p.docvortex-caption") if el.get_text().startswith("Fig. 2 "))
            assert len(json.loads(el["data-docvortex-sources"]))==2
            continue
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
        for pattern,tier,position,pages in [("2026_scifig*", "standard",maximum-1,"1-2,5-7"),("PaperOrch*","standard",maximum-1,"6,12-16"),("PaperOrch*","advanced",maximum,"6,12-16")]:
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
        app.launch_gradio(api_url=None, api_key=None, server_name="127.0.0.1", server_port=None, output_dir=str(root/"webui7"), enable_example=False, enable_api=True, tier="advanced", api_server_disable_image_analysis=False, api_server_preload_models=False)
