import sys,json,zipfile
from pathlib import Path
out=Path(__file__).parent
def dict_from_folder(p):
    from mineru.kit.gradio.artifacts import RunArtifacts
    return RunArtifacts(p,p.name.rsplit("_",1)[0],p/"middle_json.json",p/"markdown.md",p/"structured_content.json",p/"downloads","pdf").as_state()
def smoke(demo,*,server_name,server_port,output_root):
    from gradio_client import Client,handle_file
    from bs4 import BeautifulSoup
    from mineru.kit.gradio.artifacts import render_download,persist_parse_result
    from mineru.parser import ParseResult
    demo.launch(server_name=server_name,prevent_thread_lock=True,allowed_paths=[str(output_root)],**demo._mineru_kit_launch_kwargs)
    try:
        client=Client(demo.local_url,verbose=False)
        tiers=next(c for c in demo.config["components"] if c["type"]=="slider" and c["props"].get("maximum",0)>=2)
        idx=int(tiers["props"]["maximum"])
        pdf=next(Path.cwd().glob("Reimagining research*.pdf"))
        for tier_pos,tier in [(idx-1,"standard"),(idx,"advanced")]:
            reply=client.predict(handle_file(str(pdf)),tier_pos,"all",False,api_name="/convert_handler")
            frames=[s for s in reply if isinstance(s,str) and "mineru-rendered-html-frame" in s]
            assert len(frames)==1,str(reply)[:900]
            dom=BeautifulSoup(BeautifulSoup(frames[0],"html.parser").iframe["srcdoc"],"html.parser")
            target="These gains were robust"
            merged=[p for p in dom.select("[data-docvortex-sources]") if target in " ".join(p.stripped_strings)]
            assert any({2,4} <= {s["page_idx"] for s in json.loads(p["data-docvortex-sources"])} for p in merged)
            assert not any(h.get_text(strip=True) in ("Article","Findings") for h in dom.select("h1,h2,h3,h4,h5,h6"))
            folder=max(output_root.glob("gradio/*/middle_json.json"),key=lambda f:f.stat().st_mtime).parent
            j=json.loads((folder/"middle_json.json").read_text(encoding="utf8"))
            assert j["extensions"]["mineru"]["tier"]==tier
            md=(folder/"markdown.md").read_text(encoding="utf8")
            assert target in md and md.index("Extended Data Fig. 1") < md.index("confirmed by matching human")
            assert "[https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq]" in md
            assert not next(b for b in j["pages"][6]["blocks"] if b["type"]=="text").get("continues_prev")
            for number, ending in enumerate(["methods and analyses.", "observation cycles.", "and projection.", "gene was excluded."],1):
                lines=[l for l in md.splitlines() if l.startswith(f"Fig. {number} |")]
                assert len(lines)==1 and lines[0].endswith(ending),lines
            regions = {
                1: (2, "codebase extraction and automated"),
                2: (3, "values within 1.5"),
                3: (5, "human researcher results"),
                4: (7, "one downstream gene"),
            }
            for n, (page_idx, witness) in regions.items():
                element = next(el for el in dom.select("p.docvortex-caption") if el.get_text().startswith(f"Fig. {n} |"))
                refs = json.loads(element["data-docvortex-sources"])
                assert len(refs)==2 and all(ref["page_idx"]==page_idx for ref in refs), refs
                assert refs[0]["bbox"][2] < refs[1]["bbox"][0], refs
                assert witness in element.get_text().replace("\u00a0", " "), element.get_text()
                left, right = refs
                if tier == "advanced" and n == 3:
                    assert left["block_index"] != right["block_index"], refs
                page = j["pages"][page_idx]
                for ref in refs:
                    visual = next(b for b in page["blocks"] if b["index"]==ref["block_index"])
                    assert visual["content"][ref["child_path"][0]]["bbox"] == ref["bbox"]
            archive=render_download(dict_from_folder(folder), "markdown", allowed_root=output_root)
            with zipfile.ZipFile(archive) as z:
                download=z.read(next(n for n in z.namelist() if n.endswith(".md"))).decode()
                assert [l for l in download.splitlines() if l.startswith("Fig. ")]==[l for l in md.splitlines() if l.startswith("Fig. ")]
            print("WEBUI PASS",tier,folder,flush=True)
    finally:
        demo.close()
if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from mineru.kit.gradio import app
    app._launch_gradio_app=smoke
    app.launch_gradio(api_url=None,api_key=None,server_name="127.0.0.1",server_port=None,output_dir=str(out/"linked-captions"),enable_example=False,enable_api=True,tier="advanced",api_server_disable_image_analysis=False,api_server_preload_models=False)


