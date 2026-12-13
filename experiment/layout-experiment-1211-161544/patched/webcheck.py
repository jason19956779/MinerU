import sys,json,zipfile
from pathlib import Path
out=Path(__file__).parent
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
        for pattern,target,force in [("*Firm Resources*.pdf","strengths and weaknesses and external analyses",True),("Relief pictorial*.pdf","Various methods are available",False)]:
            pdf=next(Path.cwd().glob(pattern))
            reply=client.predict(handle_file(str(pdf)),idx,"1-2",force,api_name="/convert_handler")
            (out/(pdf.stem+"-reply.txt")).write_text(str(reply),encoding="utf8")
            frames=[s for s in reply if isinstance(s,str) and "mineru-rendered-html-frame" in s]
            assert len(frames)==1,str(reply)[:900]
            frame=BeautifulSoup(frames[0],"html.parser").iframe
            dom=BeautifulSoup(frame["srcdoc"],"html.parser")
            merged=[p for p in dom.select("[data-docvortex-sources]") if target in " ".join(p.stripped_strings)]
            assert any(len({s["page_idx"] for s in json.loads(p["data-docvortex-sources"])})==2 for p in merged)
            assert "Copyright 1991" not in dom.body.get_text(" ",strip=True)
            folder=max(output_root.glob("gradio/*/middle_json.json"),key=lambda f:f.stat().st_mtime).parent
            meta=json.loads((folder/"middle_json.json").read_text(encoding="utf8"))["extensions"]["mineru"]
            assert meta["tier"]=="advanced" and target in (folder/"markdown.md").read_text(encoding="utf8")
            print("WEBUI PASS",pdf.name,meta,folder,flush=True)
    finally:
        demo.close()
if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from mineru.kit.gradio import app
    app._launch_gradio_app=smoke
    app.launch_gradio(api_url=None,api_key=None,server_name="127.0.0.1",server_port=None,output_dir=str(out/"webui"),enable_example=False,enable_api=True,tier="advanced",api_server_disable_image_analysis=False,api_server_preload_models=False)


