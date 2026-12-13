import sys,json,zipfile
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from mineru.kit.gradio.artifacts import RunArtifacts,render_download
root=Path(__file__).parent/"webui"
for f in root.glob("gradio/*/middle_json.json"):
    j=json.loads(f.read_text(encoding="utf8"))
    if j["extensions"]["mineru"]["tier"]!="advanced":continue
    p=f.parent
    stem=p.name.rsplit("_",1)[0]
    art=RunArtifacts(p,stem,f,p/"markdown.md",p/"structured_content.json",p/"downloads","pdf")
    zpath=render_download(art.as_state(),"markdown",allowed_root=root)
    with zipfile.ZipFile(zpath) as z:
        md=z.read(stem+".md").decode()
        assert md==(p/"markdown.md").read_bytes().decode("utf8")
        if stem.startswith("DOC"):
            assert "strengths and weaknesses and external analyses" in md and "Copyright 1991" not in md
            for opening in ("Discussions with members","Address all correspondence"):
                assert any(b["type"]=="page_footnote" and opening in str(b["content"]) for b in j["pages"][0]["blocks"])
        else:
            assert "Various methods are available" in md
            assert any(b["type"]=="page_footnote" and "Utrecht" in str(b["content"]) for b in j["pages"][0]["blocks"])
        print("DOWNLOAD PASS",zpath)

