import json, subprocess, sys, zipfile
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from pathlib import Path
from mineru.kit.gradio.artifacts import RunArtifacts, render_download

import os
out=Path(__file__).parent.resolve()
out = Path(os.environ.get("MINERU_CASE_OUTPUT", out))
pdf=next(Path.cwd().glob("Reimagining research*.pdf"))
def check(j,md,tier):
    assert len(j["pages"])==18 and j["extensions"]["mineru"]["tier"]==tier
    assert "## Article" not in md and "## Findings" not in md
    assert "These gains were robust" in md
    assert "[https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq]" in md
    assert not next(b for b in j["pages"][6]["blocks"] if b["type"]=="text").get("continues_prev")
    assert "Fig. 2 |" in md and "Fig. 3 |" in md
    bodies=[b for b in j["pages"][7]["blocks"] if b["type"] in ("image","chart")]
    assert len(bodies)==(1 if tier=="standard" else 2)
    matches=[c for b in j["pages"][13]["blocks"] if b["type"] in ("image","chart") for c in b["content"] if c["type"].endswith("_caption") and "Extended Data Fig. 1" in str(c["content"])]
    if tier == "advanced":
        assert not matches
        matches=[b for b in j["pages"][13]["blocks"] if b["type"]=="text" and "Extended Data Fig. 1" in str(b["content"])]
    assert len(matches)==1 and "confirmed by matching human" in str(matches[0]["content"])
    assert md.index("Extended Data Fig. 1")<md.index("confirmed by matching human")
if __name__=="__main__":
    for tier in ("standard","advanced"):
        dest=out/f"verified-{tier}.zip"
        with (out/f"verified-{tier}.log").open("wb") as log:
            subprocess.run([sys.executable,"-m","mineru.kit.main","parse",str(pdf),"--tier",tier,"--pages","all","--format","zip","-o",str(dest)],stdout=log,stderr=subprocess.STDOUT,check=True)
        with zipfile.ZipFile(dest) as z:
            check(json.loads(z.read("middle_json.json")),z.read("markdown.md").decode(),tier)
        print("CLI OK",tier,flush=True)
    for f in (out/"webui/gradio").glob("*/middle_json.json"):
        p=f.parent
        art=RunArtifacts(p,p.name.rsplit("_",1)[0],f,p/"markdown.md",p/"structured_content.json",p/"downloads","pdf")
        archive=render_download(art.as_state(),"markdown",allowed_root=out/"webui")
        with zipfile.ZipFile(archive) as z:
            j=json.loads(f.read_bytes())
            check(j,z.read(art.stem+".md").decode(),j["extensions"]["mineru"]["tier"])
        print("GRADIO DOWNLOAD OK",archive,flush=True)
