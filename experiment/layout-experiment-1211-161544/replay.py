import sys,json,zipfile
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from mineru.types import ModelJson
from mineru.parser import ParseResult
from mineru.config import get_config
from mineru.backend.postprocess.document import model_json_to_middle_json
from mineru.kit.common import save_parse_result
root=Path(__file__).parent
def affinity(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return intersection/max(area(a),area(b),1e-12)
def render(m,path):
    r=ParseResult(model_json_to_middle_json(m,llm_aided_config=get_config().llm_aided))
    save_parse_result(r,path,"zip")
def md(path):
    with zipfile.ZipFile(path) as z:
        return z.read("markdown.md").decode()
for run in sorted(root.glob("*-*-*")):
    if not (run/"baseline.zip").exists() or (run/"report.json").exists(): continue
    m=ModelJson.model_validate_json((run/"model.json").read_bytes())
    data=json.loads((run/"layout.json").read_text(encoding="utf8"))
    render(m,run/"control.zip")
    assert md(run/"control.zip")==md(run/"baseline.zip"),run
    changes=[]
    for i,(page,local,size) in enumerate(zip(m.pages,data["local"],data["sizes"],strict=True)):
        boxes=[[v/size[k%2] for k,v in enumerate(d["bbox"])] for d in local]
        for j,b in enumerate(page):
            if b.get("type")!="text": continue
            matches=[k for k,box in enumerate(boxes) if affinity(b["bbox"],box)>=.80]
            if len(matches)!=1: continue
            k=matches[0]
            kind={"footnote":"page_footnote","footer":"footer"}.get(local[k]["label"])
            if not kind or sum(affinity(s["bbox"],boxes[k])>=.80 for s in page if s.get("bbox"))!=1: continue
            changes.append([i,j,kind,round(affinity(b["bbox"],boxes[k]),3),str(b.get("content",""))[:110]])
            b["type"]=kind
    render(m,run/"candidate.zip")
    baseline=md(run/"baseline.zip")
    candidate=md(run/"candidate.zip")
    report=dict(metadata=m.extensions["mineru"],changes=changes,baseline_length=len(baseline),candidate_length=len(candidate),equal=baseline==candidate)
    (run/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(run.name,report)
