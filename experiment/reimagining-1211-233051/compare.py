import json
import re
import zipfile
from pathlib import Path

root=Path(__file__).parent
def plain(b):
    value=b.get("content","")
    return "".join(plain(x) for x in value) if isinstance(value,list) else str(value or "")
for file in sorted(root.glob("*.zip")):
    with zipfile.ZipFile(file) as z:
        middle=json.loads(z.read("middle_json.json"))
        md=z.read("markdown.md").decode()
    print(file.name,middle["extensions"]["mineru"],len(middle["pages"]))
    print("standalone Article",[(n,repr(s)) for n,s in enumerate(md.splitlines(),1) if re.fullmatch(r"(?:#+ )?Article",s.strip())])
    for n in (1,3,5,7,9,11,13,15):
        blocks=middle["pages"][n-1]["blocks"]
        matches=[(b["type"],b["bbox"],plain(b)[:100],b.get("continues_prev",False)) for b in blocks if
                 b.get("bbox") and b["bbox"][1]<.065 and b["type"] in ("header","text","paragraph_title","doc_title")]
        print("  header",n,matches)
    for a,b in [(2,3),(3,5),(5,7),(7,8),(12,13)]:
        before=next((x for x in reversed(middle["pages"][a-1]["blocks"]) if x["type"]=="text"),{})
        after=next((x for x in middle["pages"][b-1]["blocks"] if x["type"]=="text"),{})
        print("  join",a,b,repr(plain(before)[-75:]),repr(plain(after)[:80]),after.get("continues_prev",False))
    for n in (4,6,8,14,15):
        blocks=middle["pages"][n-1]["blocks"]
        print("  figure page",n,[(b["type"],(plain(b)[:70] if b["type"] in ("paragraph_title","text") else b["bbox"])) for b in blocks])
    for phrase in ("These gains were robust","Findings","Extended Data Fig. 1","confirmed by matching"):
        print(phrase,md.find(phrase))
