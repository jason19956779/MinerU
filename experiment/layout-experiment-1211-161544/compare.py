import json,zipfile
from pathlib import Path
for p in sorted(Path(__file__).parent.glob("*-*-*")):
    for n in ["baseline","candidate"]:
        z=p/(n+".zip")
        if not z.exists():continue
        with zipfile.ZipFile(z) as archive:
            md=archive.read("markdown.md").decode()
            data=json.loads(archive.read("middle_json.json"))
        target="are available" if "relief" in p.name else "and external analyses"
        pos=md.lower().find(target)
        page2=next((b for b in data["pages"][1]["blocks"] if b["type"]=="text"),{})
        print(p.name,n,"p2",page2.get("continues_prev",False),repr(md[pos-60:pos+len(target)]),"copyright", "Copyright 1991" in md)
        if "relief" in p.name:
            for phrase in ["sculpture from renaissance","setting is satisfactory"]:
                pos=md.lower().find(phrase)
                print(" ",repr(md[pos-40:pos+25]) if pos>=0 else "missing")
