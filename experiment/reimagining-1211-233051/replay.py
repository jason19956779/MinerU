import json, sys, zipfile
from copy import deepcopy
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from mineru.parser import ParseResult
from docvortex.postprocess.paragraphs import merge_para_text_blocks, can_auto_merge_text_blocks

root = Path(__file__).parent
source = next(Path("output/gradio").glob("Reimagining*/middle_json.json"))
baseline = json.loads(source.read_text(encoding="utf8"))

def find(page, role, last=False):
    return next(b for b in (reversed(page["blocks"]) if last else page["blocks"]) if b["type"] == role)

def checked_raw():
    raw = json.loads((root / "standard-before-paragraphs.json").read_bytes())
    for a, b in [(3,5), (5,7), (7,8), (12,13)]:
        prev = find(raw[a-1], "text", last=True)
        curr = find(raw[b-1], "text")
        print("PAIR", a,b, "ordinary geometry/text",can_auto_merge_text_blocks(curr,prev), 
              "boundary flags", [curr.get(k) for k in ("_reference_start","_paragraph_boundary","_pdf_structure")])
        print("  lines", (prev.get("lines") or [])[-1:], (curr.get("lines") or [])[:1])
        result = []
        for mode in ("baseline","header-only","adjacent-figure-page-replay"):
            replay = deepcopy(raw)
            if mode != "baseline":
                for p in (9,11,13,15):
                    replay[p-1]["blocks"][0]["type"]="header"
            if mode == "adjacent-figure-page-replay" and b-a==2:
                # For this diagnostic only, hide the visual page from candidate search and
                # remove the physical gap. Leave the original document indices untouched.
                replay[b-2]["blocks"] = []
                replay[b-1]["page_idx"] -= 1
                replay = replay[:b-2] + replay[b-1:b]
            merge_para_text_blocks(replay)
            current = find(next(p for p in replay if p["page_idx"] == b-(2 if mode=="adjacent-figure-page-replay" and b-a==2 else 1)),"text")
            result.append((mode,current.get("continues_prev",False)))
        print("  ",result)

if (root / "standard-before-paragraphs.json").is_file():
    checked_raw()

patched = deepcopy(baseline)
for p in (9,11,13,15):
    patched["pages"][p-1]["blocks"][0]["type"]="header"
    patched["pages"][p-1]["blocks"][0].pop("level", None)
find(patched["pages"][4], "text")["continues_prev"] = True
find(patched["pages"][12], "text")["continues_prev"] = True
md = ParseResult.from_dict(patched).markdown()
print("RENDER: gap join", "These gains were robust" in md, "headers hidden", "\n## Article" not in md)
for s in ["These gains", "CD4+ T\xa0cell Perturbseq data", "were robust"]:
    i=md.find(s)
    if i>=0: print(repr(md[i:i+330]))

