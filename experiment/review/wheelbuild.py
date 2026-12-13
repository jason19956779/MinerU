import csv, hashlib, base64, io, os, zipfile
from pathlib import Path
root=Path(__file__).parent.resolve()
env_repo=os.environ.get("DOCVORTEX_REPO")
if env_repo:
    src=Path(env_repo)/'src'
elif (root.parents[2]/'DocVortex/src').is_dir():
    src=root.parents[2]/'DocVortex/src'
else:
    src=root.parent/'DocVortex/src'
old=next(root.parent.glob('reimagining-*/*.whl'))
def digest(data):
    return 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
with zipfile.ZipFile(old) as orig,zipfile.ZipFile(root/old.name.replace('mineru.1','mineru.8'),'w',zipfile.ZIP_DEFLATED) as target:
    record=next(n for n in orig.namelist() if n.endswith('/RECORD'))
    rows=[]
    changed = {'docvortex/postprocess/'+name+'.py' for name in ['paragraphs','pdf_figures','pages','pdf_footnotes']}
    changed.update(['docvortex/schema.py','docvortex/foundation/_text.py','docvortex/public_api.py','docvortex/render/_internal/common/planner.py','docvortex/render/_internal/epub/renderer.py','docvortex/render/_internal/structured_content/renderer.py'])
    original_names = set()
    for name,h,size in csv.reader(io.StringIO(orig.read(record).decode())):
        if name==record:continue
        original_names.add(name)
        data=orig.read(name)
        assert digest(data)==h
        if name in changed:
            data=(src/name).read_bytes()
        if name.endswith(('/METADATA','/version.py')):
            data=data.replace(b'0.8.6+mineru.1',b'0.8.6+mineru.8')
        name=name.replace('mineru.1','mineru.8')
        rows.append([name,digest(data),len(data)])
        target.writestr(name,data)
    for name in sorted(changed - original_names):
        data=(src/name).read_bytes()
        rows.append([name,digest(data),len(data)])
        target.writestr(name,data)
    out=io.StringIO()
    record=record.replace('mineru.1','mineru.8')
    csv.writer(out).writerows(rows+[[record,'','']])
    target.writestr(record,out.getvalue())
print(target.filename)
