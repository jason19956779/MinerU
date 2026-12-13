import sys,subprocess,zipfile,json
from pathlib import Path
root=Path(__file__).parent
sys.path.insert(0,str(Path.cwd()))
from verify_final import check
from mineru.kit.gradio.artifacts import RunArtifacts,render_download
if __name__=="__main__":
    for script in ['fixed-webcheck','verify']:
        with (root/(script+'.log')).open('wb') as log:
            subprocess.run([sys.executable,'-X','utf8',str(root/(script+'.py'))],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('OK',script,flush=True)
        if script=='verify':
            checks=[line for line in (root/'verify.log').read_text(encoding='utf8').splitlines() if 'VERIFIED ' in line]
            assert len(checks)==8 and all(line.endswith('True True') for line in checks),checks
            break
        for f in (root/"webui-final/gradio").glob("*/middle_json.json"):
            p=f.parent.resolve()
            art=RunArtifacts(p,p.name.rsplit("_",1)[0],f.resolve(),p/"markdown.md",p/"structured_content.json",p/"downloads","pdf")
            archive=render_download(art.as_state(),"markdown",allowed_root=(root/"webui-final").resolve())
            with zipfile.ZipFile(archive) as z:
                j=json.loads(f.read_bytes())
                check(j,z.read(art.stem+".md").decode(),j["extensions"]["mineru"]["tier"])
            print("GRADIO DOWNLOAD OK",archive,flush=True)
