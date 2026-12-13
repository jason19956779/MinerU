import sys,zipfile
from pathlib import Path
out=Path(__file__).parent
if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from mineru.kit.main import main
    for tier in ["advanced","standard"]:
        for mode in ["ocr","txt"]:
            for doc,pattern in [("relief","Relief pictorial*.pdf"),("barney","*Firm Resources*.pdf")]:
                name=f"{doc}-{tier}-{mode}"
                archive=out/(name+".zip")
                sys.argv=["mineru-kit","parse",str(next(Path("experiment/layout-experiment-1211-161544/patched/webui/gradio/sources").rglob(pattern))),"--pages","1-2","--tier",tier,"--ocr-mode",mode,"--format","zip","-o",str(archive)]
                try:
                    main()
                except SystemExit as exc:
                    if exc.code: raise
                with zipfile.ZipFile(archive) as z,zipfile.ZipFile(out.parent/"layout-experiment-1211-161544"/name/"candidate.zip") as expected:
                    md=z.read("markdown.md")
                    target=b"Various methods are available" if doc=="relief" else b"strengths and weaknesses and external analyses"
                    print("VERIFIED",name,target in md,md==expected.read("markdown.md"),flush=True)
