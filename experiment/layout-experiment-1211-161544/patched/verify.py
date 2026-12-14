import sys,zipfile
from pathlib import Path
import os
out=Path(__file__).parent
out = Path(os.environ.get("MINERU_CASE_OUTPUT", out))
if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    from mineru.kit.main import main
    for tier in ["advanced","standard"]:
        for mode in ["ocr","txt"]:
            for doc,pattern in [("relief","Relief pictorial*.pdf"),("barney","*Firm Resources*.pdf")]:
                name=f"{doc}-{tier}-{mode}"
                archive=out/(name+".zip")
                sys.argv=["mineru-kit","parse",str(next(Path.cwd().glob(pattern))),"--pages","1-2","--tier",tier,"--ocr-mode",mode,"--format","zip","-o",str(archive)]
                try:
                    main()
                except SystemExit as exc:
                    if exc.code: raise
                with zipfile.ZipFile(archive) as z,zipfile.ZipFile(Path(__file__).parent.parent/name/"candidate.zip") as expected:
                    md=z.read("markdown.md")
                    target=b"Various methods are available" if doc=="relief" else b"strengths and weaknesses and external analyses"
                    if target not in md or md != expected.read("markdown.md"):
                        raise AssertionError(f"{name}: missing text or Markdown differs from baseline")
                    print("VERIFIED", name, flush=True)
