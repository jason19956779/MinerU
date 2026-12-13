import json,sys,traceback
from pathlib import Path
out=Path(__file__).parent
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,default=str),encoding="utf8")
if __name__=="__main__":
    sys.path.insert(0,str(Path.cwd()))
    import mineru.backend.analysis.pdf.window as window
    from mineru.backend.postprocess import document
    from mineru.kit.main import main
    original_prepare=window._prepare_window_result
    original_build=document.model_json_to_middle_json
    def observe(state,window_model_list,**kwargs):
        save(run/"layout.json",dict(sizes=[x.size for x in state.images_pil_list],local=state.images_layout_res,vlm=[[{k:b.get(k) for k in ("type","bbox")} for b in pg] for pg in window_model_list]))
        return original_prepare(state,window_model_list,**kwargs)
    def record(model_json,**kwargs):
        (run/"model.json").write_text(model_json.model_dump_json(),encoding="utf8")
        return original_build(model_json,**kwargs)
    window._prepare_window_result=observe
    document.model_json_to_middle_json=record
    for tier in ("advanced","standard"):
        for mode in ("ocr","txt"):
            for doc,pattern in [("relief","Relief pictorial*.pdf"),("barney","*Firm Resources*.pdf")]:
                run=out/f"{doc}-{tier}-{mode}"
                run.mkdir()
                sys.argv=["mineru-kit","parse",str(next(Path.cwd().glob(pattern))),"--pages","1-2","--tier",tier,"--ocr-mode",mode,"--format","zip","-o",str(run/"baseline.zip")]
                try:
                    main()
                except SystemExit as exc:
                    print(run.name,exc.code,flush=True)
                except Exception:
                    traceback.print_exc()
