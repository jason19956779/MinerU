"""Step 5 production qualification runner (zero experiment/ imports)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import distributions
from pathlib import Path
from typing import Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _assert_prod_imports(repo_root: Path, dv_src: Path) -> tuple[Any, Any]:
    import docvortex
    import mineru

    dv_file = Path(docvortex.__file__).resolve()
    m_file = Path(mineru.__file__).resolve()
    if not dv_file.is_relative_to(dv_src.resolve()):
        raise RuntimeError(f"docvortex loaded outside working tree: {dv_file}")
    if not m_file.is_relative_to((repo_root / "mineru").resolve()):
        raise RuntimeError(f"mineru loaded outside working tree: {m_file}")
    for mod_name in list(sys.modules):
        top = mod_name.split(".")[0]
        if top in {"experiment", "benchmark"}:
            raise RuntimeError(f"Lab module leaked into production run: {mod_name}")
    return mineru, docvortex


def _save_outputs(out_dir: Path, parsed: Any) -> dict[str, str]:
    from docvortex.export import materialize_middle, validate_materialized_assets
    from mineru.parser.base import ParseResult
    from mineru.render.contracts import RenderMode

    out_dir.mkdir(parents=True, exist_ok=True)
    middle, assets = materialize_middle(parsed.middle_json)
    payloads = dict(assets.items())
    validate_materialized_assets(middle, payloads)
    canonical_middle = _encode(middle.model_dump(mode="json", by_alias=True, exclude_none=True))
    materialized_result = ParseResult(middle, pipeline_metadata=parsed.pipeline_metadata)
    default_md = materialized_result.markdown(mode=RenderMode.DEFAULT).encode("utf-8")
    full_md = materialized_result.markdown(mode=RenderMode.FULL).encode("utf-8")
    assets_json = _encode({k: _sha256_bytes(v) for k, v in payloads.items()})
    files = {
        "default.md": default_md,
        "full.md": full_md,
        "middle.json": canonical_middle,
        "assets.json": assets_json,
    }
    for name, blob in files.items():
        (out_dir / name).write_bytes(blob)
    return {name: _sha256_bytes(blob) for name, blob in files.items()}


def _run_entrypoints(out_root: Path, repo_root: Path, dv_src: Path) -> None:
    mineru, docvortex = _assert_prod_imports(repo_root, dv_src)
    from mineru.config import get_config
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.parser import MinerUParser, parse, parse_async
    from mineru.parser.writer import FileBasedDataWriter

    if get_config().model.vlm.server_url:
        raise RuntimeError("Unexpected remote VLM server_url configured")

    archive = repo_root / "benchmark" / "archive"
    ep_dir = out_root / "entrypoints"
    ep_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "mineru_file": mineru.__file__,
        "docvortex_file": docvortex.__file__,
        "docvortex_version": docvortex.__version__,
        "python": sys.version,
        "platform": platform.platform(),
    }

    # 1. Sync vs Async vs Batch parity on native & notes
    native_pdf = archive / "rc2-final01" / "input" / "native.pdf"
    notes_pdf = archive / "rc2-final01" / "input" / "notes.pdf"
    t0 = time.perf_counter()
    res_sync = parse(native_pdf, tier="hybrid", ocr_mode="auto", image_analysis=False)
    sync_s = time.perf_counter() - t0
    h_sync = _save_outputs(ep_dir / "parity_sync_native", res_sync)

    t0 = time.perf_counter()
    res_async = asyncio.run(parse_async(native_pdf, tier="hybrid", ocr_mode="auto", image_analysis=False))
    async_s = time.perf_counter() - t0
    h_async = _save_outputs(ep_dir / "parity_async_native", res_async)

    parser = MinerUParser(tier="hybrid", parse_mode="auto", image_analysis=False)
    t0 = time.perf_counter()
    batch_res = parser.parse_batch([native_pdf, notes_pdf])
    batch_s = time.perf_counter() - t0
    h_batch_native = _save_outputs(ep_dir / "parity_batch_native", batch_res[0])
    h_batch_notes = _save_outputs(ep_dir / "parity_batch_notes", batch_res[1])

    # ParseResult.save() roundtrip check
    with tempfile.TemporaryDirectory() as tmp:
        writer = FileBasedDataWriter(tmp)
        res_sync.save(writer)
        save_files = sorted(p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file())
        assert "markdown.md" in save_files and "middle_json.json" in save_files and "structured_content.json" in save_files

    assert h_sync == h_async == h_batch_native, f"Sync/Async/Batch mismatch: {h_sync} vs {h_async} vs {h_batch_native}"
    report["parity"] = {
        "sync_eq_async_eq_batch_native": True,
        "hashes_native": h_sync,
        "hashes_batch_notes": h_batch_notes,
        "save_roundtrip_files": save_files,
        "seconds": {"sync": round(sync_s, 2), "async": round(async_s, 2), "batch_2": round(batch_s, 2)},
        "pipeline_metadata_native": res_sync.pipeline_metadata,
    }
    print("PARITY OK: sync == async == batch_native", flush=True)

    # 2. Sliced page_range G19 TXT & OCR checks
    intake = json.loads((archive / "step4-intake01" / "intake_manifest.json").read_bytes())
    pdf_dir = Path(intake["pdf_dir"])
    by_slug = {d["sha256"][:12]: pdf_dir / d["relative_path"] for d in intake["documents"]}

    g19_checks: dict[str, Any] = {}
    for slug, page_range in (
        ("f081ff737602", "2,5"),
        ("83be74f34bad", "6,8"),
        ("b137953efa1b", "8,12"),
        ("f1d318b0dd76", "60,176"),
    ):
        res = parse(by_slug[slug], tier="hybrid", ocr_mode="auto", image_analysis=False, page_range=page_range)
        hashes = _save_outputs(ep_dir / f"g19_{slug}", res)
        d_txt = (ep_dir / f"g19_{slug}" / "default.md").read_text(encoding="utf-8")
        f_txt = (ep_dir / f"g19_{slug}" / "full.md").read_text(encoding="utf-8")
        mid = json.loads((ep_dir / f"g19_{slug}" / "middle.json").read_bytes())
        entry: dict[str, Any] = {
            "page_range": page_range,
            "hashes": hashes,
            "refinements": res.pipeline_metadata.get("hybrid_refinements"),
        }
        if slug == "f081ff737602":
            assert d_txt.count("\t") == 0 and f_txt.count("\t") == 0, "Tabs leaked into f081ff737602"
            entry["tabs_default"] = 0
            entry["tabs_full"] = 0
        elif slug in ("83be74f34bad", "b137953efa1b"):
            bold_c = tot_c = 0
            for p in mid["pages"]:
                for b in p["blocks"]:
                    if b["type"] == "text":
                        for sp in b.get("content", []):
                            if isinstance(sp, dict) and sp.get("type") == "text":
                                n = len(sp.get("content", "").strip())
                                tot_c += n
                                if "bold" in (sp.get("styles") or []):
                                    bold_c += n
            assert bold_c == 0, f"Bold prose remained in {slug}: {bold_c}/{tot_c}"
            entry["bold_chars"] = f"{bold_c}/{tot_c}"
            if slug == "b137953efa1b":
                assert "<br>· May check" in d_txt and "researcher\u2019s" in d_txt and "&#x27;" not in d_txt
                entry["table_br_dot_and_curly_ok"] = True
        elif slug == "f1d318b0dd76":
            rel_d = (archive / "step4-preds01/runs/f1d318b0dd76/release/default.md").read_text(encoding="utf-8")
            rel_f = (archive / "step4-preds01/runs/f1d318b0dd76/release/full.md").read_text(encoding="utf-8")
            assert d_txt == rel_d and f_txt == rel_f, "f1d318b0dd76 OCR output diverged from frozen release!"
            for needle in ("Procedure III", "will be generated", "requires it", "specified", "depend", "^{31}"):
                assert needle in d_txt, f"Missing {needle!r} in f1d318b0dd76"
            entry["eq_frozen_release"] = True
        g19_checks[slug] = entry
        print(f"G19 {slug} ({page_range}) OK", flush=True)
    report["g19_checks"] = g19_checks

    # 3. G18 Case #13 + 3 Earlier-Gold PDFs via shipped parse(tier="hybrid")
    g18_plan = json.loads((archive / "rc2-g18-01" / "g18_plan.json").read_bytes())
    g18_paths = {j["sha12"]: Path(j["path"]) for j in g18_plan["jobs"]}
    gold_checks: dict[str, Any] = {}
    for slug in ("b1c1338f9ecb", "c21128ceb5fa", "3d67d1ae3971", "16501a6a6f77"):
        res = parse(g18_paths[slug], tier="hybrid", ocr_mode="auto", image_analysis=False)
        hashes = _save_outputs(ep_dir / f"gold_{slug}", res)
        d_txt = (ep_dir / f"gold_{slug}" / "default.md").read_text(encoding="utf-8")
        f_txt = (ep_dir / f"gold_{slug}" / "full.md").read_text(encoding="utf-8")
        entry = {"hashes": hashes, "refinements": res.pipeline_metadata.get("hybrid_refinements")}
        if slug == "b1c1338f9ecb":
            assert "19.4 ( $\\pm$ 7.1)" in d_txt and "19.4 ( $\\pm$ 7.1)" in f_txt
            assert "2.06 ( $\\pm$ 2.05)" in d_txt and "2.06 ( $\\pm$ 2.05)" in f_txt
            assert res.pipeline_metadata["hybrid_refinements"]["table_decimal_repair"] == 40
            entry["case13_and_p9_ok"] = True
        elif slug == "c21128ceb5fa":
            from tools.hybrid_series.score_assignment_review import extract_distance

            assert extract_distance(d_txt, 0) == "2.5m" and extract_distance(d_txt, 1) == "1.5m"
            assert extract_distance(f_txt, 0) == "2.5m" and extract_distance(f_txt, 1) == "1.5m"
            entry["distances_ok"] = True
        elif slug == "3d67d1ae3971":
            assert "| Main fields | Fields of education | Frequency | Percentage |" in d_txt
            assert "|  | Linguistics | 15 | 11.00 |" in d_txt
            assert "4. Literature analysis" in d_txt
            entry["column_split_and_p9_ok"] = True
        elif slug == "16501a6a6f77":
            assert "Locke, K. 1996" in d_txt and "Locke, K. 1996" in f_txt
            entry["locke_joined_ok"] = True
            entry["eds_count"] = d_txt.count("(eds.)")
        gold_checks[slug] = entry
        print(f"GOLD {slug} OK", flush=True)
    report["gold_checks"] = gold_checks
    report["device"] = str(cached_runtime_device())
    (ep_dir / "entrypoints_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _dev6_worker(out_root: Path, repo_root: Path, dv_src: Path, case: str, batch: int) -> None:
    mineru, docvortex = _assert_prod_imports(repo_root, dv_src)
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.model.vlm.selector import resolve_vlm_engine
    from mineru.parser import parse

    pdf_path = repo_root / "benchmark" / "archive" / "rc2-final01" / "input" / f"{case}.pdf"
    batch_dir = out_root / "dev6" / case / str(batch)
    env_payload = {
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "vlm": resolve_vlm_engine(),
        "mineru": mineru.__file__,
        "docvortex": docvortex.__file__,
        "version": docvortex.__version__,
        "dependencies": {d.name: d.version for d in distributions() if d.name},
    }
    (batch_dir / "environment.json").write_bytes(_encode(env_payload))

    for idx in range(5):
        run_dir = batch_dir / str(idx)
        run_dir.mkdir(parents=True, exist_ok=False)
        t0 = time.perf_counter()
        parsed = parse(pdf_path, tier="hybrid", ocr_mode="auto", image_analysis=False)
        elapsed = time.perf_counter() - t0
        hashes = _save_outputs(run_dir, parsed)
        rec = {
            "case": case,
            "batch": batch,
            "index": idx,
            "seconds": elapsed,
            "device": str(cached_runtime_device()),
            "pipeline": parsed.pipeline_metadata,
            "hashes": hashes,
        }
        (run_dir / "result.json").write_bytes(_encode(rec))
        print("DONE", case, batch, idx, round(elapsed, 2), hashes["default.md"][:12], flush=True)


def _run_dev6(out_root: Path, repo_root: Path, dv_src: Path, cases: list[str]) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(dv_src) + os.pathsep + str(repo_root)
    for batch in range(2):
        for case in cases:
            batch_dir = out_root / "dev6" / case / str(batch)
            if (batch_dir / "complete").exists():
                print("Skipping complete", batch_dir, flush=True)
                continue
            if batch_dir.exists():
                raise RuntimeError(f"Incomplete prior directory: {batch_dir}")
            batch_dir.mkdir(parents=True, exist_ok=False)
            cmd = [
                sys.executable,
                "-B",
                "-u",
                __file__,
                "dev6-worker",
                str(out_root),
                str(repo_root),
                str(dv_src),
                case,
                str(batch),
            ]
            print("Starting", case, f"batch={batch}", flush=True)
            with (batch_dir / "log.txt").open("wb") as log_f:
                subprocess.run(cmd, check=True, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            (batch_dir / "complete").write_bytes(_encode(cmd))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ep = sub.add_parser("entrypoints")
    ep.add_argument("out", type=Path)

    d6 = sub.add_parser("dev6")
    d6.add_argument("out", type=Path)
    d6.add_argument("--cases", nargs="+", required=True)

    wk = sub.add_parser("dev6-worker")
    wk.add_argument("out", type=Path)
    wk.add_argument("repo_root", type=Path)
    wk.add_argument("dv_src", type=Path)
    wk.add_argument("case")
    wk.add_argument("batch", type=int)

    args = parser.parse_args()
    repo_root = Path(".").resolve()
    dv_src = (repo_root.parent / "DocVortex" / "src").resolve()

    if args.cmd == "entrypoints":
        _run_entrypoints(args.out.resolve(), repo_root, dv_src)
    elif args.cmd == "dev6":
        _run_dev6(args.out.resolve(), repo_root, dv_src, args.cases)
    else:
        _dev6_worker(args.out.resolve(), args.repo_root.resolve(), args.dv_src.resolve(), args.case, args.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
