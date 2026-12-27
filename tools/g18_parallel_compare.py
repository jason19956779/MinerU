"""Local 27-PDF G18 v2 runner and 3-way comparative analysis tool (Local 760M vs Colab L4 vLLM vs llama-cpp)."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

from tools.colab_remote_driver import _extract_distance, _p95, _save_outputs, _write_json

EXPECTED_G18_STANDARD_SHA256 = "cb0a973227dcc1b6d5f99751e1b1f9a2e6566cfbae2ad5b161b860ad422c3afe"
HASH_KEYS: tuple[str, ...] = ("default.md", "full.md", "middle.json", "assets.json")


def _discover_arms(run_root: Path) -> list[str]:
    found = [
        p.name for p in run_root.iterdir() if p.is_dir() and (p / "results" / "g18" / "g18_run_summary.json").is_file()
    ]

    def _sort_key(name: str) -> tuple[int, str]:
        if name == "local_760m":
            return (0, name)
        if name.endswith("_vllm"):
            return (1, name)
        if name.endswith("_llama"):
            return (2, name)
        return (3, name)

    return sorted(found, key=_sort_key)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_local_prod_imports(repo_root: Path, dv_src: Path) -> tuple[Any, Any]:
    import docvortex
    import mineru

    dv_file = Path(docvortex.__file__).resolve()
    mu_file = Path(mineru.__file__).resolve()
    if not dv_file.is_relative_to(dv_src.resolve()):
        raise RuntimeError(f"docvortex loaded outside working tree: {dv_file}")
    if not mu_file.is_relative_to((repo_root / "mineru").resolve()):
        raise RuntimeError(f"mineru loaded outside working tree: {mu_file}")
    for mod_name in list(sys.modules):
        top = mod_name.split(".")[0]
        if top in {"experiment", "benchmark"}:
            raise RuntimeError(f"Lab module leaked into production run: {mod_name}")
    return mineru, docvortex


def _run_local(out_dir: Path, repo_root: Path, dv_src: Path) -> int:
    from importlib.metadata import PackageNotFoundError, version as pkg_version

    mineru, docvortex = _assert_local_prod_imports(repo_root, dv_src)
    from mineru.config import get_config
    from mineru.model.runtime.device import resolve_small_model_backend
    from mineru.model.runtime.device_state import cached_runtime_device
    from mineru.model.vlm.selector import resolve_vlm_engine
    from mineru.parser import parse

    if get_config().model.vlm.server_url:
        raise RuntimeError("Unexpected remote VLM server_url configured")

    def _opt_ver(name: str) -> str | None:
        try:
            return pkg_version(name)
        except PackageNotFoundError:
            return None

    plan_path = repo_root / "benchmark" / "archive" / "rc2-g18-01" / "g18_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = plan["jobs"]

    g18_dir = out_dir.resolve() / "results" / "g18"
    runs_dir = g18_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    runtime_info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "mineru_file": mineru.__file__,
        "docvortex_file": docvortex.__file__,
        "docvortex_version": docvortex.__version__,
        "vlm_engine": resolve_vlm_engine(),
        "small_backend": resolve_small_model_backend(),
        "vllm_version": _opt_ver("vllm"),
        "mineru_llama_cpp_version": _opt_ver("mineru-llama-cpp"),
        "torch_cuda": {"installed": False},
        "packages": {d.name: d.version for d in distributions() if d.name},
    }
    _write_json(g18_dir / "environment.json", runtime_info)

    records: list[dict[str, Any]] = []
    refinement_totals: dict[str, int] = {}
    by_mode: dict[str, dict[str, Any]] = {}
    total_pages = 0
    total_parse_s = 0.0
    completed = 0
    failed = 0
    devices: set[str] = set()
    vlm_engines: set[str] = set()

    for idx, job in enumerate(jobs):
        sha12 = str(job["sha12"])
        pdf_path = Path(job["path"])
        run_dir = runs_dir / sha12
        run_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        try:
            parsed = parse(pdf_path, tier="hybrid", ocr_mode="auto", image_analysis=False)
            elapsed_s = time.perf_counter() - t0
            hashes = _save_outputs(run_dir, parsed)
            page_count = len(parsed.middle_json.pages)
            ext_mineru = (parsed.middle_json.extensions or {}).get("mineru")
            if isinstance(ext_mineru, dict):
                parse_mode = str(ext_mineru.get("parse_mode", "unknown"))
            elif ext_mineru is not None and hasattr(ext_mineru, "parse_mode"):
                parse_mode = str(ext_mineru.parse_mode)
            else:
                parse_mode = "unknown"
            device = str(cached_runtime_device())
            vlm_engine = resolve_vlm_engine()
            pipe_meta = parsed.pipeline_metadata or {}
            refs = pipe_meta.get("hybrid_refinements") or {}
            if isinstance(refs, dict):
                for key, val in refs.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        refinement_totals[str(key)] = refinement_totals.get(str(key), 0) + int(val)

            rec: dict[str, Any] = {
                "index": idx,
                "sha12": sha12,
                "sha256": str(job["sha256"]),
                "suite": str(job.get("suite", "g18")),
                "status": "ok",
                "elapsed_s": round(elapsed_s, 4),
                "page_count": page_count,
                "parse_mode": parse_mode,
                "device": device,
                "vlm_engine": vlm_engine,
                "torch_peak_vram_mb": None,
                "nvidia_smi_mem_used_mb": None,
                "pipeline_metadata": pipe_meta,
                "hashes": hashes,
            }
            _write_json(run_dir / "result.json", rec)
            records.append(rec)
            completed += 1
            total_pages += page_count
            total_parse_s += elapsed_s
            devices.add(device)
            vlm_engines.add(vlm_engine)
            mode_bucket = by_mode.setdefault(parse_mode, {"docs": 0, "pages": 0, "total_s": 0.0})
            mode_bucket["docs"] += 1
            mode_bucket["pages"] += page_count
            mode_bucket["total_s"] += elapsed_s
            print(
                f"[local-g18] {idx + 1}/{len(jobs)} {sha12} pages={page_count} mode={parse_mode} "
                f"{elapsed_s:.2f}s {hashes['default.md'][:12]}",
                flush=True,
            )
        except Exception as exc:
            elapsed_s = time.perf_counter() - t0
            failed += 1
            err_rec = {
                "index": idx,
                "sha12": sha12,
                "sha256": str(job["sha256"]),
                "suite": str(job.get("suite", "g18")),
                "status": "error",
                "elapsed_s": round(elapsed_s, 4),
                "error": f"{type(exc).__name__}: {exc}",
            }
            _write_json(run_dir / "result.json", err_rec)
            records.append(err_rec)
            print(f"[local-g18] {idx + 1}/{len(jobs)} {sha12} ERROR after {elapsed_s:.2f}s: {exc}", flush=True)

    for bucket in by_mode.values():
        sec = float(bucket["total_s"])
        bucket["total_s"] = round(sec, 2)
        bucket["pages_per_second"] = round(float(bucket["pages"]) / sec, 3) if sec > 0 else 0.0

    ok_recs = [r for r in records if r["status"] == "ok"]
    cold_s = float(ok_recs[0]["elapsed_s"]) if ok_recs else None
    warm_times = [float(r["elapsed_s"]) for r in ok_recs[1:]]
    summary: dict[str, Any] = {
        "ok": failed == 0,
        "jobs_total": len(jobs),
        "jobs_completed": completed,
        "jobs_failed": failed,
        "total_pages": total_pages,
        "total_parse_seconds": round(total_parse_s, 2),
        "cold_first_pdf_seconds": round(cold_s, 2) if cold_s is not None else None,
        "warm_median_s": round(statistics.median(warm_times), 2) if warm_times else None,
        "warm_p95_s": round(_p95(warm_times), 2) if warm_times else None,
        "pages_per_second": round(total_pages / total_parse_s, 3) if total_parse_s > 0 else 0.0,
        "by_parse_mode": by_mode,
        "devices": sorted(devices),
        "vlm_engines": sorted(vlm_engines),
        "small_backend": runtime_info["small_backend"],
        "peak_vram_mb_max": None,
        "refinement_totals": dict(sorted(refinement_totals.items())),
        "runtime_info": {k: v for k, v in runtime_info.items() if k != "packages"},
        "jobs": records,
    }
    _write_json(g18_dir / "g18_run_summary.json", summary)
    return 0 if failed == 0 else 1


def _strip_asset_paths(obj: Any) -> Any:
    """Replace volatile generated asset filenames with placeholders for structural equality checks."""
    if isinstance(obj, dict):
        return {
            k: (
                "<asset>"
                if k in {"path", "image_path"} and isinstance(v, str) and v.startswith("images/")
                else _strip_asset_paths(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_strip_asset_paths(v) for v in obj]
    return obj


def _page_by_idx(middle_dict: dict[str, Any], page_idx: int) -> dict[str, Any]:
    """Locate a page dict by physical page_idx instead of positional list indexing."""
    for page in middle_dict.get("pages", []):
        if isinstance(page, dict) and page.get("page_idx") == page_idx:
            return page
    raise KeyError(f"Page index {page_idx} not found in middle_json")


def _page_asset_digests(assets_map: dict[str, str], page_idx: int) -> list[str]:
    prefix = f"images/page_{page_idx}_"
    return sorted(sha for name, sha in assets_map.items() if name.startswith(prefix))


def _flatten_content(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "".join(_flatten_content(item) for item in val)
    if isinstance(val, dict):
        if "content" in val:
            return _flatten_content(val["content"])
        return json.dumps(val, ensure_ascii=False)
    return "" if val is None else str(val)


def _page_text_preview(page_dict: dict[str, Any], limit: int = 2400) -> str:
    parts: list[str] = []
    for block in page_dict.get("blocks", []):
        btype = block.get("type", "")
        content = block.get("content")
        txt = _flatten_content(content) if content is not None else json.dumps(block, ensure_ascii=False)
        parts.append(f"[{btype}] {txt}")
    joined = "\n".join(parts)
    return joined[:limit]


def _check_tables_and_gold(runs_dir: Path) -> dict[str, Any]:
    def _read_pair(sha12: str) -> tuple[str, str] | None:
        d_path = runs_dir / sha12 / "default.md"
        f_path = runs_dir / sha12 / "full.md"
        if not d_path.is_file() or not f_path.is_file():
            return None
        return d_path.read_text(encoding="utf-8"), f_path.read_text(encoding="utf-8")

    checks: dict[str, Any] = {}
    p = _read_pair("1ab26988f0d6")
    checks["table_1ab26988f0d6_p25"] = bool(
        p and all(s in p[0] for s in ("Claiming a Market", "Demarcating the Market", "Controlling the Market"))
    )
    p = _read_pair("4b069992f1b3")
    checks["table_4b069992f1b3_p3"] = bool(p and "Billingsley et al." in p[0] and "Study focus" in p[0])
    checks["table_4b069992f1b3_p4"] = bool(p and '<td>Search components</td><td colspan="2">Keywords</td>' in p[0])
    p = _read_pair("3d67d1ae3971")
    checks["table_3d67d1ae3971_p9"] = bool(p and "4. Literature analysis" in p[0] and "11. Mathematical modeling" in p[0])
    checks["gold_3d67d1ae3971_p14_split"] = bool(
        p
        and "| Main fields | Fields of education | Frequency | Percentage |" in p[0]
        and "|  | Linguistics | 15 | 11.00 |" in p[0]
    )
    p = _read_pair("b1c1338f9ecb")
    checks["table_b1c1338f9ecb_p9_headers"] = bool(p and "Time (s)" in p[0] and "Confirm time (s)" in p[0])
    checks["table_b1c1338f9ecb_p9_decimal"] = bool(p and "2.06 ( $\\pm$ 2.05)" in p[0] and "2.06 ( $\\pm$ 2.05)" in p[1])
    checks["g18_case13_b1c1338f9ecb_p7"] = bool(p and "19.4 ( $\\pm$ 7.1)" in p[0] and "19.4 ( $\\pm$ 7.1)" in p[1])
    p = _read_pair("d1a211b2503b")
    checks["table_d1a211b2503b_p5"] = bool(p and all(s in p[0] for s in ("Section", "Item", "PRISMA-ScR Checklist Item")))
    p = _read_pair("c21128ceb5fa")
    try:
        dist_ok = bool(
            p
            and _extract_distance(p[0], 0) == "2.5m"
            and _extract_distance(p[0], 1) == "1.5m"
            and _extract_distance(p[1], 0) == "2.5m"
            and _extract_distance(p[1], 1) == "1.5m"
        )
    except ValueError:
        dist_ok = False
    checks["gold_c21128ceb5fa_distances"] = dist_ok
    p = _read_pair("16501a6a6f77")
    checks["gold_16501a6a6f77_locke"] = bool(p and "Locke, K. 1996" in p[0] and "Locke, K. 1996" in p[1])
    checks["gold_16501a6a6f77_eds_count"] = p[0].count("(eds.)") if p else None
    return checks


def _load_arm_runs(arm_dir: Path, is_rc2_archive: bool = False) -> dict[str, Path]:
    if is_rc2_archive:
        return {p.name: p / "rc1" for p in sorted(arm_dir.iterdir()) if (p / "rc1" / "middle.json").is_file()}
    runs_dir = arm_dir / "results" / "g18" / "runs"
    if not runs_dir.is_dir():
        return {}
    return {p.name: p for p in sorted(runs_dir.iterdir()) if (p / "middle.json").is_file()}


def _analyze(run_root: Path, repo_root: Path) -> int:
    arch = repo_root / "benchmark" / "archive"
    lock_path = arch / "g18-standard-v2" / "lock.json"
    std_path = arch / "g18-standard-v2" / "standard.jsonl"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_std_sha = _sha256_file(std_path)
    if lock.get("standard_sha256") != EXPECTED_G18_STANDARD_SHA256 or actual_std_sha != EXPECTED_G18_STANDARD_SHA256:
        raise RuntimeError(
            f"G18 standard v2 lock verification failed: lock={lock.get('standard_sha256')}, file={actual_std_sha}"
        )

    standards = [json.loads(line) for line in std_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rc2_scores = {
        int(row["case"]): row
        for row in (
            json.loads(line)
            for line in (arch / "rc2-g18-01" / "g18_scores.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    arm_names = _discover_arms(run_root)
    if not arm_names:
        raise RuntimeError(f"No completed arms with results/g18/g18_run_summary.json found under {run_root}")
    arm_dirs: dict[str, Path] = {name: run_root / name for name in arm_names}
    arm_runs: dict[str, dict[str, Path]] = {"rc2_1": _load_arm_runs(arch / "rc2-g18-01" / "runs", is_rc2_archive=True)}
    for name in arm_names:
        arm_runs[name] = _load_arm_runs(arm_dirs[name])

    all_sha12 = sorted(arm_runs["rc2_1"].keys())
    per_arm_stats: dict[str, Any] = {}
    for name in arm_names:
        ad = arm_dirs[name]
        g18_sum_path = ad / "results" / "g18" / "g18_run_summary.json"
        orch_sum_path = ad / "results" / "summary.json"
        ledger_path = ad / "cu_ledger.json"
        g18_sum = json.loads(g18_sum_path.read_text(encoding="utf-8")) if g18_sum_path.is_file() else None
        orch_sum = json.loads(orch_sum_path.read_text(encoding="utf-8")) if orch_sum_path.is_file() else None
        ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else None

        smi_vals: list[float] = []
        if g18_sum:
            for job in g18_sum.get("jobs", []):
                val = job.get("nvidia_smi_mem_used_mb")
                if isinstance(val, (int, float)):
                    smi_vals.append(float(val))

        cu_economics: dict[str, Any] | None = None
        if ledger and g18_sum:
            delta = ledger.get("measured_cu_delta")
            rate = (ledger.get("usage_after_new") or {}).get("usage_rate_cu_per_hr")
            pages = int(g18_sum.get("total_pages") or 0)
            jobs_ok = int(g18_sum.get("jobs_completed") or 0)
            parse_s = float(g18_sum.get("total_parse_seconds") or 0.0)
            steady_cu = (float(rate) * parse_s / 3600.0) if isinstance(rate, (int, float)) else None
            cu_economics = {
                "balance_before_cu": (ledger.get("usage_before") or {}).get("balance_cu"),
                "balance_after_cu": (ledger.get("usage_after_stop") or {}).get("balance_cu"),
                "measured_cu_delta": delta,
                "live_rate_cu_per_hr": rate,
                "elapsed_session_seconds": ledger.get("elapsed_session_seconds"),
                "steady_state_est_cu": round(steady_cu, 4) if steady_cu is not None else None,
                "cu_per_pdf": round(float(delta) / jobs_ok, 4) if isinstance(delta, (int, float)) and jobs_ok else None,
                "cu_per_100_pages": (
                    round(float(delta) * 100.0 / pages, 4) if isinstance(delta, (int, float)) and pages else None
                ),
                "usd_equiv_at_10c_per_cu": round(float(delta) * 0.10, 4) if isinstance(delta, (int, float)) else None,
            }

        per_arm_stats[name] = {
            "setup_seconds": orch_sum.get("setup_seconds") if orch_sum else None,
            "total_session_seconds": ledger.get("elapsed_session_seconds") if ledger else None,
            "orchestrator_total_seconds": orch_sum.get("total_seconds") if orch_sum else None,
            "g18_run_summary": {k: v for k, v in g18_sum.items() if k != "jobs"} if g18_sum else None,
            "nvidia_smi_mem_used_mb_max": max(smi_vals) if smi_vals else None,
            "cu_economics": cu_economics,
            "table_and_gold_checks": _check_tables_and_gold(ad / "results" / "g18" / "runs"),
        }

    # Per-PDF speedup matrix vs local_760m
    job_timings: dict[str, dict[str, float]] = {}
    for name in arm_names:
        g18_sum_path = arm_dirs[name] / "results" / "g18" / "g18_run_summary.json"
        if g18_sum_path.is_file():
            data = json.loads(g18_sum_path.read_text(encoding="utf-8"))
            job_timings[name] = {
                str(j["sha12"]): float(j["elapsed_s"]) for j in data.get("jobs", []) if j.get("status") == "ok"
            }

    speedups_vs_local: dict[str, Any] = {}
    local_t = job_timings.get("local_760m", {})
    for name in arm_names:
        if name == "local_760m":
            continue
        arm_t = job_timings.get(name, {})
        ratios = [local_t[s] / arm_t[s] for s in all_sha12 if s in local_t and s in arm_t and arm_t[s] > 0]
        if ratios:
            speedups_vs_local[name] = {
                "docs_compared": len(ratios),
                "median_doc_speedup": round(statistics.median(ratios), 2),
                "min_doc_speedup": round(min(ratios), 2),
                "max_doc_speedup": round(max(ratios), 2),
                "total_parse_speedup": round(
                    sum(local_t[s] for s in all_sha12 if s in local_t and s in arm_t)
                    / sum(arm_t[s] for s in all_sha12 if s in local_t and s in arm_t),
                    2,
                ),
            }

    # Evaluate all 50 G18 v2 target pages against frozen rc2_1
    score_rows: list[dict[str, Any]] = []
    divergent_cases: list[dict[str, Any]] = []
    arm_target_match_counts: dict[str, dict[str, int]] = {
        name: {"matched_rc2_1_page": 0, "diverged_from_rc2_1_page": 0, "missing": 0} for name in arm_names
    }

    for item in standards:
        case_no = int(item["case"])
        sha12 = str(item["sha256"])[:12]
        page_idx = int(item["page"]) - 1
        rc2_row = rc2_scores[case_no]
        rc2_dir = arm_runs["rc2_1"][sha12]
        rc2_mid = json.loads((rc2_dir / "middle.json").read_text(encoding="utf-8"))
        rc2_assets = json.loads((rc2_dir / "assets.json").read_text(encoding="utf-8"))
        rc2_page = _page_by_idx(rc2_mid, page_idx)
        rc2_page_norm = _strip_asset_paths(rc2_page)
        rc2_page_assets = _page_asset_digests(rc2_assets, page_idx)

        row: dict[str, Any] = {
            "case": case_no,
            "stable_id": item["stable_id"],
            "sha12": sha12,
            "page": int(item["page"]),
            "category": item["category"],
            "reference": item["reference"],
            "rc2_1_status": rc2_row["rc2_1"]["status_default"],
            "arms": {},
        }
        any_diverged = False
        div_entry: dict[str, Any] = {
            "case": case_no,
            "stable_id": item["stable_id"],
            "sha12": sha12,
            "page": int(item["page"]),
            "category": item["category"],
            "question": item["question"],
            "scope": item["scope"],
            "reference": item["reference"],
            "rc2_1_status": rc2_row["rc2_1"]["status_default"],
            "rc2_1_observed": rc2_row["rc2_1"]["observed"],
            "rc2_1_page_preview": _page_text_preview(rc2_page),
            "arms": {},
        }

        for name in arm_names:
            run_dir = arm_runs[name].get(sha12)
            if run_dir is None:
                arm_target_match_counts[name]["missing"] += 1
                row["arms"][name] = {"status": "missing"}
                div_entry["arms"][name] = {"status": "missing"}
                any_diverged = True
                continue
            mid = json.loads((run_dir / "middle.json").read_text(encoding="utf-8"))
            assets = json.loads((run_dir / "assets.json").read_text(encoding="utf-8"))
            page_dict = _page_by_idx(mid, page_idx)
            page_eq = _strip_asset_paths(page_dict) == rc2_page_norm
            assets_eq = _page_asset_digests(assets, page_idx) == rc2_page_assets
            matched = page_eq and assets_eq
            ref_str = str(item.get("reference") or "").strip()
            page_flat = _page_text_preview(page_dict, limit=100_000)
            ref_present = (ref_str in page_flat) if ref_str else None
            if matched:
                arm_target_match_counts[name]["matched_rc2_1_page"] += 1
            else:
                arm_target_match_counts[name]["diverged_from_rc2_1_page"] += 1
                any_diverged = True
            row["arms"][name] = {
                "matches_rc2_1_target_page": matched,
                "page_dict_eq": page_eq,
                "target_assets_eq": assets_eq,
                "reference_substring_present": ref_present,
            }
            if not matched:
                div_entry["arms"][name] = {
                    "matches_rc2_1_target_page": False,
                    "page_dict_eq": page_eq,
                    "target_assets_eq": assets_eq,
                    "reference_substring_present": ref_present,
                    "page_preview": _page_text_preview(page_dict),
                }
            else:
                div_entry["arms"][name] = {"matches_rc2_1_target_page": True}

        score_rows.append(row)
        if any_diverged:
            divergent_cases.append(div_entry)

    # Pairwise 27-PDF byte-identity & similarity matrix
    all_arms = ("rc2_1", *arm_names)
    pairwise: dict[str, Any] = {}
    for i, a_name in enumerate(all_arms):
        for b_name in all_arms[i + 1 :]:
            exact_counts = dict.fromkeys(HASH_KEYS, 0)
            compared = 0
            sims: list[float] = []
            for sha12 in all_sha12:
                da = arm_runs[a_name].get(sha12)
                db = arm_runs[b_name].get(sha12)
                if da is None or db is None:
                    continue
                compared += 1
                for k in HASH_KEYS:
                    if (da / k).is_file() and (db / k).is_file() and (da / k).read_bytes() == (db / k).read_bytes():
                        exact_counts[k] += 1
                if (da / "default.md").is_file() and (db / "default.md").is_file():
                    ta = (da / "default.md").read_text(encoding="utf-8")
                    tb = (db / "default.md").read_text(encoding="utf-8")
                    if ta == tb:
                        sims.append(1.0)
                    else:
                        sims.append(difflib.SequenceMatcher(None, ta.splitlines(), tb.splitlines()).ratio())
            pairwise[f"{a_name}__vs__{b_name}"] = {
                "docs_compared": compared,
                "byte_identical_counts": exact_counts,
                "default_md_mean_ratio": round(statistics.mean(sims), 6) if sims else None,
                "default_md_min_ratio": round(min(sims), 6) if sims else None,
            }

    analysis_dir = run_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_payload: dict[str, Any] = {
        "g18_standard_sha256": actual_std_sha,
        "arms": per_arm_stats,
        "speedups_vs_local_760m": speedups_vs_local,
        "g18_target_page_match_vs_rc2_1": arm_target_match_counts,
        "divergent_case_count": len(divergent_cases),
        "divergent_case_numbers": [d["case"] for d in divergent_cases],
        "pairwise_27pdf": pairwise,
    }
    _write_json(analysis_dir / "g18_3way_summary.json", summary_payload)
    _write_json(analysis_dir / "divergent_g18_cases.json", divergent_cases)
    (analysis_dir / "g18_3way_scores.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in score_rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "g18_target_page_match_vs_rc2_1": arm_target_match_counts,
        "divergent_case_numbers": summary_payload["divergent_case_numbers"],
        "speedups_vs_local_760m": speedups_vs_local,
    }, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    loc = sub.add_parser("run-local")
    loc.add_argument("--out-dir", type=Path, required=True)

    ana = sub.add_parser("analyze")
    ana.add_argument("--run-root", type=Path, default=Path("benchmark/runs/g18-3way-prod01"))

    args = parser.parse_args(argv)
    repo_root = Path(".").resolve()
    dv_src = (repo_root.parent / "DocVortex" / "src").resolve()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if args.cmd == "run-local":
        return _run_local(args.out_dir, repo_root, dv_src)
    return _analyze(args.run_root.resolve(), repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
