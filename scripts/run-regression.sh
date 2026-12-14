#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

VENV_DIR="$REPO_ROOT/.venv"
OUT_DIR="$REPO_ROOT/experiment/runs"
RUN_ID="$(date -u +%Y%m%d-%H%M%S)"
CASES=()
LIST_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: run-regression.sh [options]

Replay selected MinerU regression cases and save logs + run.json provenance
under a new run ID without overwriting existing baselines.

Options:
  --case <id>        Regression case to run (repeatable; default: semantic-unit)
                     Supported: semantic-unit, doclib-cache, reimagining-cli,
                     paperorchestrator-check, layout-verify, all
  --run-id <id>      Run directory name under --out-dir (default: UTC YYYYMMDD-HHMMSS)
  --venv <path>      Virtual environment to run cases with (default: .venv)
  --out-dir <dir>    Parent directory for run outputs (default: experiment/runs)
  --list             List supported regression cases and exit
  --dry-run          Print planned commands without executing or creating run files
  -h, --help         Show this help message
EOF
}

native_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}

abs_path() {
  case "$1" in
    /*|[A-Za-z]:/*|[A-Za-z]:\\*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
  esac
}

list_cases() {
  cat <<'EOF'
Supported regression cases:
  semantic-unit            Focused PDF layout, caption, page-note, Content List, and DocVortex protocol tests
  doclib-cache             Doclib cache semantics, legacy schema adapter, and Gradio conversion tests
  reimagining-cli          Replays experiment/review/verify_final.py (requires local withheld Reimagining PDF)
  paperorchestrator-check  Replays experiment/paperorchestrator/check.py (requires local withheld PaperOrchestrator PDF)
  layout-verify            Replays experiment/layout-experiment-1211-161544/patched/verify.py (requires local withheld PDFs)
  all                      Expands to reproducible repo cases: semantic-unit, doclib-cache
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --case)
      [ "$#" -ge 2 ] || { echo "Missing value for --case" >&2; exit 2; }
      CASES+=("$2")
      shift 2
      ;;
    --run-id)
      [ "$#" -ge 2 ] || { echo "Missing value for --run-id" >&2; exit 2; }
      RUN_ID="$2"
      shift 2
      ;;
    --venv)
      [ "$#" -ge 2 ] || { echo "Missing value for --venv" >&2; exit 2; }
      VENV_DIR="$(abs_path "$2")"
      shift 2
      ;;
    --out-dir)
      [ "$#" -ge 2 ] || { echo "Missing value for --out-dir" >&2; exit 2; }
      OUT_DIR="$(abs_path "$2")"
      shift 2
      ;;
    --list)
      LIST_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$LIST_ONLY" -eq 1 ]; then
  list_cases
  exit 0
fi

if [ "${#CASES[@]}" -eq 0 ]; then
  CASES=("semantic-unit")
fi

EXPANDED_CASES=()
for c in "${CASES[@]}"; do
  case "$c" in
    all)
      EXPANDED_CASES+=("semantic-unit" "doclib-cache")
      ;;
    semantic-unit|doclib-cache|reimagining-cli|paperorchestrator-check|layout-verify)
      EXPANDED_CASES+=("$c")
      ;;
    *)
      echo "ERROR: Unknown regression case '$c'" >&2
      list_cases >&2
      exit 2
      ;;
  esac
done

if [[ $(printf '%s\n' "${EXPANDED_CASES[@]}" | sort -u | wc -l) -ne ${#EXPANDED_CASES[@]} ]]; then
  echo "ERROR: duplicate regression case" >&2
  exit 2
fi
if [ "${#EXPANDED_CASES[@]}" -eq 0 ]; then
  echo "ERROR: Zero regression cases selected." >&2
  exit 1
fi

if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
  VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
elif [ -x "$VENV_DIR/bin/python" ]; then
  VENV_PYTHON="$VENV_DIR/bin/python"
else
  echo "ERROR: Python interpreter not found in venv: $VENV_DIR" >&2
  exit 1
fi

[[ "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo "Invalid run ID" >&2; exit 2; }
RUN_DIR="$OUT_DIR/$RUN_ID"
if [ -e "$RUN_DIR" ]; then
  echo "ERROR: Refusing to overwrite existing run directory: $RUN_DIR" >&2
  exit 1
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "Dry run: would write $RUN_DIR/run.json and run cases: ${EXPANDED_CASES[*]}"
  exit 0
fi

mkdir -p "$OUT_DIR"
mkdir "$RUN_DIR"
export PYTHONOPTIMIZE=0
REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"
RUN_DIR_NAT="$(native_path "$RUN_DIR")"
VENV_PYTHON_NAT="$(native_path "$VENV_PYTHON")"

MINERU_COMMIT="$(git -C "$REPO_ROOT_NAT" rev-parse HEAD)"
MINERU_BRANCH="$(git -C "$REPO_ROOT_NAT" branch --show-current || echo DETACHED)"
MINERU_DIRTY=0
PATCH_FILE=""
if [ -n "$(git -C "$REPO_ROOT_NAT" status --porcelain)" ]; then
  MINERU_DIRTY=1
  PATCH_FILE="mineru.patch"
  git -C "$REPO_ROOT_NAT" diff --binary HEAD > "$RUN_DIR/mineru.patch"
  git -C "$REPO_ROOT_NAT" ls-files --others --exclude-standard > "$RUN_DIR/untracked.txt"
fi

SIBLING_DOCVORTEX="$(cd -- "$REPO_ROOT/.." && pwd -P)/DocVortex"
SIBLING_DOCVORTEX_NAT="$(native_path "$SIBLING_DOCVORTEX")"
DOCVORTEX_COMMIT=""
if [ -d "$SIBLING_DOCVORTEX/.git" ] || [ -f "$SIBLING_DOCVORTEX/.git" ]; then
  DOCVORTEX_COMMIT="$(git -C "$SIBLING_DOCVORTEX_NAT" rev-parse HEAD || true)"
fi

STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
CASES_JSON_TMP="$RUN_DIR_NAT/.cases.jsonl"
: > "$RUN_DIR/.cases.jsonl"

EXECUTED=0
FAILED=0

record_case() {
  local case_id="$1" status="$2" rc="$3" cmd="$4" log_rel="$5" pdf_glob="$6" notes="$7"
  "$VENV_PYTHON" - "$CASES_JSON_TMP" "$REPO_ROOT_NAT" "$case_id" "$status" "$rc" "$cmd" "$log_rel" "$pdf_glob" "$notes" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

out_file = Path(sys.argv[1])
repo_root = Path(sys.argv[2])
case_id, status, rc, cmd, log_rel, pdf_glob, notes = sys.argv[3:]

pdfs = []
if pdf_glob:
    for pattern in pdf_glob.split("|"):
        for match in sorted(repo_root.glob(pattern)):
            if match.is_file():
                pdfs.append({
                    "path": match.relative_to(repo_root).as_posix(),
                    "sha256": hashlib.sha256(match.read_bytes()).hexdigest(),
                })

entry = {
    "id": case_id,
    "status": status,
    "exit_code": int(rc),
    "command": cmd,
    "log_file": log_rel,
    "input_pdfs": pdfs,
    "notes": notes,
}
with out_file.open("a", encoding="utf-8", newline="\n") as fh:
    fh.write(json.dumps(entry) + "\n")
PY
}

run_case() {
  local case_id="$1"
  local log_rel="${case_id}.log"
  local log_abs="$RUN_DIR/$log_rel"
  local rc=0
  local cmd_str=""
  local pdf_glob=""
  local notes=""

  mkdir "$RUN_DIR/$case_id"
  export MINERU_CASE_OUTPUT="$RUN_DIR_NAT/$case_id"
  case "$case_id" in
    semantic-unit)
      cmd_str="pytest -o addopts='' --strict-markers -q tests/unittest/test_docvortex_protocol.py tests/unittest/test_docvortex_routing.py tests/unittest/test_pdf_adjacent_captions.py tests/unittest/test_pdf_page_note_types.py tests/unittest/test_pdf_inline_vlm_window.py tests/unittest/test_content_list_render.py tests/unittest/test_content_list_v2_render.py"
      (
        cd "$REPO_ROOT"
        "$VENV_PYTHON" -m pytest -o addopts='' --strict-markers -q \
          tests/unittest/test_docvortex_protocol.py \
          tests/unittest/test_docvortex_routing.py \
          tests/unittest/test_pdf_adjacent_captions.py \
          tests/unittest/test_pdf_page_note_types.py \
          tests/unittest/test_pdf_inline_vlm_window.py \
          tests/unittest/test_content_list_render.py \
          tests/unittest/test_content_list_v2_render.py
      ) > "$log_abs" 2>&1 || rc=$?
      EXECUTED=$((EXECUTED + 1))
      ;;
    doclib-cache)
      cmd_str="pytest -o addopts='' --strict-markers -q tests/unittest/test_doclib_cache_semantics.py tests/unittest/test_doclib_legacy_schema_adapter.py tests/unittest/test_kit_gradio_conversion.py"
      (
        cd "$REPO_ROOT"
        "$VENV_PYTHON" -m pytest -o addopts='' --strict-markers -q \
          tests/unittest/test_doclib_cache_semantics.py \
          tests/unittest/test_doclib_legacy_schema_adapter.py \
          tests/unittest/test_kit_gradio_conversion.py
      ) > "$log_abs" 2>&1 || rc=$?
      EXECUTED=$((EXECUTED + 1))
      ;;
    reimagining-cli)
      pdf_glob="Reimagining research*.pdf"
      if ! compgen -G "$REPO_ROOT/Reimagining research*.pdf" >/dev/null; then
        rc=1
        notes="Missing required local withheld input PDF matching Reimagining research*.pdf"
        printf '%s\n' "$notes" > "$log_abs"
      else
        cmd_str="python -X utf8 experiment/review/verify_final.py"
        (cd "$REPO_ROOT" && "$VENV_PYTHON" -X utf8 experiment/review/verify_final.py) > "$log_abs" 2>&1 || rc=$?
        EXECUTED=$((EXECUTED + 1))
      fi
      ;;
    paperorchestrator-check)
      pdf_glob="PaperOrchestrator*.pdf"
      if ! compgen -G "$REPO_ROOT/PaperOrchestrator*.pdf" >/dev/null; then
        rc=1
        notes="Missing required local withheld input PDF matching PaperOrchestrator*.pdf"
        printf '%s\n' "$notes" > "$log_abs"
      else
        cmd_str="python -X utf8 experiment/paperorchestrator/check.py cli"
        (cd "$REPO_ROOT" && "$VENV_PYTHON" -X utf8 experiment/paperorchestrator/check.py cli) > "$log_abs" 2>&1 || rc=$?
        EXECUTED=$((EXECUTED + 1))
      fi
      ;;
    layout-verify)
      pdf_glob="Relief pictorial*.pdf|*Firm Resources*.pdf"
      if ! compgen -G "$REPO_ROOT/Relief pictorial*.pdf" >/dev/null || ! compgen -G "$REPO_ROOT/*Firm Resources*.pdf" >/dev/null; then
        rc=1
        notes="Missing required local withheld input PDFs (Relief pictorial*.pdf / *Firm Resources*.pdf)"
        printf '%s\n' "$notes" > "$log_abs"
      else
        cmd_str="python -X utf8 experiment/layout-experiment-1211-161544/patched/verify.py"
        (cd "$REPO_ROOT" && "$VENV_PYTHON" -X utf8 experiment/layout-experiment-1211-161544/patched/verify.py) > "$log_abs" 2>&1 || rc=$?
        EXECUTED=$((EXECUTED + 1))
      fi
      ;;
  esac

  if [ "$rc" -eq 0 ]; then
    record_case "$case_id" "passed" "$rc" "$cmd_str" "$log_rel" "$pdf_glob" "$notes"
    echo "PASS [$case_id] -> $log_abs"
  else
    FAILED=$((FAILED + 1))
    record_case "$case_id" "failed" "$rc" "$cmd_str" "$log_rel" "$pdf_glob" "$notes"
    echo "FAIL [$case_id] (exit $rc) -> $log_abs" >&2
  fi
}

for c in "${EXPANDED_CASES[@]}"; do
  run_case "$c"
done

FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

"$VENV_PYTHON" - "$REPO_ROOT_NAT" "$RUN_DIR_NAT" "$RUN_ID" "$STARTED_AT" "$FINISHED_AT" \
  "$MINERU_COMMIT" "$MINERU_BRANCH" "$MINERU_DIRTY" "$PATCH_FILE" "$DOCVORTEX_COMMIT" \
  "$VENV_PYTHON_NAT" "$EXECUTED" "$FAILED" "${EXPANDED_CASES[@]}" <<'PY'
import importlib.metadata as meta
import json
import platform
import sys
import tomllib
from pathlib import Path

repo_root = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
run_id = sys.argv[3]
started_at = sys.argv[4]
finished_at = sys.argv[5]
mineru_commit = sys.argv[6]
mineru_branch = sys.argv[7]
mineru_dirty = sys.argv[8] == "1"
patch_file = sys.argv[9]
docvortex_commit = sys.argv[10]
venv_python = sys.argv[11]
executed = int(sys.argv[12])
failed = int(sys.argv[13])
requested = sys.argv[14:]

cases_jsonl = run_dir / ".cases.jsonl"
cases = [json.loads(line) for line in cases_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
cases_jsonl.unlink()

installed_dv = meta.version("docvortex")
sys.path.insert(0, str(repo_root))
from scripts.ci.install_docvortex_from_manifest import detect_platform_key

dv = tomllib.loads((repo_root / "downstream/compatibility.toml").read_text(encoding="utf-8"))["docvortex"]
platform_key = detect_platform_key()
wheel = dv.get("wheels", {}).get(platform_key, {})
origin = json.loads(meta.distribution("docvortex").read_text("direct_url.json") or "{}")
wheel_sha256 = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
expected = wheel.get("sha256")
if installed_dv != dv["version"] or (wheel_sha256 and expected and wheel_sha256 != expected):
    raise SystemExit("Installed DocVortex differs from the pinned release")

outcome = "passed" if (failed == 0 and executed > 0) else "failed"
payload = {
    "schema_version": 2,
    "run_id": run_id,
    "started_at_utc": started_at,
    "finished_at_utc": finished_at,
    "outcome": outcome,
    "mineru": {
        "commit": mineru_commit,
        "branch": mineru_branch,
        "dirty": mineru_dirty,
        "patch_file": patch_file,
    },
    "docvortex": {
        "sibling_commit": docvortex_commit,
        "installed_version": installed_dv,
        "platform_key": platform_key,
        "pinned_release_commit": dv["commit"],
        "expected_wheel_sha256": expected,
        "wheel_sha256": wheel_sha256,
    },
    "environment": {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": venv_python,
        "device": None,
    },
    "cases_requested": requested,
    "cases_executed": executed,
    "cases_passed": sum(1 for c in cases if c["status"] == "passed"),
    "cases_failed": failed,
    "cases": cases,
}
(run_dir / "run.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Wrote run metadata: {run_dir / 'run.json'}")
PY

if [ "$EXECUTED" -eq 0 ] || [ "$FAILED" -ne 0 ]; then
  echo "Regression run failed: executed=$EXECUTED failed=$FAILED" >&2
  exit 1
fi
echo "Regression run passed: $RUN_DIR"
