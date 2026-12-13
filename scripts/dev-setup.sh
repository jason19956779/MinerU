#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

VENV_DIR="$REPO_ROOT/.venv"
DOCVORTEX_DIR="$(cd -- "$REPO_ROOT/.." && pwd -P)/DocVortex"
WHEEL_ARG=""
FROM_MANIFEST=0
EXTRAS="dev,test"
PYTHON_SPEC=""
EDITABLE_DOCVORTEX=0
RECREATE=0

usage() {
  cat <<'EOF'
Usage: dev-setup.sh [options]

Create/configure a uv virtual environment for MinerU + DocVortex development,
install both projects in one command, and verify imports and dependency health.

Options:
  --venv <path>            Virtual environment directory (default: .venv)
  --docvortex <path>       Path to sibling DocVortex checkout (default: ../DocVortex)
  --wheel <path>           Install a specific DocVortex .whl instead of editable sibling
  --from-manifest          Install the verified DocVortex wheel from downstream/compatibility.toml
  --extras <list>          MinerU extras to install (default: dev,test)
  --python <spec>          Python version/interpreter for uv venv
  --editable-docvortex     Force editable install of sibling DocVortex (requires Rust toolchain)
  --recreate               Recreate the virtual environment if it already exists
  -h, --help               Show this help message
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

while [ "$#" -gt 0 ]; do
  case "$1" in
    --venv)
      [ "$#" -ge 2 ] || { echo "Missing value for --venv" >&2; exit 2; }
      VENV_DIR="$(abs_path "$2")"
      shift 2
      ;;
    --docvortex)
      [ "$#" -ge 2 ] || { echo "Missing value for --docvortex" >&2; exit 2; }
      DOCVORTEX_DIR="$(abs_path "$2")"
      shift 2
      ;;
    --wheel)
      [ "$#" -ge 2 ] || { echo "Missing value for --wheel" >&2; exit 2; }
      WHEEL_ARG="$(abs_path "$2")"
      shift 2
      ;;
    --from-manifest)
      FROM_MANIFEST=1
      shift
      ;;
    --extras)
      [ "$#" -ge 2 ] || { echo "Missing value for --extras" >&2; exit 2; }
      EXTRAS="$2"
      shift 2
      ;;
    --python)
      [ "$#" -ge 2 ] || { echo "Missing value for --python" >&2; exit 2; }
      PYTHON_SPEC="$2"
      shift 2
      ;;
    --editable-docvortex)
      EDITABLE_DOCVORTEX=1
      shift
      ;;
    --recreate)
      RECREATE=1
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

command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found in PATH" >&2; exit 1; }

if [ -n "$WHEEL_ARG" ] && [ "$EDITABLE_DOCVORTEX" -eq 1 ]; then
  echo "ERROR: --wheel and --editable-docvortex are mutually exclusive." >&2
  exit 2
fi

VENV_DIR_NAT="$(native_path "$VENV_DIR")"
REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"

find_venv_python() {
  if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    printf '%s\n' "$VENV_DIR/Scripts/python.exe"
  elif [ -x "$VENV_DIR/bin/python" ]; then
    printf '%s\n' "$VENV_DIR/bin/python"
  else
    return 1
  fi
}

if [ "$RECREATE" -eq 1 ] || ! find_venv_python >/dev/null 2>&1; then
  VENV_ARGS=(venv)
  if [ "$RECREATE" -eq 1 ]; then
    VENV_ARGS+=(--clear)
  fi
  if [ -n "$PYTHON_SPEC" ]; then
    VENV_ARGS+=(--python "$PYTHON_SPEC")
  fi
  VENV_ARGS+=("$VENV_DIR_NAT")
  uv "${VENV_ARGS[@]}"
fi

VENV_PYTHON="$(find_venv_python)"
VENV_PYTHON_NAT="$(native_path "$VENV_PYTHON")"

MINERU_TARGET="$REPO_ROOT_NAT"
if [ -n "$EXTRAS" ]; then
  MINERU_TARGET="${REPO_ROOT_NAT}[${EXTRAS}]"
fi

if [ -n "$WHEEL_ARG" ]; then
  [ -f "$WHEEL_ARG" ] || { echo "ERROR: Wheel not found: $WHEEL_ARG" >&2; exit 1; }
  WHEEL_NAT="$(native_path "$WHEEL_ARG")"
  "$VENV_PYTHON" "$REPO_ROOT_NAT/scripts/ci/install_docvortex_from_manifest.py" \
    --verify-only \
    --manifest "$REPO_ROOT_NAT/downstream/compatibility.toml" \
    --pyproject "$REPO_ROOT_NAT/pyproject.toml" \
    --wheel "$WHEEL_NAT"
  uv pip install --python "$VENV_PYTHON_NAT" "$WHEEL_NAT" -e "$MINERU_TARGET"
elif [ "$FROM_MANIFEST" -eq 1 ]; then
  RESOLVED_WHEEL="$(
    "$VENV_PYTHON" - "$REPO_ROOT_NAT/downstream/compatibility.toml" "$REPO_ROOT_NAT/pyproject.toml" <<'PY'
import sys
import tempfile
import tomllib
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[2]).resolve().parent / "scripts/ci"))
from install_docvortex_from_manifest import detect_platform_key, resolve_custom_wheel, validate_manifest_agreement

manifest_path = Path(sys.argv[1])
pyproject_path = Path(sys.argv[2])
manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
pinned, expected_ver, _ = validate_manifest_agreement(manifest, pyproject)
plat = detect_platform_key()
with tempfile.TemporaryDirectory() as tmp:
    wheel_path, sha = resolve_custom_wheel(
        manifest=manifest,
        repo_root=pyproject_path.parent,
        platform_key=plat,
        explicit_wheel=None,
        require_custom=True,
        pinned=pinned,
        expected_version=expected_ver,
        temp_dir=Path(tmp),
    )
    assert wheel_path is not None
    # Note: URL downloads into TemporaryDirectory are handled via install_docvortex_from_manifest.py directly.
    if str(wheel_path).startswith(tmp):
        raise SystemExit("URL_DOWNLOAD_REQUIRED")
    print(wheel_path)
PY
  )" || STATUS=$?
  if [ "${STATUS:-0}" -ne 0 ]; then
    "$VENV_PYTHON" "$REPO_ROOT_NAT/scripts/ci/install_docvortex_from_manifest.py" \
      --installer uv \
      --python "$VENV_PYTHON_NAT" \
      --manifest "$REPO_ROOT_NAT/downstream/compatibility.toml" \
      --pyproject "$REPO_ROOT_NAT/pyproject.toml" \
      --require-custom \
      --target "$MINERU_TARGET"
  else
    uv pip install --python "$VENV_PYTHON_NAT" "$(native_path "$RESOLVED_WHEEL")" -e "$MINERU_TARGET"
  fi
else
  if [ ! -d "$DOCVORTEX_DIR" ] || [ ! -f "$DOCVORTEX_DIR/pyproject.toml" ]; then
    echo "ERROR: Sibling DocVortex checkout not found at $DOCVORTEX_DIR. Pass --docvortex <path>, --wheel <path>, or --from-manifest." >&2
    exit 1
  fi
  if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
    echo "ERROR: rustc/cargo not found in PATH, so editable DocVortex install from $DOCVORTEX_DIR cannot build the native extension." >&2
    echo "Pass --wheel <path> (e.g. experiment/review/docvortex-0.8.6+mineru.8-cp311-abi3-win_amd64.whl) or --from-manifest." >&2
    exit 1
  fi
  DOCVORTEX_NAT="$(native_path "$DOCVORTEX_DIR")"
  uv pip install --python "$VENV_PYTHON_NAT" -e "$DOCVORTEX_NAT" -e "$MINERU_TARGET"
fi

uv pip check --python "$VENV_PYTHON_NAT"

"$VENV_PYTHON" -I - "$VENV_DIR_NAT" <<'PY'
import importlib.metadata as meta
import sys
from pathlib import Path

import docvortex
import docvortex._native
import mineru

venv_dir = Path(sys.argv[1]).resolve()
print(f"python         : {sys.executable}")
print(f"mineru         : {meta.version('mineru')} ({Path(mineru.__file__).resolve()})")
print(f"docvortex      : {meta.version('docvortex')} ({Path(docvortex.__file__).resolve()})")
print(f"docvortex._native : {Path(docvortex._native.__file__).resolve()}")
if not Path(docvortex.__file__).resolve().is_relative_to(venv_dir) and "DocVortex" not in str(Path(docvortex.__file__).resolve()):
    raise SystemExit("Unexpected docvortex import location")
PY

echo "dev-setup complete: $VENV_DIR"
