#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

VENV_DIR="$REPO_ROOT/.venv"
WHEEL_ARG=""
SKIP_INSTALL_CHECK=0
SKIP_NEGATIVE_CHECK=0

usage() {
  cat <<'EOF'
Usage: verify-integration.sh [options]

Verify the installed MinerU + DocVortex pair, run focused protocol/rendering/
cache/PDF unit tests, smoke-test CLI commands, and verify isolated wheel
installation and missing-wheel rejection.

Options:
  --venv <path>            Existing virtual environment to verify (default: .venv)
  --wheel <path>           DocVortex .whl for isolated package-install verification
  --skip-install-check     Skip building/installing MinerU wheel in a fresh isolated venv
  --skip-negative-check    Skip negative missing/corrupt custom wheel verification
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
    --wheel)
      [ "$#" -ge 2 ] || { echo "Missing value for --wheel" >&2; exit 2; }
      WHEEL_ARG="$(abs_path "$2")"
      shift 2
      ;;
    --skip-install-check)
      SKIP_INSTALL_CHECK=1
      shift
      ;;
    --skip-negative-check)
      SKIP_NEGATIVE_CHECK=1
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

if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
  VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
  VENV_BIN="$VENV_DIR/Scripts"
elif [ -x "$VENV_DIR/bin/python" ]; then
  VENV_PYTHON="$VENV_DIR/bin/python"
  VENV_BIN="$VENV_DIR/bin"
else
  echo "ERROR: Python interpreter not found in venv: $VENV_DIR" >&2
  exit 1
fi

REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"
VENV_PYTHON_NAT="$(native_path "$VENV_PYTHON")"
MANIFEST_NAT="$REPO_ROOT_NAT/downstream/compatibility.toml"
PYPROJECT_NAT="$REPO_ROOT_NAT/pyproject.toml"
INSTALLER_NAT="$REPO_ROOT_NAT/scripts/ci/install_docvortex_from_manifest.py"

echo "=== [1/5] Verify installed pair, native extension, and manifest ==="
uv pip check --python "$VENV_PYTHON_NAT"
"$VENV_PYTHON" "$INSTALLER_NAT" --verify-only --manifest "$MANIFEST_NAT" --pyproject "$PYPROJECT_NAT" \
  ${WHEEL_ARG:+--wheel "$(native_path "$WHEEL_ARG")"}
"$VENV_PYTHON" -I - "$MANIFEST_NAT" <<'PY'
import importlib.metadata as meta
import sys
import tomllib
from pathlib import Path

import docvortex
import docvortex._native
from mineru.parser import MinerUApiParser, MinerUParser, parse, parse_async
from mineru.render import render
from mineru.types import MiddleJson

expected = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["docvortex"]["version"]
if meta.version("docvortex") != expected:
    raise SystemExit(f"Expected installed DocVortex {expected}")
print(f"Installed mineru={meta.version('mineru')} docvortex={meta.version('docvortex')}")
PY

echo "=== [2/5] Run focused MinerU protocol, PDF, rendering, and Doclib unit tests ==="
FOCUSED_TESTS=(
  "$REPO_ROOT_NAT/tests/unittest/test_docvortex_import_boundary.py"
  "$REPO_ROOT_NAT/tests/unittest/test_production_hybrid_backend.py"
  "$REPO_ROOT_NAT/tests/unittest/test_kit_gradio_archive.py"
  "$REPO_ROOT_NAT/tests/unittest/test_docvortex_protocol.py"
  "$REPO_ROOT_NAT/tests/unittest/test_docvortex_routing.py"
  "$REPO_ROOT_NAT/tests/unittest/test_pdf_adjacent_captions.py"
  "$REPO_ROOT_NAT/tests/unittest/test_pdf_page_note_types.py"
  "$REPO_ROOT_NAT/tests/unittest/test_pdf_inline_vlm_window.py"
  "$REPO_ROOT_NAT/tests/unittest/test_content_list_render.py"
  "$REPO_ROOT_NAT/tests/unittest/test_content_list_v2_render.py"
  "$REPO_ROOT_NAT/tests/unittest/test_doclib_cache_semantics.py"
  "$REPO_ROOT_NAT/tests/unittest/test_doclib_legacy_schema_adapter.py"
  "$REPO_ROOT_NAT/tests/unittest/test_kit_gradio_conversion.py"
)
(
  cd "$REPO_ROOT"
  "$VENV_PYTHON" -m pytest -o addopts='' --strict-markers -q "${FOCUSED_TESTS[@]}"
)

echo "=== [3/5] CLI smoke checks ==="
PATH="$VENV_BIN:$PATH" mineru version --json
PATH="$VENV_BIN:$PATH" mineru-kit --version

if [ "$SKIP_INSTALL_CHECK" -eq 0 ]; then
  echo "=== [4/5] Isolated MinerU + DocVortex wheel install verification ==="
  TMP_ISO="$(mktemp -d)"
  trap 'rm -rf -- "$TMP_ISO"' EXIT
  TMP_ISO_NAT="$(native_path "$TMP_ISO")"
  DIST_ISO_NAT="$TMP_ISO_NAT/dist"
  mkdir -p "$TMP_ISO/dist" "$TMP_ISO/work"

  (
    cd "$REPO_ROOT"
    uv build --wheel --out-dir "$DIST_ISO_NAT"
  )
  shopt -s nullglob
  BUILT_WHEELS=("$TMP_ISO"/dist/mineru-*.whl)
  shopt -u nullglob
  if [ "${#BUILT_WHEELS[@]}" -ne 1 ]; then
    echo "ERROR: Expected 1 built MinerU wheel in $TMP_ISO/dist, found ${#BUILT_WHEELS[@]}" >&2
    exit 1
  fi
  BUILT_WHEEL_NAT="$(native_path "${BUILT_WHEELS[0]}")"

  ISO_VENV="$TMP_ISO/venv"
  ISO_VENV_NAT="$(native_path "$ISO_VENV")"
  uv venv --python "$VENV_PYTHON_NAT" "$ISO_VENV_NAT"
  if [ -x "$ISO_VENV/Scripts/python.exe" ]; then
    ISO_PY="$ISO_VENV/Scripts/python.exe"
    ISO_BIN="$ISO_VENV/Scripts"
  else
    ISO_PY="$ISO_VENV/bin/python"
    ISO_BIN="$ISO_VENV/bin"
  fi
  ISO_PY_NAT="$(native_path "$ISO_PY")"

  (
    cd "$TMP_ISO/work"
    "$VENV_PYTHON" "$INSTALLER_NAT" \
      --installer uv \
      --python "$ISO_PY_NAT" \
      --manifest "$MANIFEST_NAT" \
      --pyproject "$PYPROJECT_NAT" \
      ${WHEEL_ARG:+--wheel "$(native_path "$WHEEL_ARG")"} \
      --target "$BUILT_WHEEL_NAT"
    uv pip check --python "$ISO_PY_NAT"
    "$ISO_PY" -I - "$ISO_VENV_NAT" <<'PY'
import importlib.metadata as meta
import sys
from pathlib import Path

import docvortex
import docvortex._native
import mineru
from mineru.parser import MinerUApiParser, MinerUParser, parse, parse_async
from mineru.render import render
from mineru.types import MiddleJson

venv_dir = Path(sys.argv[1]).resolve()
assert Path(docvortex.__file__).resolve().is_relative_to(venv_dir), docvortex.__file__
assert Path(mineru.__file__).resolve().is_relative_to(venv_dir), mineru.__file__
print(f"Isolated install OK: mineru={meta.version('mineru')} docvortex={meta.version('docvortex')}")
PY
    PATH="$ISO_BIN:$PATH" mineru version --json
    PATH="$ISO_BIN:$PATH" mineru-kit --version
  )
else
  echo "=== [4/5] Isolated install check: SKIPPED (--skip-install-check) ==="
fi

if [ "$SKIP_NEGATIVE_CHECK" -eq 0 ]; then
  echo "=== [5/5] Negative missing-wheel rejection check ==="
  TMP_NEG="$(mktemp -d)"
  TMP_NEG_NAT="$(native_path "$TMP_NEG")"
  cat > "$TMP_NEG/pyproject.toml" <<'TOML'
[project]
name = "mineru"
dependencies = ["docvortex==0.8.6+mineru.99"]
TOML
  cat > "$TMP_NEG/compatibility.toml" <<'TOML'
schema_version = 1
[docvortex]
pinned = true
version = "0.8.6+mineru.99"
pyproject_spec = "docvortex==0.8.6+mineru.99"
TOML
  if "$VENV_PYTHON" "$INSTALLER_NAT" --verify-only --manifest "$TMP_NEG_NAT/compatibility.toml" --pyproject "$TMP_NEG_NAT/pyproject.toml" >/dev/null 2>&1; then
    rm -rf -- "$TMP_NEG"
    echo "ERROR: Manifest installer unexpectedly succeeded when pinned custom wheel was missing!" >&2
    exit 1
  fi
  rm -rf -- "$TMP_NEG"
  echo "Negative missing-wheel check passed (failed cleanly as required)."
else
  echo "=== [5/5] Negative check: SKIPPED (--skip-negative-check) ==="
fi

echo "Hardware/model coverage: SKIPPED (GPU/NPU/VLM/OCR hardware suites not requested)."
echo "Integration verification PASSED."
