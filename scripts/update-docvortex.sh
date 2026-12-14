#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

VERSION=""
COMMIT=""
TAG=""
STATUS="release"
PIN_MODE=1
DRY_RUN=0
WHEELS=()
SHA_OVERRIDES=()

usage() {
  cat <<'EOF'
Usage: update-docvortex.sh [options]

Verify a DocVortex release/wheel set and update MinerU's pyproject.toml pin and
downstream/compatibility.toml manifest together for review.

Options:
  --version <ver>                  DocVortex version (required, e.g. 0.8.6+mineru.9)
  --commit <sha>                   Full DocVortex commit SHA (required)
  --tag <tag>                      DocVortex release tag (e.g. v0.8.6+mineru.9)
  --status <status>                Manifest status (default: release)
  --wheel <platform=path-or-url>   Platform wheel path or URL (repeatable)
  --sha256 <platform=hex>          Expected SHA-256 for <platform> (repeatable)
  --pin                            Set docvortex==<version> and pinned=true (default)
  --no-pin                         Keep ranged dependency and pinned=false
  --dry-run                        Verify and preview changes without editing files
  -h, --help                       Show this help message
EOF
}

native_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s\n' "$1"
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "Missing value for --version" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --commit)
      [ "$#" -ge 2 ] || { echo "Missing value for --commit" >&2; exit 2; }
      COMMIT="$2"
      shift 2
      ;;
    --tag)
      [ "$#" -ge 2 ] || { echo "Missing value for --tag" >&2; exit 2; }
      TAG="$2"
      shift 2
      ;;
    --status)
      [ "$#" -ge 2 ] || { echo "Missing value for --status" >&2; exit 2; }
      STATUS="$2"
      shift 2
      ;;
    --wheel)
      [ "$#" -ge 2 ] || { echo "Missing value for --wheel" >&2; exit 2; }
      WHEELS+=("$2")
      shift 2
      ;;
    --sha256)
      [ "$#" -ge 2 ] || { echo "Missing value for --sha256" >&2; exit 2; }
      SHA_OVERRIDES+=("$2")
      shift 2
      ;;
    --pin)
      PIN_MODE=1
      shift
      ;;
    --no-pin)
      PIN_MODE=0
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

[ -n "$VERSION" ] || { echo "ERROR: --version is required" >&2; usage >&2; exit 2; }
[ -n "$COMMIT" ] || { echo "ERROR: --commit is required" >&2; usage >&2; exit 2; }
[ "${#WHEELS[@]}" -gt 0 ] || { echo "ERROR: At least one --wheel <platform=path-or-url> is required" >&2; usage >&2; exit 2; }

PYTHON_BIN=""
for cand in "$REPO_ROOT/.venv/Scripts/python.exe" "$REPO_ROOT/.venv/bin/python" python3 python; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
    PYTHON_BIN="$cand"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.11+ not found" >&2
  exit 1
fi

WHEEL_ARGS=()
for item in "${WHEELS[@]}"; do
  plat="${item%%=*}"
  val="${item#*=}"
  if [ "$plat" = "$item" ] || [ -z "$plat" ] || [ -z "$val" ]; then
    echo "ERROR: Invalid --wheel syntax '$item' (expected platform=path-or-url)" >&2
    exit 2
  fi
  if [[ ! "$val" =~ ^https?:// ]] && [[ ! "$val" =~ ^file:// ]] && [ -e "$val" ]; then
    case "$val" in
      /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
      *) val="$PWD/$val" ;;
    esac
    val="$(native_path "$val")"
  fi
  WHEEL_ARGS+=(--wheel "${plat}=${val}")
done

SHA_ARGS=()
for item in "${SHA_OVERRIDES[@]}"; do
  SHA_ARGS+=(--sha256 "$item")
done

"$PYTHON_BIN" - "$(native_path "$REPO_ROOT")" "$VERSION" "$COMMIT" "$TAG" "$STATUS" "$PIN_MODE" "$DRY_RUN" "${WHEEL_ARGS[@]}" "${SHA_ARGS[@]}" <<'PY'
import argparse
import difflib
import hashlib
import json
import subprocess
import re
import sys
import tempfile
import tomllib
import urllib.request
from email.parser import Parser
from pathlib import Path
from zipfile import ZipFile

SUPPORTED_PLATFORMS = {
    "win_amd64",
    "win_arm64",
    "manylinux_x86_64",
    "manylinux_aarch64",
    "macosx_arm64",
}

repo_root = Path(sys.argv[1])
version = sys.argv[2]
commit = sys.argv[3]
tag = sys.argv[4]
status = sys.argv[5]
pin_mode = sys.argv[6] == "1"
dry_run = sys.argv[7] == "1"

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--wheel", action="append", default=[])
parser.add_argument("--sha256", action="append", default=[])
parsed = parser.parse_args(sys.argv[8:])

if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
    raise SystemExit(f"ERROR: --commit must be a 40-char SHA, got {commit!r}")
commit = commit.lower()

sha_overrides: dict[str, str] = {}
for item in parsed.sha256:
    plat, sep, digest = item.partition("=")
    if not sep or plat not in SUPPORTED_PLATFORMS or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise SystemExit(f"ERROR: Invalid --sha256 argument: {item!r}")
    sha_overrides[plat] = digest.lower()

if pin_mode and tag != f"v{version}":
    raise SystemExit("ERROR: release tag must match version")
wheel_entries: dict[str, dict[str, str]] = {}
with tempfile.TemporaryDirectory(prefix="docvortex-update-") as tmp:
    tmp_dir = Path(tmp)
    for item in parsed.wheel:
        plat, _, source = item.partition("=")
        if plat not in SUPPORTED_PLATFORMS:
            raise SystemExit(f"ERROR: Unsupported platform {plat!r} (expected one of {sorted(SUPPORTED_PLATFORMS)})")
        is_url = source.startswith(("https://", "http://", "file://"))
        if is_url:
            filename = Path(urllib.request.urlparse(source).path).name or f"docvortex-{version}-{plat}.whl"
            wheel_file = tmp_dir / filename
            with urllib.request.urlopen(source, timeout=60) as resp, wheel_file.open("wb") as out:
                out.write(resp.read())
            url = source
            local_path = ""
        else:
            wheel_file = Path(source)
            if not wheel_file.is_file():
                raise SystemExit(f"ERROR: Wheel file not found: {wheel_file}")
            filename = wheel_file.name
            url = ""
            try:
                local_path = wheel_file.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                local_path = ""

        digest = hashlib.sha256(wheel_file.read_bytes()).hexdigest()
        if plat in sha_overrides and sha_overrides[plat] != digest:
            raise SystemExit(f"ERROR: SHA-256 mismatch for {plat}: expected {sha_overrides[plat]}, got {digest}")

        with ZipFile(wheel_file) as zf:
            names = zf.namelist()
            meta_files = [n for n in names if n.endswith(".dist-info/METADATA")]
            wheel_files = [n for n in names if n.endswith(".dist-info/WHEEL")]
            if len(meta_files) != 1:
                raise SystemExit(f"ERROR: Expected 1 METADATA in {wheel_file}, found {meta_files!r}")
            meta = Parser().parsestr(zf.read(meta_files[0]).decode("utf-8"))
            wheel_tags: list[str] = []
            if len(wheel_files) == 1:
                wheel_meta = Parser().parsestr(zf.read(wheel_files[0]).decode("utf-8"))
                wheel_tags = [t.strip() for t in (wheel_meta.get_all("Tag") or []) if t.strip()]
        pkg_name = (meta.get("Name") or "").strip()
        if pkg_name.lower() != "docvortex":
            raise SystemExit(f"ERROR: Wheel {wheel_file} package is not docvortex")
        wheel_ver = (meta.get("Version") or "").strip()
        if wheel_ver != version:
            raise SystemExit(f"ERROR: Wheel {wheel_file} version {wheel_ver!r} != --version {version!r}")

        if len(wheel_tags) == 1:
            canonical_tag = wheel_tags[0]
            filename = f"{pkg_name}-{wheel_ver}-{canonical_tag}.whl"
            tag_parts = canonical_tag.split("-")
            python_tag = "-".join(tag_parts[:2]) if len(tag_parts) >= 3 else ""
            platform_tag = tag_parts[-1]
        else:
            parts = filename[:-4].split("-")
            python_tag = "-".join(parts[2:4]) if len(parts) >= 5 else ""
            platform_tag = parts[-1] if len(parts) >= 5 else plat
        expected_tags = {"win_amd64": "win_amd64", "manylinux_x86_64": "manylinux_2_28_x86_64"}
        if plat in wheel_entries or len(wheel_tags) != 1 or platform_tag != expected_tags.get(plat, plat):
            raise SystemExit(f"ERROR: duplicate or incompatible platform {plat}: {wheel_tags}")
        if pin_mode and not url.startswith("https://"):
            raise SystemExit("ERROR: pinned releases require downloadable HTTPS wheels")
        wheel_entries[plat] = {
            "filename": filename,
            "sha256": digest,
            "url": url,
            "local_path": local_path,
            "python_tag": python_tag,
            "platform_tag": platform_tag,
            "build_method": "unknown",
        }

pyproject_path = repo_root / "pyproject.toml"
manifest_path = repo_root / "downstream" / "compatibility.toml"
old_pyproject = pyproject_path.read_text(encoding="utf-8")
old_manifest = manifest_path.read_text(encoding="utf-8")
manifest_data = tomllib.loads(old_manifest)

if pin_mode:
    new_spec = f"docvortex=={version}"
else:
    pyproject_parsed = tomllib.loads(old_pyproject)
    deps = pyproject_parsed.get("project", {}).get("dependencies", [])
    current_dep = next(d for d in deps if re.match(r"^docvortex(?:\s|[<>=!~;]|$)", d))
    new_spec = "docvortex>=0.8.6,<0.9" if current_dep.startswith("docvortex==") else current_dep

new_pyproject, count = re.subn(
    r'^(\s*)"docvortex[^"]*"(\s*,)',
    rf'\1"{new_spec}"\2',
    old_pyproject,
    count=1,
    flags=re.MULTILINE,
)
if count != 1:
    raise SystemExit("ERROR: Could not locate docvortex dependency line in pyproject.toml")

mineru_sec = manifest_data["mineru"]
doc_sec = manifest_data["docvortex"]
merged_wheels = wheel_entries
if pin_mode:
    if set(merged_wheels) != {"win_amd64", "manylinux_x86_64"}:
        raise SystemExit("ERROR: supply both Windows and Linux x64 wheels for each release")
    fork = doc_sec["fork_repo"].removesuffix(".git")
    with urllib.request.urlopen(f"{fork}/releases/download/{tag}/release-metadata.json", timeout=60) as response:
        release = json.load(response)
    if (release["version"], release["tag"], release["commit"]) != (version, tag, commit):
        raise SystemExit("ERROR: release metadata disagrees with version, tag or commit")
    # The original .9 release tag predates its final workflow-only rebuild.
    source_tag = "build/docvortex-0.8.6+mineru.9" if version == "0.8.6+mineru.9" else tag
    refs = subprocess.check_output(["git", "ls-remote", "--tags", doc_sec["fork_repo"],
                                    f"refs/tags/{source_tag}", f"refs/tags/{source_tag}^{{}}"], text=True).splitlines()
    if not refs or refs[-1].split()[0] != commit:
        raise SystemExit("ERROR: release tag does not resolve to build commit")
    hashes = {item["platform_tag"]: item["sha256"] for item in release["wheels"]}
    for key, wheel in merged_wheels.items():
        previous = doc_sec.get("wheels", {}).get(key, {})
        if previous.get("sha256") == wheel["sha256"]:
            wheel["build_method"] = previous.get("build_method", "unknown")
        if hashes.get(wheel["platform_tag"]) != wheel["sha256"]:
            raise SystemExit("ERROR: release wheel checksum mismatch")

lines = [
    "# Downstream compatibility manifest for personal forks of MinerU and DocVortex.",
    "# Update via scripts/update-docvortex.sh when promoting a new verified DocVortex release.",
    f"schema_version = {manifest_data.get('schema_version', 1)}",
    "",
    "[mineru]",
    f'fork_repo = "{mineru_sec["fork_repo"]}"',
    f'branch = "{mineru_sec["branch"]}"',
    f'upstream_repo = "{mineru_sec["upstream_repo"]}"',
    f'upstream_base_commit = "{mineru_sec["upstream_base_commit"]}"',
    f'upstream_base_tag = "{mineru_sec["upstream_base_tag"]}"',
    "",
    "[docvortex]",
    f'status = "{status}"',
    f'pinned = {"true" if pin_mode else "false"}',
    f'version = "{version}"',
    f'pyproject_spec = "{new_spec}"',
    f'next_source_version = "{version}"',
    f'fork_repo = "{doc_sec["fork_repo"]}"',
    f'branch = "{doc_sec["branch"]}"',
    f'commit = "{commit}"',
    f'tag = "{tag}"',
    f'source_tag = "{source_tag if pin_mode else tag}"',
    f'upstream_repo = "{doc_sec["upstream_repo"]}"',
    f'upstream_base_commit = "{doc_sec["upstream_base_commit"]}"',
    f'upstream_base_tag = "{doc_sec["upstream_base_tag"]}"',
]

for plat in sorted(merged_wheels):
    w = merged_wheels[plat]
    lines.extend(
        [
            "",
            f"[docvortex.wheels.{plat}]",
            f'filename = "{w["filename"]}"',
            f'sha256 = "{w["sha256"]}"',
            f'url = "{w.get("url", "")}"',
            f'local_path = "{w.get("local_path", "")}"',
            f'python_tag = "{w.get("python_tag", "")}"',
            f'platform_tag = "{w.get("platform_tag", plat)}"',
            f'build_method = "{w.get("build_method", "source-uv-build")}"',
        ]
    )

new_manifest = "\n".join(lines) + "\n"

if dry_run:
    print("=== DRY RUN DIFF (no files modified) ===")
    for name, before, after in [
        ("pyproject.toml", old_pyproject, new_pyproject),
        ("downstream/compatibility.toml", old_manifest, new_manifest),
    ]:
        diff = difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
        )
        sys.stdout.writelines(diff)
else:
    pyproject_path.write_text(new_pyproject, encoding="utf-8", newline="\n")
    manifest_path.write_text(new_manifest, encoding="utf-8", newline="\n")
    print("Updated pyproject.toml and downstream/compatibility.toml")
PY

if [ "$DRY_RUN" -eq 0 ]; then
  git -C "$(native_path "$REPO_ROOT")" diff -- pyproject.toml downstream/compatibility.toml
fi
