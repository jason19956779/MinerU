#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
DOCVORTEX_DIR="$(cd -- "$REPO_ROOT/.." && pwd -P)/DocVortex"
NO_FETCH=0
JSON_OUTPUT=0

usage() {
  cat <<'EOF'
Usage: check-upstream.sh [options]

Fetch upstream remotes for MinerU and DocVortex (without modifying working trees)
and report new tags, commits, dependency changes, and overlapping modified files
since each repository's reviewed upstream base commit.

Options:
  --docvortex <path>   Path to sibling DocVortex checkout (default: ../DocVortex)
  --no-fetch           Inspect already-fetched refs without running git fetch
  --json               Emit machine-readable JSON report
  -h, --help           Show this help message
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
    --docvortex)
      [ "$#" -ge 2 ] || { echo "Missing value for --docvortex" >&2; exit 2; }
      DOCVORTEX_DIR="$2"
      shift 2
      ;;
    --no-fetch)
      NO_FETCH=1
      shift
      ;;
    --json)
      JSON_OUTPUT=1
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

case "$DOCVORTEX_DIR" in
  /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
  *) DOCVORTEX_DIR="$PWD/$DOCVORTEX_DIR" ;;
esac

command -v git >/dev/null 2>&1 || { echo "ERROR: git not found in PATH" >&2; exit 1; }
[ -d "$DOCVORTEX_DIR/.git" ] || [ -f "$DOCVORTEX_DIR/.git" ] || {
  echo "ERROR: DocVortex repository not found at $DOCVORTEX_DIR" >&2
  exit 1
}

MANIFEST="$REPO_ROOT/downstream/compatibility.toml"
[ -f "$MANIFEST" ] || { echo "ERROR: Missing manifest $MANIFEST" >&2; exit 1; }

REPO_ROOT_NAT="$(native_path "$REPO_ROOT")"
DOCVORTEX_DIR_NAT="$(native_path "$DOCVORTEX_DIR")"
MANIFEST_NAT="$(native_path "$MANIFEST")"

if [ "$NO_FETCH" -eq 0 ]; then
  git -C "$REPO_ROOT_NAT" fetch --quiet upstream --tags
  git -C "$DOCVORTEX_DIR_NAT" fetch --quiet upstream --tags
fi

PYTHON_BIN=""
if [ -x "$REPO_ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON_BIN="$REPO_ROOT/.venv/Scripts/python.exe"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "ERROR: Python 3.11+ not found for TOML inspection" >&2
  exit 1
fi

"$PYTHON_BIN" - "$REPO_ROOT_NAT" "$DOCVORTEX_DIR_NAT" "$MANIFEST_NAT" "$JSON_OUTPUT" <<'PY'
import json
import subprocess
import sys
import tomllib
from pathlib import Path

mineru_root = Path(sys.argv[1])
docvortex_root = Path(sys.argv[2])
manifest = tomllib.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
as_json = sys.argv[4] == "1"

DEP_FILES = {"pyproject.toml", "setup.py", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"}


def git_lines(repo: Path, *args: str) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(repo), *args], text=True, encoding="utf-8", errors="replace")
    return [line for line in out.splitlines() if line]


def ref_exists(repo: Path, ref: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", ref], capture_output=True).returncode == 0


def inspect_repo(name: str, repo: Path, base_commit: str, base_tag: str, candidates: list[str]) -> dict:
    target_ref = next((r for r in candidates if ref_exists(repo, r)), None)
    if target_ref is None:
        raise SystemExit(f"Could not find any upstream ref in {repo}: {candidates}")
    if not ref_exists(repo, f"{base_commit}^{{commit}}"):
        raise SystemExit(f"Reviewed base commit {base_commit} not found in {repo}")

    upstream_sha = git_lines(repo, "rev-parse", target_ref)[0]
    local_head = git_lines(repo, "rev-parse", "HEAD")[0]

    base_tags = set(git_lines(repo, "tag", "--merged", base_commit))
    upstream_tags = git_lines(repo, "tag", "--merged", target_ref, "--sort=-creatordate")
    new_tags = [t for t in upstream_tags if t not in base_tags]

    commits = git_lines(repo, "log", "--oneline", "--no-decorate", f"{base_commit}..{target_ref}")
    upstream_files = set(git_lines(repo, "diff", "--name-only", f"{base_commit}..{target_ref}"))
    local_files = set(git_lines(repo, "diff", "--name-only", f"{base_commit}..HEAD"))

    dep_changes = sorted(upstream_files & DEP_FILES)
    overlapping = sorted(upstream_files & local_files)

    return {
        "repository": name,
        "path": str(repo),
        "reviewed_base_commit": base_commit,
        "reviewed_base_tag": base_tag,
        "local_head": local_head,
        "upstream_ref": target_ref,
        "upstream_head": upstream_sha,
        "new_tag_count": len(new_tags),
        "new_tags": new_tags,
        "new_commit_count": len(commits),
        "recent_commits": commits[:20],
        "dependency_changes": dep_changes,
        "overlapping_files": overlapping,
    }


reports = [
    inspect_repo(
        "DocVortex",
        docvortex_root,
        manifest["docvortex"]["upstream_base_commit"],
        manifest["docvortex"].get("upstream_base_tag", ""),
        ["refs/remotes/upstream/main", "refs/remotes/upstream/master"],
    ),
    inspect_repo(
        "MinerU",
        mineru_root,
        manifest["mineru"]["upstream_base_commit"],
        manifest["mineru"].get("upstream_base_tag", ""),
        ["refs/remotes/upstream/master", "refs/remotes/upstream/main", "refs/remotes/upstream/dev"],
    ),
]

if as_json:
    print(json.dumps(reports, indent=2))
else:
    for r in reports:
        print(f"=== {r['repository']} ({r['upstream_ref']}) ===")
        print(f"Reviewed base : {r['reviewed_base_commit']} ({r['reviewed_base_tag']})")
        print(f"Upstream HEAD : {r['upstream_head']}")
        print(f"Local HEAD    : {r['local_head']}")
        print(f"New tags ({r['new_tag_count']}): {', '.join(r['new_tags'][:15]) or '(none)'}")
        print(f"New commits   : {r['new_commit_count']}")
        for line in r["recent_commits"][:10]:
            print(f"  {line}")
        if r["new_commit_count"] > 10:
            print(f"  ... ({r['new_commit_count'] - 10} more)")
        print(f"Dep changes   : {', '.join(r['dependency_changes']) or '(none)'}")
        print(f"Overlaps ({len(r['overlapping_files'])}): {', '.join(r['overlapping_files'][:20]) or '(none)'}")
        print()
PY
