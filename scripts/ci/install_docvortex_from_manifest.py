"""Resolve, verify, and install the configured DocVortex wheel alongside MinerU targets."""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from email.parser import Parser
from pathlib import Path
from typing import Any, Literal
from zipfile import ZipFile

SUPPORTED_PLATFORMS = (
    "win_amd64",
    "win_arm64",
    "manylinux_x86_64",
    "manylinux_aarch64",
    "macosx_arm64",
)


class ManifestInstallError(RuntimeError):
    """Raised when the manifest, pin configuration, or wheel verification fails."""


def normalize_dep_spec(spec: str) -> str:
    """Normalize whitespace around dependency operators for exact comparisons."""
    return re.sub(r"\s+", "", spec.strip())


def find_docvortex_dep(pyproject_data: dict[str, Any]) -> str:
    """Return the docvortex dependency specifier from pyproject.toml."""
    deps = pyproject_data.get("project", {}).get("dependencies", [])
    matches = [dep for dep in deps if re.match(r"^docvortex(?:\s|[<>=!~;]|$)", dep)]
    if len(matches) != 1:
        raise ManifestInstallError(f"Expected exactly 1 docvortex dependency in pyproject.toml, found {matches!r}")
    return matches[0]


def validate_manifest_agreement(manifest: dict[str, Any], pyproject_data: dict[str, Any]) -> tuple[bool, str, str]:
    """Validate that compatibility.toml and pyproject.toml agree on pin state and spec."""
    docvortex_cfg = manifest.get("docvortex")
    if not isinstance(docvortex_cfg, dict):
        raise ManifestInstallError("Missing [docvortex] table in manifest")

    pinned = bool(docvortex_cfg.get("pinned", False))
    version = str(docvortex_cfg.get("version", "")).strip()
    manifest_spec = str(docvortex_cfg.get("pyproject_spec", "")).strip()
    if not version:
        raise ManifestInstallError("Missing docvortex.version in manifest")

    actual_dep = find_docvortex_dep(pyproject_data)
    normalized_actual = normalize_dep_spec(actual_dep)
    if manifest_spec and normalize_dep_spec(manifest_spec) != normalized_actual:
        raise ManifestInstallError(
            f"Manifest pyproject_spec ({manifest_spec!r}) disagrees with pyproject.toml ({actual_dep!r})"
        )

    expected_pin = f"docvortex=={version}"
    if pinned and normalized_actual != normalize_dep_spec(expected_pin):
        raise ManifestInstallError(
            f"Manifest sets pinned=true for {version!r}, but pyproject.toml requires {actual_dep!r} instead of {expected_pin!r}"
        )
    if not pinned and normalized_actual.startswith("docvortex=="):
        raise ManifestInstallError(f"pyproject.toml pins {actual_dep!r}, but compatibility.toml has pinned=false")
    return pinned, version, actual_dep


def detect_platform_key() -> str:
    """Map the host OS and CPU architecture to a compatibility.toml wheel key."""
    sys_name = sys.platform
    machine = platform.machine().lower()
    if sys_name == "win32":
        if machine in ("amd64", "x86_64"):
            return "win_amd64"
        if machine in ("arm64", "aarch64"):
            return "win_arm64"
    elif sys_name.startswith("linux"):
        if machine in ("x86_64", "amd64"):
            return "manylinux_x86_64"
        if machine in ("aarch64", "arm64"):
            return "manylinux_aarch64"
    elif sys_name == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macosx_arm64"
    raise ManifestInstallError(f"Unsupported host platform for wheel lookup: sys.platform={sys_name!r}, machine={machine!r}")


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_wheel_metadata(wheel_path: Path) -> tuple[str, str]:
    """Read (Name, Version) from the wheel's .dist-info/METADATA."""
    with ZipFile(wheel_path) as archive:
        metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise ManifestInstallError(f"Expected 1 METADATA file in {wheel_path}, found {metadata_names!r}")
        raw = archive.read(metadata_names[0]).decode("utf-8")
    parsed = Parser().parsestr(raw)
    name = (parsed.get("Name") or "").strip()
    version = (parsed.get("Version") or "").strip()
    if not name or not version:
        raise ManifestInstallError(f"Missing Name or Version in {wheel_path} METADATA")
    return name, version


def verify_wheel_file(wheel_path: Path, expected_version: str, expected_sha256: str | None) -> str:
    """Verify wheel existence, package identity, version, and SHA-256 digest."""
    if not wheel_path.is_file():
        raise ManifestInstallError(f"DocVortex wheel not found: {wheel_path}")
    actual_sha = sha256_file(wheel_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        raise ManifestInstallError(f"SHA-256 mismatch for {wheel_path}: expected {expected_sha256.lower()}, got {actual_sha}")
    pkg_name, wheel_version = read_wheel_metadata(wheel_path)
    if pkg_name.lower() != "docvortex":
        raise ManifestInstallError(f"Unexpected wheel package name {pkg_name!r} in {wheel_path}")
    if wheel_version != expected_version:
        raise ManifestInstallError(
            f"Wheel version mismatch for {wheel_path}: expected {expected_version!r}, got {wheel_version!r}"
        )
    return actual_sha


def download_wheel(url: str, filename: str, dest_dir: Path) -> Path:
    """Download a wheel URL to dest_dir, validating HTTPS/file schemes."""
    if not url.startswith(("https://", "http://", "file://")):
        raise ManifestInstallError(f"Unsupported wheel URL scheme: {url!r}")
    target = dest_dir / (filename or Path(url).name or "docvortex.whl")
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return target


def resolve_custom_wheel(
    *,
    manifest: dict[str, Any],
    repo_root: Path,
    platform_key: str,
    explicit_wheel: Path | None,
    require_custom: bool,
    pinned: bool,
    expected_version: str,
    temp_dir: Path,
) -> tuple[Path | None, str | None]:
    """Resolve and verify a custom DocVortex wheel, or return (None, None) if fallback is allowed."""
    wheels = manifest.get("docvortex", {}).get("wheels", {})
    entry = wheels.get(platform_key) if isinstance(wheels, dict) else None
    expected_sha = str(entry.get("sha256", "")).strip() if isinstance(entry, dict) else ""

    if explicit_wheel is not None:
        resolved = explicit_wheel if explicit_wheel.is_absolute() else (Path.cwd() / explicit_wheel)
        sha = verify_wheel_file(resolved, expected_version, expected_sha or None)
        return resolved, sha

    if isinstance(entry, dict):
        local_rel = str(entry.get("local_path", "")).strip()
        if local_rel:
            local_path = Path(local_rel)
            if not local_path.is_absolute():
                local_path = repo_root / local_path
            if local_path.is_file():
                sha = verify_wheel_file(local_path, expected_version, expected_sha or None)
                return local_path, sha

        url = str(entry.get("url", "")).strip()
        if url:
            if not expected_sha:
                raise ManifestInstallError(f"Manifest entry docvortex.wheels.{platform_key} specifies url without sha256")
            filename = str(entry.get("filename", "")).strip()
            downloaded = download_wheel(url, filename, temp_dir)
            sha = verify_wheel_file(downloaded, expected_version, expected_sha)
            return downloaded, sha

    if pinned or require_custom:
        raise ManifestInstallError(
            f"No verified custom DocVortex wheel available for platform {platform_key!r} "
            f"(version {expected_version!r}); refusing to fall back to stock PyPI."
        )
    return None, None


def expand_targets(targets: list[str], cwd: Path) -> list[str]:
    """Expand glob targets such as dist/*.whl while preserving requirement specifiers."""
    expanded: list[str] = []
    for target in targets:
        if target.endswith(".whl") and glob.has_magic(target):
            matches = sorted(glob.glob(str(cwd / target) if not os.path.isabs(target) else target))
            if not matches:
                raise ManifestInstallError(f"Target pattern matched no files: {target!r}")
            expanded.extend(matches)
        else:
            expanded.append(target)
    return expanded


def build_install_command(
    *,
    installer: Literal["uv", "pip"],
    python_exe: str | None,
    wheel_path: Path | None,
    targets: list[str],
    editable_targets: list[str] | None = None,
) -> list[str]:
    """Build the single atomic install command for uv or pip."""
    if installer == "uv":
        cmd = ["uv", "pip", "install"]
        if python_exe:
            cmd.extend(["--python", python_exe])
    else:
        cmd = [python_exe or sys.executable, "-m", "pip", "install"]

    if wheel_path is not None:
        cmd.append(str(wheel_path))
    else:
        cmd.append("--only-binary=docvortex")
    cmd.extend(targets)
    for editable in editable_targets or []:
        cmd.extend(["-e", editable])
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("downstream/compatibility.toml"))
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--installer", choices=("uv", "pip"), default="uv")
    parser.add_argument("--python", default=None, help="Target Python interpreter for uv or pip")
    parser.add_argument("--platform", choices=SUPPORTED_PLATFORMS, default=None)
    parser.add_argument("--wheel", type=Path, default=None, help="Explicit local DocVortex wheel path")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Package/wheel target to install alongside DocVortex (repeatable)",
    )
    parser.add_argument(
        "--editable-target",
        action="append",
        default=[],
        help="Editable package target (-e <target>) to install alongside DocVortex (repeatable)",
    )
    parser.add_argument("--require-custom", action="store_true", help="Fail if no custom wheel can be verified")
    parser.add_argument("--verify-only", action="store_true", help="Verify manifest/wheel without running installer")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for manifest-driven DocVortex + MinerU installation."""
    args = parse_args(argv)
    manifest_path = args.manifest.resolve()
    pyproject_path = args.pyproject.resolve()
    repo_root = pyproject_path.parent

    if not manifest_path.is_file():
        raise ManifestInstallError(f"Manifest not found: {manifest_path}")
    if not pyproject_path.is_file():
        raise ManifestInstallError(f"pyproject.toml not found: {pyproject_path}")

    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    pinned, expected_version, actual_dep = validate_manifest_agreement(manifest, pyproject_data)
    platform_key = args.platform or detect_platform_key()

    raw_targets = args.target if (args.target or args.editable_target) else ["."]
    targets = expand_targets(raw_targets, Path.cwd())
    editable_targets = list(args.editable_target)
    with tempfile.TemporaryDirectory(prefix="docvortex-manifest-") as tmp:
        wheel_path, sha = resolve_custom_wheel(
            manifest=manifest,
            repo_root=repo_root,
            platform_key=platform_key,
            explicit_wheel=args.wheel,
            require_custom=args.require_custom,
            pinned=pinned,
            expected_version=expected_version,
            temp_dir=Path(tmp),
        )
        if wheel_path is None:
            print(
                f"WARNING: No custom DocVortex wheel configured/present for {platform_key} "
                f"(status={manifest['docvortex'].get('status')!r}, pinned={pinned}); "
                f"falling back to --only-binary=docvortex ({actual_dep}).",
                file=sys.stderr,
            )
        else:
            print(f"Verified custom DocVortex wheel: {wheel_path} (version={expected_version}, sha256={sha})")

        if args.verify_only:
            return 0

        cmd = build_install_command(
            installer=args.installer,
            python_exe=args.python,
            wheel_path=wheel_path,
            targets=targets,
            editable_targets=editable_targets,
        )
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ManifestInstallError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
