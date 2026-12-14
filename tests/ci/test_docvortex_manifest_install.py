"""Tests for manifest-driven DocVortex verification and installation."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.ci.install_docvortex_from_manifest import (
    ManifestInstallError,
    build_install_command,
    expand_targets,
    main,
    resolve_custom_wheel,
    validate_manifest_agreement,
)


def make_docvortex_wheel(directory: Path, *, version: str = "0.8.6+mineru.9") -> tuple[Path, str]:
    """Create a minimal synthetic docvortex wheel and return (path, sha256)."""
    directory.mkdir(parents=True, exist_ok=True)
    wheel_path = directory / f"docvortex-{version}-cp311-abi3-win_amd64.whl"
    with ZipFile(wheel_path, "w") as archive:
        archive.writestr(
            f"docvortex-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: docvortex\nVersion: {version}\n",
        )
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    return wheel_path, digest


def write_pair(
    root: Path,
    *,
    pinned: bool,
    version: str,
    pyproject_dep: str,
    manifest_spec: str,
    wheel_entry: str = "",
) -> tuple[Path, Path]:
    """Write compatibility.toml and pyproject.toml under root."""
    (root / "downstream").mkdir(parents=True, exist_ok=True)
    pyproject = root / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "mineru"\ndependencies = ["{pyproject_dep}"]\n',
        encoding="utf-8",
    )
    manifest = root / "downstream/compatibility.toml"
    manifest.write_text(
        (
            "schema_version = 1\n\n"
            "[docvortex]\n"
            f"pinned = {'true' if pinned else 'false'}\n"
            f'version = "{version}"\n'
            f'pyproject_spec = "{manifest_spec}"\n'
            f"{wheel_entry}"
        ),
        encoding="utf-8",
    )
    return manifest, pyproject


def test_pin_agreement_mismatch_fails(tmp_path: Path) -> None:
    """pinned=true requires pyproject.toml to declare docvortex==<version>."""
    manifest, pyproject = write_pair(
        tmp_path,
        pinned=True,
        version="0.8.6+mineru.9",
        pyproject_dep="docvortex>=0.8.6,<0.9",
        manifest_spec="docvortex>=0.8.6,<0.9",
    )
    with pytest.raises(ManifestInstallError, match="pinned=true"):
        validate_manifest_agreement(
            tomllib.loads(manifest.read_text(encoding="utf-8")),
            tomllib.loads(pyproject.read_text(encoding="utf-8")),
        )


def test_sha256_mismatch_fails(tmp_path: Path) -> None:
    """A wheel whose SHA-256 differs from the manifest must be rejected."""
    wheel_path, _ = make_docvortex_wheel(tmp_path / "wheels", version="0.8.6+mineru.9")
    manifest, pyproject = write_pair(
        tmp_path,
        pinned=True,
        version="0.8.6+mineru.9",
        pyproject_dep="docvortex==0.8.6+mineru.9",
        manifest_spec="docvortex==0.8.6+mineru.9",
        wheel_entry=(
            "\n[docvortex.wheels.win_amd64]\n"
            f'local_path = "{wheel_path.relative_to(tmp_path).as_posix()}"\n'
            f'sha256 = "{"0" * 64}"\n'
        ),
    )
    with pytest.raises(ManifestInstallError, match="SHA-256 mismatch"):
        main(
            [
                "--manifest",
                str(manifest),
                "--pyproject",
                str(pyproject),
                "--platform",
                "win_amd64",
                "--verify-only",
            ]
        )


def test_pinned_missing_wheel_fails_without_pypi_fallback(tmp_path: Path) -> None:
    """pinned=true or --require-custom must fail when no verified wheel is present."""
    manifest, pyproject = write_pair(
        tmp_path,
        pinned=True,
        version="0.8.6+mineru.9",
        pyproject_dep="docvortex==0.8.6+mineru.9",
        manifest_spec="docvortex==0.8.6+mineru.9",
    )
    with pytest.raises(ManifestInstallError, match="refusing to fall back"):
        main(
            [
                "--manifest",
                str(manifest),
                "--pyproject",
                str(pyproject),
                "--platform",
                "manylinux_x86_64",
                "--verify-only",
            ]
        )

    unpinned_manifest, unpinned_pyproject = write_pair(
        tmp_path / "unpinned",
        pinned=False,
        version="0.8.6+mineru.8",
        pyproject_dep="docvortex>=0.8.6,<0.9",
        manifest_spec="docvortex>=0.8.6,<0.9",
    )
    with pytest.raises(ManifestInstallError, match="refusing to fall back"):
        main(
            [
                "--manifest",
                str(unpinned_manifest),
                "--pyproject",
                str(unpinned_pyproject),
                "--platform",
                "manylinux_x86_64",
                "--require-custom",
                "--verify-only",
            ]
        )


def test_valid_local_wheel_verifies_and_builds_atomic_command(tmp_path: Path) -> None:
    """A valid local wheel verifies and is passed alongside MinerU targets in one call."""
    wheel_path, digest = make_docvortex_wheel(tmp_path / "wheels", version="0.8.6+mineru.9")
    manifest, pyproject = write_pair(
        tmp_path,
        pinned=True,
        version="0.8.6+mineru.9",
        pyproject_dep="docvortex==0.8.6+mineru.9",
        manifest_spec="docvortex==0.8.6+mineru.9",
        wheel_entry=(
            "\n[docvortex.wheels.win_amd64]\n"
            f'local_path = "{wheel_path.relative_to(tmp_path).as_posix()}"\n'
            f'sha256 = "{digest}"\n'
        ),
    )
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--pyproject",
                str(pyproject),
                "--platform",
                "win_amd64",
                "--verify-only",
            ]
        )
        == 0
    )
    cmd = build_install_command(installer="uv", python_exe="/tmp/py", wheel_path=wheel_path, targets=[".[test]"])
    assert cmd == ["uv", "pip", "install", "--python", "/tmp/py", str(wheel_path), ".[test]"]


def test_unpinned_missing_wheel_allows_binary_fallback(tmp_path: Path) -> None:
    """Interim unpinned manifests fall back to --only-binary=docvortex when wheel is absent."""
    manifest, _ = write_pair(
        tmp_path,
        pinned=False,
        version="0.8.6+mineru.8",
        pyproject_dep="docvortex>=0.8.6,<0.9",
        manifest_spec="docvortex>=0.8.6,<0.9",
    )
    manifest_data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    wheel_path, sha = resolve_custom_wheel(
        manifest=manifest_data,
        repo_root=tmp_path,
        platform_key="manylinux_x86_64",
        explicit_wheel=None,
        require_custom=False,
        pinned=False,
        expected_version="0.8.6+mineru.8",
        temp_dir=tmp_path,
    )
    assert wheel_path is None and sha is None
    cmd = build_install_command(installer="pip", python_exe=None, wheel_path=None, targets=["dist/mineru.whl"])
    assert cmd[1:] == ["-m", "pip", "install", "--only-binary=docvortex", "dist/mineru.whl"]


def test_github_sanitized_url_plus_to_dot_saves_canonical_filename(tmp_path: Path) -> None:
    """GitHub Releases replaces '+' with '.' in asset URLs; manifest filename keeps valid PEP 427 '+'."""
    wheel_path, digest = make_docvortex_wheel(tmp_path / "src", version="0.8.6+mineru.9")
    sanitized = tmp_path / "src" / "docvortex-0.8.6.mineru.9-cp311-abi3-win_amd64.whl"
    wheel_path.replace(sanitized)
    manifest, _ = write_pair(
        tmp_path,
        pinned=True,
        version="0.8.6+mineru.9",
        pyproject_dep="docvortex==0.8.6+mineru.9",
        manifest_spec="docvortex==0.8.6+mineru.9",
        wheel_entry=(
            "\n[docvortex.wheels.win_amd64]\n"
            'filename = "docvortex-0.8.6+mineru.9-cp311-abi3-win_amd64.whl"\n'
            f'url = "{sanitized.as_uri()}"\n'
            f'sha256 = "{digest}"\n'
        ),
    )
    manifest_data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()
    resolved, actual_sha = resolve_custom_wheel(
        manifest=manifest_data,
        repo_root=tmp_path,
        platform_key="win_amd64",
        explicit_wheel=None,
        require_custom=True,
        pinned=True,
        expected_version="0.8.6+mineru.9",
        temp_dir=dl_dir,
    )
    assert resolved is not None
    assert resolved.name == "docvortex-0.8.6+mineru.9-cp311-abi3-win_amd64.whl"
    assert actual_sha == digest


def test_build_install_command_with_editable_targets(tmp_path: Path) -> None:
    """Editable targets (-e <spec>) are passed in the same single uv pip install invocation."""
    wheel_path, _ = make_docvortex_wheel(tmp_path / "wheels", version="0.8.6+mineru.9")
    cmd = build_install_command(
        installer="uv",
        python_exe="/tmp/py",
        wheel_path=wheel_path,
        targets=[],
        editable_targets=[".[dev,test]"],
    )
    assert cmd == ["uv", "pip", "install", "--python", "/tmp/py", str(wheel_path), "-e", ".[dev,test]"]


def test_expand_wheels_preserves_extras(tmp_path: Path) -> None:
    extras = [".[test]", ".[dev,test]", ".[test,torch]"]
    wheel = make_docvortex_wheel(tmp_path)[0]
    assert expand_targets([*extras, "*.whl"], tmp_path) == [*extras, str(wheel)]
