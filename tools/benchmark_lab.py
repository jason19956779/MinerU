"""Freeze, check and query local MinerU benchmark snapshots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1] / "benchmark"
SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots(name TEXT PRIMARY KEY, created TEXT, manifest_sha256 TEXT);
CREATE TABLE IF NOT EXISTS files(snapshot TEXT REFERENCES snapshots, path TEXT, bytes INTEGER, sha256 TEXT,
 PRIMARY KEY(snapshot,path));
CREATE INDEX IF NOT EXISTS contents ON files(sha256);
CREATE TABLE IF NOT EXISTS documents(snapshot TEXT REFERENCES snapshots, sha256 TEXT, split TEXT, family TEXT,
 filename TEXT, PRIMARY KEY(snapshot,sha256));
CREATE TABLE IF NOT EXISTS reviews(snapshot TEXT REFERENCES snapshots, pack TEXT, case_id TEXT, pdf_sha256 TEXT,
 origin TEXT, status TEXT, proposal TEXT, decision TEXT, PRIMARY KEY(snapshot,pack,case_id));
CREATE TABLE IF NOT EXISTS measurements(snapshot TEXT REFERENCES snapshots, protocol TEXT, reference_sha256 TEXT,
 split TEXT, metric TEXT, unit TEXT, run TEXT, arm TEXT, value REAL, denominator INTEGER, evidence TEXT,
 PRIMARY KEY(snapshot,protocol,reference_sha256,split,metric,unit,run,arm),
 FOREIGN KEY(snapshot,evidence) REFERENCES files(snapshot,path));
"""


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fail(error: OSError) -> None:
    raise error


def inventory(folder: Path) -> dict[str, list[Any]]:
    files = {}
    for base, dirs, names in os.walk(folder, onerror=_fail):
        for name in dirs + names:
            path = Path(base) / name
            if path.is_symlink() or getattr(path.stat(), "st_file_attributes", 0) & 1024:
                raise ValueError(f"Unexpected link: {path}")
        for name in names:
            path = Path(base) / name
            files[path.relative_to(folder).as_posix()] = [path.stat().st_size, digest(path)]
    if not files:
        raise ValueError("Empty snapshot")
    return files


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reviews(db: sqlite3.Connection, name: str, folder: Path, files: dict) -> None:
    splits = "hybrid_series/E00_corpus_and_oracles/reports/splits_110.json"
    if splits in files:
        data = json.loads((folder / splits).read_bytes())
        for split in ("dev", "locked_test"):
            for doc in data[split]:
                filename = doc["canonical_filename"]
                if files["benchpdf/" + filename][1] != doc["sha256"]:
                    raise ValueError(f"PDF mismatch: {filename}")
                db.execute(
                    "INSERT INTO documents VALUES(?,?,?,?,?)", (name, doc["sha256"], split, doc["template_family"], filename)
                )
    for key in sorted(files):
        if not key.endswith("/tasks.jsonl") or "gold_verification/" not in key:
            continue
        pack = (folder / key).parent
        tasks = _rows(pack / "tasks.jsonl")
        labels = _rows(pack / "gold.jsonl") if (pack / "gold.jsonl").exists() else []
        by_id = {x["stable_id"]: x for x in labels}
        if len(by_id) != len(labels):
            raise ValueError(f"Duplicate answers: {pack}")
        origin = "automated" if pack.name == "G02_ocr_routing" else "recorded"
        for task in tasks:
            sid = task["stable_id"]
            answer = by_id.pop(sid, {})
            if answer and any(
                answer[k] != task[k] for k in ("sha256", "page_1based", "item_key", "split", "pack_id", "case_index")
            ):
                raise ValueError(f"Mismatched decision: {sid}")
            db.execute(
                "INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?)",
                (
                    name,
                    pack.name,
                    sid,
                    task["sha256"],
                    origin,
                    answer.get("review_status", "pending"),
                    task.get("proposal_label"),
                    answer.get("gold_label"),
                ),
            )
        if by_id:
            raise ValueError(f"Unknown answers: {pack}")
    silver = folder / "benchpdf-hybrid"
    if "benchpdf-hybrid/silver_54.jsonl" in files:
        captures = {d["slug"]: d["sha256"] for d in (json.loads(p.read_bytes()) for p in silver.glob("*/capture_meta.json"))}
        decisions = silver / "gold_54.jsonl"
        labels = _rows(decisions) if decisions.exists() else []
        answers = {r["case_index"]: r for r in labels}
        if len(answers) != len(labels):
            raise ValueError("Duplicate paragraph answers")
        for row in _rows(silver / "silver_54.jsonl"):
            answer = answers.pop(row["case_index"], {})
            if answer and any(answer[k] != row[k] for k in ("slug", "key", "candidate")):
                raise ValueError("Paragraph identity changed")
            db.execute(
                "INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?)",
                (
                    name,
                    "paragraph_54",
                    json.dumps([row[k] for k in ("slug", "key", "candidate")]),
                    captures[row["slug"]],
                    "silver",
                    answer.get("review_status", "pending"),
                    row["label"],
                    answer.get("label"),
                ),
            )
        if answers:
            raise ValueError("Unmatched paragraph decisions")


def _insert(db: sqlite3.Connection, data: dict, folder: Path, manifest_digest: str) -> None:
    name, files = data["snapshot"], data["files"]
    db.execute("INSERT INTO snapshots VALUES(?,?,?)", (name, data["created_utc"], manifest_digest))
    db.executemany("INSERT INTO files VALUES(?,?,?,?)", ((name, p, *meta) for p, meta in files.items()))
    _reviews(db, name, folder, files)
    if "measurements.jsonl" in files:
        for row in _rows(folder / "measurements.jsonl"):
            denominator = row.get("denominator")
            if (
                denominator is not None
                and (type(denominator) is not int or denominator <= 0)
                or not re.fullmatch("[a-f0-9]{64}", row["reference_sha256"])
                or type(row["value"]) not in (float, int)
                or not math.isfinite(row["value"])
                or any(
                    not isinstance(row[k], str) or not row[k].strip()
                    for k in ("protocol", "split", "metric", "unit", "run", "arm", "evidence")
                )
            ):
                raise ValueError("Invalid denominator or reference digest")
            db.execute(
                "INSERT INTO measurements VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    name,
                    row["protocol"],
                    row["reference_sha256"],
                    row["split"],
                    row["metric"],
                    row["unit"],
                    row["run"],
                    row["arm"],
                    row["value"],
                    denominator,
                    row["evidence"],
                ),
            )


def register(root: Path, manifest: Path, folder: Path) -> None:
    data = json.loads(manifest.read_bytes())
    name = data["snapshot"]
    if manifest.stem != name or data["format"] != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid snapshot manifest")
    files = data["files"]
    if inventory(folder) != files:
        raise ValueError(f"Missing, extra or changed files in {folder}")
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        existing = db.execute("SELECT manifest_sha256 FROM snapshots WHERE name=?", (name,)).fetchone()
        if existing:
            if existing != (digest(manifest),):
                raise ValueError("Snapshot ID already used")
            indexed = {p: [n, h] for p, n, h in db.execute("SELECT path,bytes,sha256 FROM files WHERE snapshot=?", (name,))}
            if indexed != files:
                raise ValueError("Index mismatch")
        else:
            _insert(db, data, folder, digest(manifest))
        print(f"{name}: verified {len(files)} files, {sum(x[0] for x in files.values())} bytes")


def freeze(root: Path, name: str, source: Path) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not source.is_dir() or source.is_symlink():
        raise ValueError("Expected snapshot name and source directory")
    dest = root / "archive" / name
    manifest = root / "manifests" / f"{name}.json"
    if manifest.exists() or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Existing snapshot or recursive source")
    files = inventory(source)
    data = {"format": 1, "snapshot": name, "created_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    # Reject malformed runs before publishing a snapshot directory or manifest.
    with closing(sqlite3.connect(":memory:")) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        _insert(db, data, source, "")
    shutil.copytree(source, dest, symlinks=True)
    if files != inventory(dest):
        raise ValueError("Copy mismatch")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf8") as stream:
        json.dump(
            data,
            stream,
            sort_keys=True,
            indent=1,
        )
    register(root, manifest, dest)


def checkout(root: Path, name: str, paths: list[str], *, review: bool = False) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(name)
    archive = root / "archive" / name
    register(root, root / "manifests" / f"{name}.json", archive)
    work = (root / "work/review" if review else root.parent / "experiment").resolve()
    for part in paths:
        src = (archive / part).resolve()
        dst = (work / part).resolve()
        if not src.is_relative_to(archive.resolve()) or not dst.is_relative_to(work) or dst.exists():
            raise ValueError(f"Unsafe or existing destination: {part}")
        dst.parent.mkdir(exist_ok=True, parents=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            with src.open("rb") as reader, dst.open("xb") as writer:
                shutil.copyfileobj(reader, writer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    new = commands.add_parser("freeze")
    new.add_argument("name")
    new.add_argument("source", type=Path)
    commands.add_parser("verify")
    copy = commands.add_parser("checkout")
    copy.add_argument("--review", action="store_true", help="Copy to benchmark/work/review for the review UIs")
    copy.add_argument("name")
    copy.add_argument("paths", nargs="+")
    commands.add_parser("history")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(ROOT, args.name, args.source)
    elif args.action == "checkout":
        checkout(ROOT, args.name, args.paths, review=args.review)
    elif args.action == "verify":
        manifests = sorted((ROOT / "manifests").glob("*.json"))
        if not manifests or {m.stem for m in manifests} != {p.name for p in (ROOT / "archive").iterdir()}:
            raise ValueError("Missing archive or manifest")
        for manifest in manifests:
            register(ROOT, manifest, ROOT / "archive" / manifest.stem)
        with closing(sqlite3.connect(ROOT / "catalog.sqlite3")) as db:
            if {r[0] for r in db.execute("SELECT name FROM snapshots")} != {m.stem for m in manifests}:
                raise ValueError("Missing indexed snapshot")
    else:
        with closing(sqlite3.connect((ROOT / "catalog.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            results = db.execute("SELECT * FROM measurements ORDER BY protocol,reference_sha256,split,metric,unit,run,arm")
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow([c[0] for c in results.description])
            writer.writerows(results)


if __name__ == "__main__":
    main()
