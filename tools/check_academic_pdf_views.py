"""Replay the private academic fixtures through the sibling DocVortex research tool."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiment"
PAPER = EXPERIMENT / "paperorchestrator"
DOCVORTEX = ROOT.parent / "DocVortex"
Run = dict[str, Any]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_join(run: Run, target: str, previous: str | None) -> None:
    for branch in ("current", "filtered"):
        actual = run[branch][target]["join"]
        _check(actual == previous, f"{run['input']} {branch} {target} expected {previous}, got {actual}")


def _check_captions(run: Run, owners: set[str]) -> None:
    linked = []
    for key, block in run["inventory"].items():
        children = block.get("children", [])
        for position, child in enumerate(children):
            link = child["continues_from"]
            if link is None or not child["type"].endswith("_caption"):
                continue
            linked.append(key)
            lead = link["child_index"]
            _check(
                f"{link['page_idx']}/{link['block_index']}" == key
                and 0 <= lead < position
                and children[lead]["type"].endswith("_caption")
                and children[lead]["bbox"] != child["bbox"],
                f"{run['input']} invalid caption pair at {key}",
            )
    _check(sorted(linked) == sorted(owners), f"{run['input']} unexpected caption owners {linked}")


def check_runs(runs: list[Run]) -> None:
    advanced, ocr, txt, six_a, six_s, sci, names, article = runs
    for run in runs:
        _check(not run["changed_links"], f"{run['input']} review changed links {run['changed_links']}")
        roles = run["roles"]
        _check(not roles["changed_links"], f"{run['input']} role assignment changed body joins")
        changed = {
            k
            for k in run["inventory"].keys() | roles["inventory"].keys()
            if run["inventory"].get(k) != roles["inventory"].get(k)
        }
        moved = {"14/5", "14/6"} if run is article else set()
        allowed = moved | {"14/1"} if run is article else set()
        _check(changed == allowed, f"{run['input']} review projected changes {changed}")
        _check(set(roles["body"]) == set(run["filtered"]) - moved, f"{run['input']} body membership")
        expected = {key: {"current": None, "proposed": "14/1"} for key in moved}
        _check(roles["changes"] == expected, f"{run['input']} unexpected ownership decisions")
    for six in (six_a, six_s):
        _check_captions(six, {"5/3"})
    _check_captions(advanced, {"12/2", "14/2"})
    _check_join(advanced, "14/5", "13/12")
    for standard in (ocr, txt):
        _check_captions(standard, {"12/3", "14/4"})
        _check_join(standard, "14/7", "13/12")
        (trial,) = standard["ownership_trials"]
        _check(trial["source"] == "14/6" and trial["as_body"]["join"] == "13/12", "Missing caption interference")
    for target, prior in (("1/0", "0/11"), ("5/7", "5/6"), ("6/4", "5/12"), ("6/8", "6/5")):
        _check_join(sci, target, prior)
    (side,) = sci["ownership_trials"]
    _check(
        side["owner"] == "6/6" and side["source"] == "6/7" and side["effects"][0]["as_body"]["join"] is None,
        "Missing Table 4 interference",
    )
    _check_join(names, "14/4", "13/5")
    _check({"source": "4/1/1", "reason": "multiple_labels"} in sci["roles"]["alerts"], "Missing SciFig segmentation warning")
    _check_captions(article, {"2/0", "3/4", "5/0", "7/1", "13/12"})
    _check_join(article, "4/1", "2/7")
    _check_join(article, "6/1", None)
    _check_join(article, "12/1", "11/13")
    candidate = article["roles"]["inventory"]
    children = candidate["14/1"]["children"]
    _check(len(children) == 3, "Expected a figure and two caption fragments")
    for child, source in zip(children[1:], ("14/5", "14/6"), strict=True):
        _check(
            child["type"] == "image_caption" and child["bbox"] == article["inventory"][source]["bbox"],
            f"Extended Data Fig. 2 lost source geometry for {source}",
        )
    _check(children[2]["continues_from"] == {"page_idx": 14, "block_index": 1, "child_index": 1}, "Wrong caption predecessor")
    for page in (8, 10, 12, 14):
        _check(article["inventory"][f"{page}/0"]["role"] == "header", f"Running head on page index {page}")


def main() -> None:
    inputs = [
        PAPER / f"{prefix}-pages.json"
        for prefix in (
            "before-advanced-txt",
            "before-standard-ocr",
            "before-standard-txt",
            "six-before-advanced-txt",
            "six-before-standard-txt",
            "scifig-before-standard-txt",
            "scifig-14-15-before-standard-txt",
        )
    ]
    inputs.append(EXPERIMENT / "reimagining-1211-233051" / "standard-before-paragraphs.json")
    output = EXPERIMENT / f"pdf-views-{uuid4().hex}.json"
    print(output, flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(DOCVORTEX), env.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, "-B", "-m", "tools.replay_pdf_roles", *map(str, inputs), "--output", str(output)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    report = json.loads(output.read_bytes())
    check_runs(report["runs"])
    print(f"Verified {len(inputs)} captures with DocVortex {report['docvortex']}")


if __name__ == "__main__":
    main()
