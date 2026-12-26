"""A separate development review for complete assignments and decimal measurements."""

from .common import GOLD_VERIFICATION_ROOT, read_json
from .prepare_repair_review import ARCHIVE
from .prepare_script_review import build_pack

PACK = "G17_math_boundaries"


def selection() -> list[dict]:
    parents = read_json(ARCHIVE / "source16/selection.json")
    rows = []
    for number, box in enumerate(([0.536, 0.540, 0.634, 0.557], [0.678, 0.556, 0.724, 0.571])):
        source = parents[8]
        rows.append(
            {
                "slug": source["slug"],
                "file": source["file"],
                "sha256": source["sha256"],
                "page": 4,
                "box": box,
                "kind": "inline",
                "side": "measurement",
                "target": number,
                "prompt": "What distance is printed inside the box? Copy the number and unit only.",
                "detail": (
                    "Include the decimal point if present. Leave out the variable and equals sign. "
                    "Choose Cannot tell if unclear."
                ),
            }
        )
    for number, (left, right) in enumerate(((52, 83), (86, 117), (120, 151), (169, 201))):
        source = parents[4]
        rows.append(
            {
                "slug": source["slug"],
                "file": source["file"],
                "sha256": source["sha256"],
                "page": 6,
                "box": [left / 612, 552 / 792, right / 612, 568 / 792],
                "kind": "inline",
                "side": "assignment",
                "target": number,
                "prompt": "Copy the boxed assignment with both indices and the value. Use the format X_{a}^{7}=30.",
                "detail": (
                    "Use _ for the lower index and ^ for the upper index. The example shows formatting only. "
                    "Omit the final punctuation."
                ),
            }
        )
    return rows


if __name__ == "__main__":
    build_pack(GOLD_VERIFICATION_ROOT / PACK, selection(), PACK, "paper01", "Math boundaries")
