from copy import deepcopy
from typing import Literal

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf.layout import _PageNoteEvidence, _build_vl_style_layout_blocks, _restore_page_note_types
from mineru.backend.analysis.pdf.normalization import _normalize_pdf_model_list
from mineru.backend.analysis.pdf.ocr import _build_ocr_det_type_and_mfr_enable
from mineru.backend.analysis.pdf.text.content import _apply_block_content_and_line_metadata
from mineru.backend.analysis.pdf.window import _prepare_window_result, _ProcessingWindow, _WindowInputs


def _page() -> list[dict]:
    return [
        {"type": "text", "bbox": [0.1, 0.6, 0.9, 0.74], "content": "Body"},
        {"type": "text", "bbox": [0.1, 0.76, 0.9, 0.85], "content": "Acknowledgements"},
        {"type": "text", "bbox": [0.1, 0.85, 0.9, 0.88], "content": "Correspondence"},
        {"type": "text", "bbox": [0.2, 0.89, 0.8, 0.91], "content": "Copyright"},
        {"type": "page_number", "bbox": [0.49, 0.92, 0.51, 0.94], "content": "1"},
    ]


@pytest.mark.parametrize("mode", ["txt", "ocr"])
@pytest.mark.parametrize("footer_label", ["footer", "footer_image"])
def test_prepare_notes_before_text_extraction(mode: Literal["txt", "ocr"], footer_label: str) -> None:
    page = _page()
    labels = ["text", "footnote", "footnote", footer_label, "number"]
    raw = [{"label": label, "bbox": [x * 1000 for x in b["bbox"]]} for label, b in zip(labels, page, strict=True)]
    with Image.new("RGB", (1000, 1000)) as image:
        layout = _build_vl_style_layout_blocks([raw], [image], include_footer_images=False)
        state = _WindowInputs(
            _ProcessingWindow(0, 1, 0, 0), [], [], [image], [np.asarray(image)], [raw], layout, [], [[]], [None]
        )
        try:
            result = _prepare_window_result(state, [page], effort="xhigh", parse_mode=mode)
            roles = [b["type"] for b in result[0]]
            assert roles == [
                "text",
                "page_footnote",
                "page_footnote",
                "footer" if footer_label == "footer" else "text",
                "page_number",
            ]
            targets, _ = _build_ocr_det_type_and_mfr_enable(mode, "xhigh")
            assert (roles[1] in targets) == (mode == "txt")
            _apply_block_content_and_line_metadata(result[0], {}, image.size)
            result[0][1]["content"] = ""
            _normalize_pdf_model_list(result)
            assert len(result[0]) == 4
            assert all("_restored_page_note" not in b for b in result[0])
            assert all("lines" not in b for b in result[0] if b["type"] in ("footer", "page_footnote"))
            assert page[1]["type"] == "text"
        finally:
            state.close()


@pytest.mark.parametrize("role", ["footer", "page_footnote"])
def test_isolated_body_line_stays_visible(role: str) -> None:
    page = _page()
    layout = [dict(block, type=role) for block in (page[0], page[3])]
    _restore_page_note_types(page, layout)
    assert page == _page()


@pytest.mark.parametrize("bbox", [None, [0, 0, 1], [0, 0.85, 1, 0.75], [0, float("nan"), 1, 0.88], [0, 0.85, "x", 0.88]])
def test_malformed_or_missing_layout_evidence(bbox: list | None) -> None:
    page = _page()
    _restore_page_note_types(page, [{"type": "page_footnote", "bbox": bbox}, {"bbox": page[1]["bbox"]}])
    assert page == _page()


@pytest.mark.parametrize("conflict", ["partial", "local", "vlm"])
def test_ambiguous_note_does_not_support_a_cluster(conflict: str) -> None:
    page = _page()
    layout = [dict(block, type="page_footnote") for block in page[1:3]]
    if conflict == "partial":
        layout[0]["bbox"] = [0.1, 0.8, 0.9, 0.85]
    elif conflict == "local":
        layout.append(dict(layout[0], type="footer"))
    else:
        page.append(dict(page[1], type="image"))
    original = deepcopy(page)
    _restore_page_note_types(page, layout)
    assert page == original


def test_left_column_note_requires_a_footer_after_it() -> None:
    page = [
        {"type": "text", "bbox": [0.51, 0.75, 0.92, 0.83]},
        {"type": "text", "bbox": [0.08, 0.79, 0.48, 0.83]},
        {"type": "footer", "bbox": [0.4, 0.85, 0.9, 0.87]},
    ]
    layout = [dict(page[1], type="page_footnote")]
    _restore_page_note_types(page[:2], layout)
    assert page[1]["type"] == "text"
    _restore_page_note_types(page, layout)
    assert page[1]["type"] == "page_footnote"


def test_aligned_bottom_body_paragraphs_without_note_evidence_stay_text() -> None:
    page = [
        {"type": "text", "bbox": [0.1, 0.40, 0.9, 0.74], "content": "Main body paragraph."},
        {"type": "text", "bbox": [0.1, 0.76, 0.9, 0.84], "content": "Second ordinary body paragraph."},
        {"type": "text", "bbox": [0.1, 0.85, 0.9, 0.91], "content": "Third ordinary body paragraph."},
        {"type": "page_number", "bbox": [0.49, 0.93, 0.51, 0.95], "content": "1"},
    ]
    layout = [dict(page[1], type="page_footnote"), dict(page[2], type="page_footnote")]
    _restore_page_note_types(page, layout)
    assert [b["type"] for b in page] == ["text", "text", "text", "page_number"]


def test_stacked_footnote_cluster_at_end_of_page_restores_all_members() -> None:
    page = [
        {"type": "text", "bbox": [0.1, 0.40, 0.9, 0.74], "content": "Main body."},
        {"type": "text", "bbox": [0.1, 0.80, 0.9, 0.84], "content": "1 First note text."},
        {"type": "text", "bbox": [0.1, 0.85, 0.9, 0.88], "content": "2 Second note text."},
    ]
    layout = [dict(page[1], type="page_footnote"), dict(page[2], type="page_footnote")]
    _restore_page_note_types(page, layout)
    assert [b["type"] for b in page] == ["text", "page_footnote", "page_footnote"]


@pytest.mark.parametrize("cue", ["marker", "rule", "font", "none"])
def test_single_footnote_requires_independent_evidence(cue: str) -> None:
    content = "1 Author email: a@example.org" if cue == "marker" else "Ordinary bottom paragraph."
    page = [
        {"type": "text", "bbox": [0.1, 0.40, 0.9, 0.74], "content": "Main body."},
        {"type": "text", "bbox": [0.1, 0.82, 0.9, 0.88], "content": content},
        {"type": "page_number", "bbox": [0.49, 0.93, 0.51, 0.95], "content": "1"},
    ]
    layout = [dict(page[1], type="page_footnote")]
    evidence = None
    if cue == "rule":
        evidence = _PageNoteEvidence(horizontal_rules=((0.1, 0.805, 0.3, 0.806),))
    elif cue == "font":
        evidence = _PageNoteEvidence(body_char_height=0.012, note_char_heights={1: 0.009})
    _restore_page_note_types(page, layout, evidence=evidence)
    assert page[1]["type"] == ("text" if cue == "none" else "page_footnote")


def test_returns_left_note_and_candidate_footer_are_order_independent() -> None:
    page = [
        {"type": "text", "bbox": [0.51, 0.78, 0.92, 0.86]},
        {"type": "text", "bbox": [0.08, 0.82, 0.48, 0.86]},
        {"type": "text", "bbox": [0.25, 0.885, 0.75, 0.905]},
        {"type": "page_number", "bbox": [0.49, 0.92, 0.51, 0.94]},
    ]
    layout = [dict(page[1], type="page_footnote"), dict(page[2], type="footer")]
    _restore_page_note_types(page, layout)
    assert [b["type"] for b in page] == ["text", "page_footnote", "footer", "page_number"]
