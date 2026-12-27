# Copyright (c) Opendatalab. All rights reserved.
"""表外行内切片的 VLM 文本识别准备、定界符校验及局部 MFR 回退。"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from ....model.vlm.text_recognition import TextRecognitionResult, raise_unrecoverable_text_error
from ....utils.timing import stage_timer
from .constants import BATCH_RATIO, MFR_BASE_BATCH_SIZE
from .formulas import _build_formula_inputs, _normalize_hybrid_formula_bbox
from .tables import _build_table_external_mfr_inputs

if TYPE_CHECKING:
    from PIL.Image import Image

    from ....model.runtime.hybrid import HybridLocalModelContext

_DELIMITER = re.compile(r"\\[()\[\]]")
_TEXT_DOLLAR_ESCAPE = re.compile(r"(?<!\\)(?P<pairs>(?:\\\\)*)\\\$")
_LEFT_RE = re.compile(r"(?<!\\)(?:\\\\)*\\left\b")
_RIGHT_RE = re.compile(r"(?<!\\)(?:\\\\)*\\right\b")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)(?:\\\\)*\$")
_EMPTY_MACRO_RE = re.compile(r"\\(?:mathcal|mathrm|text|operatorname)\{\s*\}")
_CMD_SPACE_BRACE_RE = re.compile(r"(\\(?:text|mathrm|mathbf|mathit|mathcal|operatorname))\s+\{")
_SINGLE_LETTER_SEQ_RE = re.compile(r"\{([A-Za-z](?: [A-Za-z])+)\}")
_SPACED_DEC_DOT_L_RE = re.compile(r"(\d)\s+\.")
_SPACED_DEC_DOT_R_RE = re.compile(r"\.\s+(\d)")
_SPACED_SINGLE_DIGITS_RE = re.compile(r"(?<![A-Za-z\\])(\d)\s+(?=\d(?![A-Za-z]))")
_INLINE_MATH_SEGMENT_RE = re.compile(r"\\\((.*?)\\\)", re.DOTALL)
_SELF_SUBSET_RE = re.compile(r"(\\[A-Za-z]+\{[A-Za-z]\}_[A-Za-z])\s*\\subseteq\s*\1(?![A-Za-z0-9_])")
_SPACED_MACRO_LETTERS_RE = re.compile(
    r"\\(mathrm|text|mathbf|mathit|operatorname)\{([A-Za-z](?: [A-Za-z]){2,})\}"
)
_MATHRM_SINGLE_PAREN_RE = re.compile(r"(\\mathrm\{[A-Za-z]\})\s+\(")
_PLAIN_NORM_BAR_RE = re.compile(r"\|\s*(?:[·•.]|[A-Za-z](?:_[A-Za-z0-9]+)?)\s*\|")
_PLAIN_MATH_OP_CHARS: frozenset[str] = frozenset("∈∉⊆⊇⊂⊃∪∩∀∃∑∏∫→↦⇒≤≥≠≈±")
_TRAILING_DOT_KEEP_RE = re.compile(r"(?:\\[cl]?dots|\d)\.$")
_HIGH_RISK_INLINE_CHARS: frozenset[str] = frozenset("∈∉⊆⊇⊂⊃∪∩∀∃→↦⇒⊕⊗∣∥⟨⟩∑∏∫ΛΘℓ")
_MATRIX_ENV_SPLIT_RE = re.compile(
    r"(\\begin\{(?:[pbvBV]?matrix|smallmatrix|array|cases)\}.*?\\end\{(?:[pbvBV]?matrix|smallmatrix|array|cases)\})",
    re.DOTALL,
)
_FRAC_SPACE_BRACE_RE = re.compile(r"(\\(?:d|t)?frac)\s+\{")


def despace_display_latex_enabled() -> bool:
    """判断是否启用行间公式去空格开关（MINERU_DESPACE_DISPLAY_EQUATIONS）。"""
    raw = os.getenv("MINERU_DESPACE_DISPLAY_EQUATIONS")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def despace_display_latex(raw: str) -> str:
    """折叠行间 LaTeX 中的 UniMERNet 多余空格，同时保留矩阵/数组/cases 中的独立数字。"""
    if not raw or not raw.strip():
        return raw
    parts = _MATRIX_ENV_SPLIT_RE.split(raw)
    out: list[str] = []
    for idx, chunk in enumerate(parts):
        if not chunk:
            continue
        is_matrix = idx % 2 == 1
        s = _CMD_SPACE_BRACE_RE.sub(r"\1{", chunk)
        s = _FRAC_SPACE_BRACE_RE.sub(r"\1{", s)
        prev = None
        while prev != s:
            prev = s
            s = s.replace("_ {", "_{").replace("^ {", "^{")
            if not is_matrix:
                s = s.replace("{ ", "{").replace(" }", "}")
                s = re.sub(r"\s+([_^])", r"\1", s)
                s = _SINGLE_LETTER_SEQ_RE.sub(lambda m: "{" + m.group(1).replace(" ", "") + "}", s)
        if is_matrix:
            s = re.sub(r"(\d)\s+\.(?=\s*\d)", r"\1.", s)
            s = re.sub(r"(\d\.)\s+(\d)", r"\1\2", s)
        else:
            s = _SPACED_DEC_DOT_L_RE.sub(r"\1.", s)
            s = _SPACED_DEC_DOT_R_RE.sub(r".\1", s)
            prev = None
            while prev != s:
                prev = s
                s = _SPACED_SINGLE_DIGITS_RE.sub(r"\1", s)
            s = _SPACED_MACRO_LETTERS_RE.sub(lambda m: f"\\{m.group(1)}{{{m.group(2).replace(' ', '')}}}", s)
        out.append(s)
    return "".join(out)


def exp_inline_mode() -> str:
    """返回当前行内识别模式（默认 arm_c_v2，可通过环境变量关闭）。"""
    raw = os.getenv("MINERU_EXP_INLINE_MODE")
    if raw is None or not raw.strip():
        return "arm_c_v2"
    mode = raw.strip().lower()
    if mode in {"0", "off", "false", "no", "none", "disabled"}:
        return ""
    return mode if mode in {"arm_a", "arm_b", "arm_c", "arm_c_v2"} else ""


def _balanced_braces(expr: str) -> bool:
    """检查行内 LaTeX 字符串中的花括号是否成对平衡。"""
    depth = 0
    escaped = False
    for ch in expr:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def despace_unimernet_latex(raw: str) -> str:
    """折叠 VLM 公式提示词输出的 UniMERNet 风格符号空格。"""
    s = raw.strip()
    if (s.startswith(r"\[") and s.endswith(r"\]")) or (s.startswith(r"\(") and s.endswith(r"\)")):
        s = s[2:-2].strip()
    elif s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    s = _CMD_SPACE_BRACE_RE.sub(r"\1{", s)
    prev = None
    while prev != s:
        prev = s
        s = s.replace("_ {", "_{").replace("^ {", "^{").replace("{ ", "{").replace(" }", "}")
        s = re.sub(r"\s+([_^])", r"\1", s)
        s = _SINGLE_LETTER_SEQ_RE.sub(lambda m: "{" + m.group(1).replace(" ", "") + "}", s)
    s = _SPACED_DEC_DOT_L_RE.sub(r"\1.", s)
    s = _SPACED_DEC_DOT_R_RE.sub(r".\1", s)
    prev = None
    while prev != s:
        prev = s
        s = _SPACED_SINGLE_DIGITS_RE.sub(r"\1", s)
    s = re.sub(r"(?<![\\A-Za-z])([A-Za-z])\s+\(", r"\1(", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\[\s+", "[", s)
    s = re.sub(r"\s+\]", "]", s)
    s = re.sub(r"\s+([,;:.])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def normalize_inline_text_strict(text: str | None) -> str:
    r"""严格校验行内 VLM 输出的分隔符、花括号、\left/\right、裸 $ 和空宏完整性。"""
    normalized = normalize_inline_text(text)
    for match in _INLINE_MATH_SEGMENT_RE.finditer(normalized):
        expr = match.group(1)
        if not _balanced_braces(expr):
            raise ValueError("unbalanced braces in inline VLM response")
        if len(_LEFT_RE.findall(expr)) != len(_RIGHT_RE.findall(expr)):
            raise ValueError("unmatched \\left/\\right in inline VLM response")
        if _UNESCAPED_DOLLAR_RE.search(expr) is not None:
            raise ValueError("unescaped $ inside inline VLM math")
        if _EMPTY_MACRO_RE.search(expr) is not None:
            raise ValueError("empty LaTeX macro in inline VLM response")
    if _SELF_SUBSET_RE.search(normalized) is not None:
        raise ValueError("suspicious self-subset in inline VLM response")
    return normalized


def is_high_risk_inline_output(output: TextRecognitionResult) -> bool:
    """判断批量文本识别返回的行内响应是否未通过严格数学校验。"""
    if not isinstance(output, str):
        return False
    try:
        normalize_inline_text_strict(output)
    except ValueError:
        return True
    return False


def repair_spaced_inline_macros(text: str) -> str:
    r"""仅在 \(...\) 段内折叠 LaTeX 文本或字体宏中的单字母间距。"""
    if not text or r"\(" not in text:
        return text

    def _fix_segment(match: re.Match[str]) -> str:
        """修复单个行内数学匹配段中的分散宏字母。"""
        expr = match.group(1)
        fixed = _SPACED_MACRO_LETTERS_RE.sub(lambda m: f"\\{m.group(1)}{{{m.group(2).replace(' ', '')}}}", expr)
        return f"\\({fixed}\\)"

    return _INLINE_MATH_SEGMENT_RE.sub(_fix_segment, text)


def wrap_despaced_inline_v2(raw: str) -> str:
    r"""对 VLM 公式输出去空格、修复 \mathrm{F}( 间距并将末尾标点移出 \(...\)。"""
    cleaned = despace_unimernet_latex(raw)
    if not cleaned:
        return ""
    cleaned = _MATHRM_SINGLE_PAREN_RE.sub(r"\1(", cleaned)
    trailing = ""
    if cleaned[-1] in ",;:" or (cleaned[-1] == "." and _TRAILING_DOT_KEEP_RE.search(cleaned) is None):
        trailing = cleaned[-1]
        cleaned = cleaned[:-1].rstrip()
    if not cleaned:
        return trailing
    return rf"\({cleaned}\){trailing}"


def is_high_risk_inline_output_v2(output: TextRecognitionResult, native_text: str = "") -> bool:
    """判断输出是否存在严格数学错误或未加分隔符的纯文本公式乱码。"""
    if not isinstance(output, str):
        return False
    if is_high_risk_inline_output(output):
        return True
    if r"\(" in output:
        return False
    if _PLAIN_NORM_BAR_RE.search(output) is not None:
        return True
    if any(ch in _PLAIN_MATH_OP_CHARS for ch in output):
        return True
    return crop_has_high_risk_native_chars(native_text) and any(ch.isalnum() for ch in output)


def crop_has_high_risk_native_chars(native_text: str) -> bool:
    """判断行内裁剪框内的原生 PDF 字形是否含高密度算符或上下标符号。"""
    if not native_text:
        return False
    for ch in native_text:
        if ch in _HIGH_RISK_INLINE_CHARS or 0x1D400 <= ord(ch) <= 0x1D7FF:
            return True
    return False


@dataclass
class _InlineCrop:
    """显式保存切片在窗口内的落点，不用识别文本反查公式。"""

    page_index: int
    formula_index: int
    image: Image


@dataclass
class InlineRecognitionBatch:
    """窗口拥有公式副本和切片资源；原始 MFD 继续独立服务 OCR 遮罩。"""

    formulas: list[list[dict[str, Any]]]
    crops: list[_InlineCrop] = field(default_factory=list)

    @property
    def images(self) -> list[Image]:
        """按稳定任务顺序交付图片，不向模型传递页面资源或裸 PDF 句柄。"""
        return [crop.image for crop in self.crops]

    def close(self) -> None:
        """在识别及回填退出后关闭当前窗口持有的全部切片。"""
        for crop in self.crops:
            crop.image.close()
        self.crops.clear()


def prepare_inline_recognition(
    images_layout_res: list[list[dict[str, Any]]],
    model_list: list[list[dict[str, Any]]],
    images: list[Image],
) -> InlineRecognitionBatch:
    """依据最终表格归属选框，按现有 MFR 的取整和裁边规则创建独立切片。"""
    if not (len(images_layout_res) == len(model_list) == len(images)):
        raise ValueError("Inline recognition page count mismatch")
    inputs = _build_table_external_mfr_inputs(
        _build_formula_inputs(images_layout_res), model_list, [image.size for image in images]
    )
    batch = InlineRecognitionBatch([[] for _ in images])
    try:
        for page_index, (formulas, image) in enumerate(zip(inputs, images, strict=True)):
            for formula in formulas:
                bbox = _normalize_hybrid_formula_bbox(formula.get("bbox"))
                if bbox is None:
                    continue
                x0, y0, x1, y1 = bbox
                box = (
                    max(0, min(image.width, math.floor(x0))),
                    max(0, min(image.height, math.floor(y0))),
                    max(0, min(image.width, math.ceil(x1))),
                    max(0, min(image.height, math.ceil(y1))),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                crop = image.crop(box)
                batch.crops.append(_InlineCrop(page_index, len(batch.formulas[page_index]), crop))
                batch.formulas[page_index].append(formula)
        return batch
    except BaseException:
        batch.close()
        raise


def _unescape_text_dollars(text: str) -> str:
    """仅解除 VLM 普通文本中美元前的单层转义，保留成对反斜杠和其他命令。"""
    return _TEXT_DOLLAR_ESCAPE.sub(r"\g<pairs>$", text)


def normalize_inline_text(text: str | None) -> str:
    """规范公式定界符和公式外的美元转义，拒绝空或残缺响应。"""
    if text is None or not text.strip() or text.strip() == "[Non-Text]":
        raise ValueError("empty VLM inline response")
    parts: list[str] = []
    cursor = 0
    opening: re.Match[str] | None = None
    for match in _DELIMITER.finditer(text):
        # 偶数个连续反斜杠表示转义文字，不作为公式边界。
        preceding = match.start() - 1
        while preceding >= 0 and text[preceding] == "\\":
            preceding -= 1
        if (match.start() - preceding - 1) % 2:
            continue
        token = match.group()
        if token in {r"\(", r"\["}:
            if opening is not None:
                raise ValueError("nested VLM inline delimiter")
            opening = match
        else:
            expected = {r"\)": r"\(", r"\]": r"\["}[token]
            if opening is None or opening.group() != expected:
                raise ValueError("unmatched VLM inline delimiter")
            latex = text[opening.end() : match.start()].strip()
            if not latex:
                raise ValueError("empty VLM inline formula")
            parts.extend((_unescape_text_dollars(text[cursor : opening.start()]), f"\\({latex}\\)"))
            cursor = match.end()
            opening = None
    if opening is not None:
        raise ValueError("unclosed VLM inline delimiter")
    parts.append(_unescape_text_dollars(text[cursor:]))
    return "".join(parts).strip()


def finish_inline_recognition(
    batch: InlineRecognitionBatch,
    outputs: list[TextRecognitionResult],
    context: HybridLocalModelContext,
    np_images: list[np.ndarray],
    *,
    page_offset: int,
) -> list[list[dict[str, Any]]]:
    """在本地模型锁内仅对失败片段合批回退，任何二次失败均显式终止。"""
    if len(outputs) != len(batch.crops):
        raise ValueError(f"Inline recognition count mismatch: inputs={len(batch.crops)}, outputs={len(outputs)}")
    fallback_inputs: list[list[dict[str, Any]]] = [[] for _ in batch.formulas]
    failed_crops: list[list[_InlineCrop]] = [[] for _ in batch.formulas]
    mode = exp_inline_mode()
    normalizer = normalize_inline_text_strict if mode in {"arm_a", "arm_b", "arm_c", "arm_c_v2"} else normalize_inline_text
    for crop, output in zip(batch.crops, outputs, strict=True):
        formula = batch.formulas[crop.page_index][crop.formula_index]
        try:
            if isinstance(output, Exception):
                raise_unrecoverable_text_error(output)
                raise output
            content = normalizer(output)
        except Exception as error:
            raise_unrecoverable_text_error(error)
            logger.warning(
                "Inline VLM fallback to MFR: page={}, formula_index={}, bbox={}, reason={}: {}",
                page_offset + crop.page_index + 1,
                crop.formula_index,
                formula["bbox"],
                type(error).__name__,
                error,
            )
            fallback_inputs[crop.page_index].append(dict(formula))
            failed_crops[crop.page_index].append(crop)
        else:
            formula["content"] = content
            formula["content_format"] = "text_with_inline_math"
    fallback_count = sum(len(page) for page in failed_crops)
    if fallback_count:
        with stage_timer("pdf.inline_mfr_fallback"):
            fallback_results = context.mfr_model.batch_predict(
                fallback_inputs,
                np_images,
                batch_size=BATCH_RATIO * MFR_BASE_BATCH_SIZE,
                interline_enable=False,
            )
        if len(fallback_results) != len(failed_crops):
            raise ValueError("Inline MFR fallback page count mismatch")
        for crops, results in zip(failed_crops, fallback_results, strict=True):
            if len(crops) != len(results):
                raise ValueError("Inline MFR fallback result count mismatch")
            for crop, result in zip(crops, results, strict=True):
                formula = batch.formulas[crop.page_index][crop.formula_index]
                if result.get("bbox") != formula["bbox"] or result.get("label") != "inline_formula":
                    raise ValueError("Inline MFR fallback result identity mismatch")
                latex = result.get("latex")
                if not isinstance(latex, str) or not latex.strip():
                    raise ValueError(
                        f"Empty inline MFR fallback: page={page_offset + crop.page_index + 1}, bbox={formula['bbox']}"
                    )
                formula["latex"] = latex.strip()
    if batch.crops:
        logger.info(
            "Inline recognition: total={}, vlm_success={}, mfr_fallback={}",
            len(batch.crops),
            len(batch.crops) - fallback_count,
            fallback_count,
        )
    return batch.formulas


__all__ = [
    "InlineRecognitionBatch",
    "crop_has_high_risk_native_chars",
    "despace_display_latex",
    "despace_display_latex_enabled",
    "despace_unimernet_latex",
    "exp_inline_mode",
    "finish_inline_recognition",
    "is_high_risk_inline_output",
    "is_high_risk_inline_output_v2",
    "normalize_inline_text",
    "normalize_inline_text_strict",
    "prepare_inline_recognition",
    "repair_spaced_inline_macros",
    "wrap_despaced_inline_v2",
]
