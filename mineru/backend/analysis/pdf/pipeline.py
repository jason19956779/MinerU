# Copyright (c) Opendatalab. All rights reserved.
"""PDF 分析的文档级生命周期与领域阶段编排。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from docvortex.document.pdf import PDFDocument
from loguru import logger

from ....config import VlmConfig
from ....model.runtime.execution import acquire_document, release_document
from ....model.runtime.memory import clean_memory, trim_process_heap
from ....model.runtime.ownership import runtime_document_scope
from ....model.vlm.client import get_vlm_predictor
from ....model.vlm.contracts import VlmPredictor
from ....utils.async_utils import run_sync
from ....utils.timing import stage_timer
from ..contracts import AnalysisResult, AnalyzeEffort, ParseMode, ResolvedParseMode
from .normalization import _normalize_pdf_model_list
from .window import aio_process_pdf_windows, process_pdf_windows

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext


_SUPPORTED_PDF_EFFORTS = {"flash", "medium", "high", "xhigh", "hybrid"}


def _per_page_regime_enabled() -> bool:
    """判断是否启用 Hybrid 模式下的逐页 txt/ocr 路由开关。"""
    import os

    raw = os.getenv("MINERU_PER_PAGE_REGIME", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


@dataclass
class _PDFAnalysis:
    """显式持有准备阶段部分完成时的资源，保证取消和初始化错误也能清理。"""

    document: PDFDocument | None = None
    hybrid_model: HybridLocalModelContext | None = None
    predictor: VlmPredictor | None = None
    parse_mode: ResolvedParseMode = "txt"
    page_modes: list[ResolvedParseMode] | None = None
    flash_txt_mode: bool = False


def _prepare_analysis(
    state: _PDFAnalysis,
    file_bytes: bytes,
    effort: AnalyzeEffort,
    parse_mode: ParseMode,
    vlm_config: VlmConfig | None,
) -> None:
    """创建 PDF、解析模式和模型，所有阶段共享同一文档级资源状态。"""
    import os

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if effort not in _SUPPORTED_PDF_EFFORTS:
        raise ValueError(f"Unsupported analyze effort: {effort}")
    if effort == "hybrid":
        from ....model.registry import require_sat_files

        require_sat_files()
    state.document = PDFDocument(file_bytes)
    auto_mode = parse_mode == "auto"
    if auto_mode:
        parse_mode = state.document.classify()
    if parse_mode not in ["txt", "ocr"]:
        raise ValueError(f"parse_mode {parse_mode} is not supported")
    state.parse_mode = cast(ResolvedParseMode, parse_mode)
    if auto_mode and effort == "hybrid" and _per_page_regime_enabled():
        raw_modes = state.document.classify_pages(document_mode=state.parse_mode)
        state.page_modes = cast(list[ResolvedParseMode], list(raw_modes))
        if len(set(state.page_modes)) > 1:
            state.parse_mode = "txt" if state.page_modes.count("txt") >= state.page_modes.count("ocr") else "ocr"
    state.flash_txt_mode = effort == "flash" and state.parse_mode == "txt"
    if not state.flash_txt_mode:
        from ....model.runtime.hybrid import HybridLocalModelContextSingleton

        state.hybrid_model = HybridLocalModelContextSingleton().get_model()
        acquire_document(state.hybrid_model.device)
        if effort in {"high", "xhigh", "hybrid"}:
            state.predictor, _backend = get_vlm_predictor(vlm_config)


def _close_analysis(state: _PDFAnalysis) -> None:
    """先释放文档，最后一份相关文档退出后再回收共享设备缓存。"""
    try:
        if state.document is not None:
            state.document.close()
    finally:
        try:
            if state.hybrid_model is not None:
                release_document(state.hybrid_model.device, clean_memory)
        finally:
            trim_process_heap()


def analyze_pdf(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = False,
    vlm_config: VlmConfig | None = None,
) -> AnalysisResult:
    """使用共享资源生命周期与同步窗口编排生产 PDF 模型结果。"""
    with runtime_document_scope():
        state = _PDFAnalysis()
        try:
            with stage_timer("pdf.prepare"):
                _prepare_analysis(state, file_bytes, effort, parse_mode, vlm_config)
            infer_started_at = time.perf_counter()
            if effort == "hybrid":
                from .hybrid_candidate import process_hybrid_pdf_pages

                assert state.document is not None and state.hybrid_model is not None and state.predictor is not None
                model_list = process_hybrid_pdf_pages(
                    file_bytes,
                    state.document,
                    parse_mode=state.parse_mode,
                    page_modes=state.page_modes,
                    image_analysis=image_analysis,
                    hybrid_model=state.hybrid_model,
                    vlm_predictor=state.predictor,
                )
            else:
                model_list = process_pdf_windows(
                    file_bytes,
                    state.document,
                    effort=effort,
                    parse_mode=state.parse_mode,
                    image_analysis=image_analysis,
                    flash_txt_mode=state.flash_txt_mode,
                    hybrid_model=state.hybrid_model,
                    vlm_predictor=state.predictor,
                )
            result = _build_pdf_analysis_result(state, model_list, effort, infer_started_at)
        finally:
            with stage_timer("pdf.cleanup"):
                _close_analysis(state)
        return result


async def aio_analyze_pdf(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = False,
    vlm_config: VlmConfig | None = None,
) -> AnalysisResult:
    """原生异步调度 VLM；同步准备、回填与清理使用取消安全的线程边界。"""
    with runtime_document_scope():
        state = _PDFAnalysis()
        try:
            await run_sync(_prepare_analysis, state, file_bytes, effort, parse_mode, vlm_config)
            if state.document is None or state.hybrid_model is None or state.predictor is None:
                raise ValueError("Native async PDF analysis requires a high/xhigh VLM pipeline")
            infer_started_at = time.perf_counter()
            if effort == "hybrid":
                from .hybrid_candidate import aio_process_hybrid_pdf_pages

                model_list = await aio_process_hybrid_pdf_pages(
                    file_bytes,
                    state.document,
                    parse_mode=state.parse_mode,
                    page_modes=state.page_modes,
                    image_analysis=image_analysis,
                    hybrid_model=state.hybrid_model,
                    vlm_predictor=state.predictor,
                )
            else:
                model_list = await aio_process_pdf_windows(
                    file_bytes,
                    state.document,
                    effort=effort,
                    parse_mode=state.parse_mode,
                    image_analysis=image_analysis,
                    hybrid_model=state.hybrid_model,
                    vlm_predictor=state.predictor,
                )
            result = await run_sync(_build_pdf_analysis_result, state, model_list, effort, infer_started_at)
        finally:
            await run_sync(_close_analysis, state)
        return result


def _build_pdf_analysis_result(
    state: _PDFAnalysis, model_list: list, effort: AnalyzeEffort, started_at: float
) -> AnalysisResult:
    """规范化模型结果，并在关闭现有 PDF 之前汇集各档位页面几何与裁图方向。"""
    from docvortex.document.pdf.layout import (
        attach_layout_image_rotations,
        attach_layout_render_options,
        extract_layout_geometry,
    )

    from .images import get_load_images_auto_upscale, get_load_images_dpi, get_load_images_max_upscale_dpi

    assert state.document is not None
    # 规范化会删除 angle 并过滤无效块，先按对象保存裁图方向，再按最终索引登记。
    angles = {id(block): block.get("angle", 0) for page in model_list for block in page}
    _normalize_pdf_model_list(model_list)
    elapsed = time.perf_counter() - started_at
    with stage_timer("pdf.geometry"):
        geometry, diagnostics = extract_layout_geometry(state.document, None)
    rotation_pages = [[{**block, "angle": angles.get(id(block), 0)} for block in page] for page in model_list]
    attach_layout_image_rotations(geometry, rotation_pages, None)
    attach_layout_render_options(
        geometry,
        dpi=get_load_images_dpi(),
        auto_upscale=get_load_images_auto_upscale(),
        max_upscale_dpi=get_load_images_max_upscale_dpi(),
    )
    for diagnostic in diagnostics:
        logger.warning("{}: {}", diagnostic.code, diagnostic.message)
    page_containers: dict[int, list[list[float]]] | None = None
    if effort == "hybrid":
        txt_indices = (
            [i for i, m in enumerate(state.page_modes) if m == "txt"]
            if state.page_modes is not None
            else (list(range(len(model_list))) if state.parse_mode == "txt" else [])
        )
        if txt_indices:
            from docvortex.document.pdf.layout import extract_shaded_container_rects

            page_containers = extract_shaded_container_rects(state.document, txt_indices)
    return AnalysisResult(model_list, effort, state.parse_mode, elapsed, geometry, page_containers, state.page_modes)


__all__ = ["analyze_pdf", "aio_analyze_pdf"]
