# Copyright (c) Opendatalab. All rights reserved.
"""统一 PDF、EPUB、HTML、OFD、CSV/TSV 与 Office/RTF 文档分析的稳定公共门面。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from docvortex.document.contracts import HtmlSourceContext
from docvortex.schema import DocumentMetadata, DocumentProperties, Producer
from loguru import logger

from ..config import VlmConfig, get_config
from ..integrations.docvortex import build_metadata, read_source_properties
from ..types import FILE_SUFFIXES, FileSuffix, MiddleJson, ModelJson
from ..utils.async_utils import run_sync
from ..utils.logger import configure_global_log_level
from ..version import __version__ as mineru_version
from .analysis.contracts import AnalysisResult, AnalyzeEffort, OfficeSuffix, ParseMode

_SUPPORTED_ANALYZE_EFFORTS = {"flash", "medium", "high", "xhigh", "hybrid"}


def _log_infer_performance(file_suffix: str, page_count: int, elapsed: float) -> None:
    """使用未舍入耗时统一记录 model-list 生产速度。"""
    speed = page_count / elapsed if elapsed > 0 else 0.0
    logger.info(
        f"model_list infer finished, file_suffix={file_suffix}, pages={page_count}, "
        f"cost={elapsed:.6f}s, speed={speed:.3f} page/s"
    )


def doc_analyze(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = False,
    page_index_map: list[int] | None = None,
    file_suffix: FileSuffix = "pdf",
    source_context: HtmlSourceContext | None = None,
    vlm_config: VlmConfig | None = None,
    source_properties: DocumentProperties | None = None,
    pipeline_metadata: dict[str, object] | None = None,
    pdf_audit: dict[str, Any] | None = None,
    layout_pagination: dict[str, Any] | None = None,
) -> tuple[MiddleJson, ModelJson]:
    """生产严格 ModelJson，并在统一边界构造严格 MiddleJson。"""
    configure_global_log_level()
    _validate_analyze(effort, file_suffix, page_index_map)

    if source_properties is None:
        source_properties = read_source_properties(file_bytes, file_suffix, source_context)

    if file_suffix == "pdf":
        from .analysis.pdf.pipeline import analyze_pdf

        result = analyze_pdf(
            file_bytes,
            effort=effort,
            parse_mode=parse_mode,
            image_analysis=image_analysis,
            vlm_config=vlm_config,
        )
    elif file_suffix in ("csv", "tsv"):
        from .analysis.csv import analyze_csv

        result = analyze_csv(file_bytes)
    elif file_suffix == "epub":
        from .analysis.epub import analyze_epub

        result = analyze_epub(file_bytes)
    elif file_suffix == "html":
        from .analysis.html import analyze_html

        result = analyze_html(file_bytes, source_context=source_context)
    elif file_suffix == "mhtml":
        from .analysis.mhtml import analyze_mhtml

        result = analyze_mhtml(file_bytes, source_context=source_context)
    elif file_suffix == "ofd":
        from .analysis.ofd import analyze_ofd

        result = analyze_ofd(file_bytes)
    else:
        from .analysis.office import analyze_office

        result = analyze_office(file_bytes, cast(OfficeSuffix, file_suffix))

    resolved_pdf_audit = _resolve_pdf_audit(file_bytes, page_index_map, pdf_audit) if file_suffix == "pdf" else None
    model_json = _build_model_json(
        result,
        file_suffix,
        page_index_map,
        source_properties,
        pdf_audit=resolved_pdf_audit,
        layout_pagination=layout_pagination,
    )
    from .postprocess.document import model_json_to_middle_json

    mapped_containers = _remap_page_containers(result.page_containers, page_index_map)
    regime_pages = _resolve_regime_pages(result, page_index_map)
    ocr_page_indices = regime_pages[1] if regime_pages is not None else None
    if pipeline_metadata is not None and regime_pages is not None and result.page_modes is not None:
        pipeline_metadata["regime"] = {
            "mode": "mixed" if len(set(result.page_modes)) > 1 else result.parse_mode,
            "document_parse_mode": result.parse_mode,
            "txt_pages": regime_pages[0],
            "ocr_pages": regime_pages[1],
        }
    middle_json = model_json_to_middle_json(
        model_json,
        llm_aided_config=get_config().llm_aided,
        effort=effort,
        page_containers=mapped_containers,
        pipeline_metadata=pipeline_metadata,
        pdf_bytes=file_bytes if file_suffix == "pdf" else None,
        ocr_page_indices=ocr_page_indices,
    )
    if file_suffix == "pdf":
        from docvortex.export import attach_pdf_asset_manifest

        attach_pdf_asset_manifest(middle_json)
    return middle_json, model_json


async def aio_doc_analyze(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = False,
    page_index_map: list[int] | None = None,
    file_suffix: FileSuffix = "pdf",
    source_context: HtmlSourceContext | None = None,
    vlm_config: VlmConfig | None = None,
    source_properties: DocumentProperties | None = None,
    pipeline_metadata: dict[str, object] | None = None,
    pdf_audit: dict[str, Any] | None = None,
    layout_pagination: dict[str, Any] | None = None,
) -> tuple[MiddleJson, ModelJson]:
    """vLLM/HTTP 的 PDF 分析使用原生异步编排，其余路径保持受控线程回退。"""
    configure_global_log_level()
    _validate_analyze(effort, file_suffix, page_index_map)
    native_async = False
    if file_suffix == "pdf" and effort in {"high", "xhigh", "hybrid"}:
        from ..model.vlm.client import uses_native_async_vlm

        native_async = await run_sync(uses_native_async_vlm, vlm_config)
    if not native_async:
        return await run_sync(
            doc_analyze,
            file_bytes=file_bytes,
            effort=effort,
            parse_mode=parse_mode,
            image_analysis=image_analysis,
            page_index_map=page_index_map,
            file_suffix=file_suffix,
            source_context=source_context,
            vlm_config=vlm_config,
            source_properties=source_properties,
            pipeline_metadata=pipeline_metadata,
            pdf_audit=pdf_audit,
            layout_pagination=layout_pagination,
        )
    if source_properties is None:
        source_properties = await run_sync(read_source_properties, file_bytes, file_suffix, source_context)
    from .analysis.pdf.pipeline import aio_analyze_pdf
    from .postprocess.document import aio_model_json_to_middle_json

    result = await aio_analyze_pdf(
        file_bytes,
        effort=effort,
        parse_mode=parse_mode,
        image_analysis=image_analysis,
        vlm_config=vlm_config,
    )
    resolved_pdf_audit = (
        await run_sync(_resolve_pdf_audit, file_bytes, page_index_map, pdf_audit) if file_suffix == "pdf" else None
    )
    model_json = await run_sync(
        _build_model_json,
        result,
        file_suffix,
        page_index_map,
        source_properties,
        pdf_audit=resolved_pdf_audit,
        layout_pagination=layout_pagination,
    )
    mapped_containers = _remap_page_containers(result.page_containers, page_index_map)
    regime_pages = _resolve_regime_pages(result, page_index_map)
    ocr_page_indices = regime_pages[1] if regime_pages is not None else None
    if pipeline_metadata is not None and regime_pages is not None and result.page_modes is not None:
        pipeline_metadata["regime"] = {
            "mode": "mixed" if len(set(result.page_modes)) > 1 else result.parse_mode,
            "document_parse_mode": result.parse_mode,
            "txt_pages": regime_pages[0],
            "ocr_pages": regime_pages[1],
        }
    middle_json = await aio_model_json_to_middle_json(
        model_json,
        llm_aided_config=get_config().llm_aided,
        effort=effort,
        page_containers=mapped_containers,
        pipeline_metadata=pipeline_metadata,
        pdf_bytes=file_bytes if file_suffix == "pdf" else None,
        ocr_page_indices=ocr_page_indices,
    )
    if file_suffix == "pdf":
        from docvortex.export import attach_pdf_asset_manifest

        await run_sync(attach_pdf_asset_manifest, middle_json)
    return middle_json, model_json


def _validate_analyze(effort: AnalyzeEffort, file_suffix: FileSuffix, page_index_map: list[int] | None) -> None:
    """在加载重依赖之前统一验证同步、异步入口参数。"""
    if file_suffix not in FILE_SUFFIXES:
        raise ValueError(f"Unsupported file suffix: {file_suffix!r}")
    if file_suffix != "pdf" and page_index_map:
        raise ValueError(f"page_index_map is only supported for PDF files, got {file_suffix!r}")
    if effort not in _SUPPORTED_ANALYZE_EFFORTS:
        raise ValueError(f"Unsupported analyze effort: {effort}")
    if effort == "hybrid" and file_suffix != "pdf":
        raise ValueError("Hybrid effort is only supported for PDF files")


def _resolve_regime_pages(
    result: AnalysisResult,
    page_index_map: list[int] | None,
) -> tuple[list[int], list[int]] | None:
    """将逐页 txt/ocr 模式映射回物理页码，供后处理保护与元数据记录复用。"""
    if result.page_modes is None:
        return None
    txt_pages: list[int] = []
    ocr_pages: list[int] = []
    for local_idx, mode in enumerate(result.page_modes):
        phys_idx = int(page_index_map[local_idx]) if page_index_map and local_idx < len(page_index_map) else local_idx
        if mode == "ocr":
            ocr_pages.append(phys_idx)
        else:
            txt_pages.append(phys_idx)
    return sorted(txt_pages), sorted(ocr_pages)


def _remap_page_containers(
    page_containers: dict[int, list[list[float]]] | None,
    page_index_map: list[int] | None,
) -> dict[int, list[list[float]]] | None:
    """将稠密顺序 PDF 页码映射为显式 page_index_map 物理页码。"""
    if not page_containers or not page_index_map:
        return page_containers
    return {int(page_index_map[idx]): rects for idx, rects in page_containers.items() if 0 <= idx < len(page_index_map)}


def _resolve_pdf_audit(
    file_bytes: bytes,
    page_index_map: list[int] | None,
    pdf_audit: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """扫描 PDF 隐藏文本异常与大纲，并在切片时重映射物理页码。"""
    if pdf_audit is not None:
        return deepcopy(pdf_audit)
    from docvortex.document.pdf.hidden_text import build_pdf_audit_extension
    from pypdfium2 import PdfiumError

    try:
        audit = build_pdf_audit_extension(file_bytes)
    except PdfiumError as exc:
        logger.warning("pdf_audit_unavailable: {}", exc)
        return None
    if page_index_map:
        anomalies = audit.get("hidden_text_anomalies")
        if isinstance(anomalies, list):
            remapped_anomalies = []
            for item in anomalies:
                if not isinstance(item, dict):
                    continue
                local_page = item.get("page")
                if type(local_page) is int and 1 <= local_page <= len(page_index_map):
                    remapped_anomalies.append({**item, "page": int(page_index_map[local_page - 1]) + 1})
                else:
                    remapped_anomalies.append(item)
            audit["hidden_text_anomalies"] = remapped_anomalies
        outline = audit.get("pdf_outline")
        if isinstance(outline, list):
            audit["pdf_outline"] = [
                {**entry, "page_idx": int(page_index_map[entry["page_idx"]])}
                for entry in outline
                if isinstance(entry, dict)
                and type(entry.get("page_idx")) is int
                and 0 <= entry["page_idx"] < len(page_index_map)
            ]
    return audit


def _build_model_json(
    result: AnalysisResult,
    file_suffix: FileSuffix,
    page_index_map: list[int] | None,
    source_properties: DocumentProperties,
    *,
    pdf_audit: dict[str, Any] | None = None,
    layout_pagination: dict[str, Any] | None = None,
) -> ModelJson:
    """共享模型协议构造，保持生产者、页映射和 MinerU 扩展完全一致。"""
    _log_infer_performance(file_suffix, len(result.model_list), result.elapsed)
    extensions = build_metadata(effort=result.effort, parse_mode=result.parse_mode)
    if file_suffix == "pdf" and result.layout_geometry is not None:
        from docvortex.document.pdf.layout import (
            LAYOUT_EXTENSION,
            attach_layout_pagination,
            remap_layout_geometry,
        )

        remapped_layout = remap_layout_geometry(result.layout_geometry, page_index_map)
        if layout_pagination is not None:
            attach_layout_pagination(remapped_layout, layout_pagination)
        extensions[LAYOUT_EXTENSION] = remapped_layout
    if file_suffix == "pdf" and pdf_audit is not None:
        from docvortex.document.pdf.hidden_text import PDF_AUDIT_EXTENSION

        extensions[PDF_AUDIT_EXTENSION] = pdf_audit
    return ModelJson(
        pages=result.model_list,
        page_index_map=page_index_map or [],
        metadata=DocumentMetadata(
            file_suffix=file_suffix,
            producer=Producer(name="mineru", version=mineru_version),
            document=source_properties.model_copy(deep=True),
        ),
        extensions=extensions,
    )


__all__ = ["doc_analyze", "aio_doc_analyze"]
