# Copyright (c) Opendatalab. All rights reserved.
"""共享确定性文档后处理，并在 MinerU 边界执行可选智能增强。"""

from __future__ import annotations

from collections.abc import Collection

from docvortex.postprocess.document import model_json_to_middle_json as build_middle_json

from ...config import LLMAidedConfig
from ...types import MiddleJson, ModelJson
from ...utils.async_utils import run_sync
from .llm_aided import aio_apply_llm_aided_postprocess, apply_llm_aided_postprocess


def _build_middle_json(
    model_json: ModelJson,
    *,
    effort: str | None = None,
    page_containers: dict[int, list[list[float]]] | None = None,
    pipeline_metadata: dict[str, object] | None = None,
    pdf_bytes: bytes | None = None,
    ocr_page_indices: Collection[int] | None = None,
) -> MiddleJson:
    """将 Hybrid PDF 后处理路由至 DocVortex Hybrid 投影与 SaT 解析器。"""
    if effort == "hybrid" and model_json.metadata.file_suffix == "pdf":
        from docvortex.postprocess.hybrid import project_hybrid_middle_json

        from .paragraph_continuation import get_sat_onnx_resolver

        resolver = get_sat_onnx_resolver()
        pdf_doc = None
        if pdf_bytes is not None:
            from docvortex.document.pdf import PDFDocument

            pdf_doc = PDFDocument(pdf_bytes)
        try:
            middle_json, report = project_hybrid_middle_json(
                model_json,
                continuation_resolver=resolver,
                resolver_mode="hybrid",
                page_containers=page_containers,
                pdf_document=pdf_doc,
                ocr_page_indices=ocr_page_indices,
            )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()
        if pipeline_metadata is not None:
            from ...model.registry import SAT_REPOS

            links = report.get("paragraph_links", {})
            pipeline_metadata["paragraph_linking"] = {
                "engine": "tagged-pdf" if report.get("tagged_fallback") else "sat-onnx",
                "models": [
                    {"id": repo.repos["huggingface"], "revision": repo.revision, "sha256": repo.sha256.copy()}
                    for repo in SAT_REPOS
                ],
                "continue_threshold": resolver.continue_threshold,
                "separate_threshold": resolver.separate_threshold,
                "candidates": len(links.get("candidates", [])),
                "rescued": len(links.get("rescued", [])),
                "vetoes": len(report.get("vetoes", [])),
            }
            ref_counts = report.get("refinements", {}).get("counts")
            if isinstance(ref_counts, dict):
                pipeline_metadata["hybrid_refinements"] = dict(ref_counts)
        return middle_json
    return build_middle_json(model_json)


def model_json_to_middle_json(
    model_json: ModelJson,
    *,
    llm_aided_config: LLMAidedConfig,
    effort: str | None = None,
    page_containers: dict[int, list[list[float]]] | None = None,
    pipeline_metadata: dict[str, object] | None = None,
    pdf_bytes: bytes | None = None,
    ocr_page_indices: Collection[int] | None = None,
) -> MiddleJson:
    """只由宿主显式启用 LLM，DocVortex 的默认后处理完整且独立。"""
    middle_json = _build_middle_json(
        model_json,
        effort=effort,
        page_containers=page_containers,
        pipeline_metadata=pipeline_metadata,
        pdf_bytes=pdf_bytes,
        ocr_page_indices=ocr_page_indices,
    )
    if model_json.metadata.file_suffix == "pdf":
        apply_llm_aided_postprocess(middle_json, llm_aided_config)
    return middle_json


async def aio_model_json_to_middle_json(
    model_json: ModelJson,
    *,
    llm_aided_config: LLMAidedConfig,
    effort: str | None = None,
    page_containers: dict[int, list[list[float]]] | None = None,
    pipeline_metadata: dict[str, object] | None = None,
    pdf_bytes: bytes | None = None,
    ocr_page_indices: Collection[int] | None = None,
) -> MiddleJson:
    """确定性处理在线程执行，可选 LLM 增强直接异步等待。"""
    middle_json = await run_sync(
        _build_middle_json,
        model_json,
        effort=effort,
        page_containers=page_containers,
        pipeline_metadata=pipeline_metadata,
        pdf_bytes=pdf_bytes,
        ocr_page_indices=ocr_page_indices,
    )
    if model_json.metadata.file_suffix == "pdf":
        await aio_apply_llm_aided_postprocess(middle_json, llm_aided_config)
    return middle_json


__all__ = ["model_json_to_middle_json", "aio_model_json_to_middle_json"]
