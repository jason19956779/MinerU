# Copyright (c) Opendatalab. All rights reserved.
"""Production SaT ONNX paragraph continuation resolver for Hybrid PDF post-processing."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

DEFAULT_SAT_REPO_ID = "segment-any-text/sat-3l-sm"
VALID_DECISIONS = {"continue", "separate", "uncertain"}

_SINGLETON_LOCK = threading.Lock()
_SAT_RESOLVER_SINGLETON: SaTOnnxResolver | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定的逐元素 Sigmoid 激活函数。"""
    import numpy as np

    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def normalize_resolver_result(raw: str | dict[str, Any], *, default_model: str = "custom") -> dict[str, Any]:
    """校验并将解析器返回值规范化为标准字典结构。"""
    if isinstance(raw, str):
        if raw not in VALID_DECISIONS:
            raise ValueError(f"Invalid continuation decision: {raw!r}")
        return {"decision": raw, "model": default_model}
    if isinstance(raw, dict):
        decision = raw.get("decision")
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid continuation decision: {decision!r}")
        result = dict(raw)
        result.setdefault("model", default_model)
        return result
    raise TypeError(f"Unsupported continuation resolver output type: {type(raw).__name__}")


def _join_seam_text(left: str, right: str) -> tuple[str, str]:
    """在接缝处处理行末软连字符或插入单个空格。"""
    left_stripped = left.rstrip()
    right_stripped = right.lstrip()
    if len(left_stripped) >= 2 and left_stripped.endswith("-") and left_stripped[-2].isalpha() and right_stripped[:1].islower():
        left_norm = left_stripped[:-1]
        joined = f"{left_norm}{right_stripped}"
        return left_norm, joined
    joined = f"{left_stripped} {right_stripped}"
    return left_stripped, joined


def _select_seam_token_index(
    offsets: list[tuple[int, int]],
    seam_char_index: int,
) -> int | None:
    """定位结束于或直接跨越接缝字符边界的 token 索引。"""
    best_index: int | None = None
    for index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if end <= seam_char_index:
            best_index = index
        elif start < seam_char_index <= end:
            return index
        elif start >= seam_char_index:
            break
    return best_index


def _load_onnx_session(
    model_path: Path,
    *,
    providers: list[str] | None = None,
) -> Any:
    """使用确定性 CPU 默认配置创建 ONNX Runtime 推理会话。"""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers or ["CPUExecutionProvider"],
    )


def _candidate_field(candidate: Any, name: str, default: Any = None) -> Any:
    """兼容从 ParagraphCandidate 数据类或字典读取字段。"""
    if isinstance(candidate, dict):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


class SaTOnnxResolver:
    """SaT（Segment any Text）段落续接边界打分的 ONNX Runtime 适配器。"""

    def __init__(
        self,
        *,
        providers: list[str] | None = None,
        continue_threshold: float = 0.25,
        separate_threshold: float = 0.75,
        session: Any = None,
        tokenizer: Any = None,
    ) -> None:
        """初始化 SaT ONNX 解析器配置与阈值，会话在首次调用时惰性加载。"""
        if not 0.0 <= continue_threshold <= separate_threshold <= 1.0:
            raise ValueError("Expected 0 <= continue_threshold <= separate_threshold <= 1")
        self.providers = providers or ["CPUExecutionProvider"]
        self.continue_threshold = continue_threshold
        self.separate_threshold = separate_threshold
        self._session = session
        self._tokenizer = tokenizer
        self._load_lock = threading.Lock()
        self.model_name = DEFAULT_SAT_REPO_ID

    def _ensure_loaded(self) -> tuple[Any, Any]:
        """按需惰性加载 SaT ONNX 推理会话与分词器。"""
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        with self._load_lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer
            from tokenizers import Tokenizer

            from ...model.registry import require_sat_files

            weights, tokenizer = require_sat_files()
            if self._tokenizer is None:
                self._tokenizer = Tokenizer.from_file(str(tokenizer))
            if self._session is None:
                self._session = _load_onnx_session(weights, providers=self.providers)
            return self._session, self._tokenizer

    def close(self) -> None:
        """释放缓存的 ONNX 会话与分词器引用。"""
        with self._load_lock:
            self._session = None
            self._tokenizer = None

    def score_pair(self, left: str, right: str) -> float:
        """返回接缝处为段落边界的概率 P(boundary | left, right) ∈ [0, 1]。"""
        import numpy as np

        session, tokenizer = self._ensure_loaded()
        left_cur = left
        right_cur = right
        left_norm, joined = _join_seam_text(left_cur, right_cur)
        encoding = tokenizer.encode(joined)
        ids = list(encoding.ids)
        max_tokens = 510
        while len(ids) > max_tokens and (len(left_cur) > 64 or len(right_cur) > 64):
            if len(left_cur) >= len(right_cur):
                left_cur = left_cur[len(left_cur) // 4 :]
            else:
                right_cur = right_cur[: max(64, len(right_cur) * 3 // 4)]
            left_norm, joined = _join_seam_text(left_cur, right_cur)
            encoding = tokenizer.encode(joined)
            ids = list(encoding.ids)

        seam_char = len(left_norm)
        offsets = list(encoding.offsets)
        attention = list(getattr(encoding, "attention_mask", [1] * len(ids)))
        seam_token_idx = _select_seam_token_index(offsets, seam_char)
        if seam_token_idx is None:
            raise ValueError("Unable to locate seam token index inside tokenized pair")

        feed: dict[str, np.ndarray] = {}
        for inp in session.get_inputs():
            name = inp.name
            if "input" in name or name == "ids":
                dtype = np.int64 if "int64" in inp.type else np.int32
                feed[name] = np.asarray([ids], dtype=dtype)
            elif "mask" in name:
                if "float16" in inp.type:
                    dtype = np.float16
                elif "float" in inp.type:
                    dtype = np.float32
                else:
                    dtype = np.int64
                feed[name] = np.asarray([attention], dtype=dtype)
            elif "token_type" in name:
                feed[name] = np.zeros((1, len(ids)), dtype=np.int64)

        outputs = session.run(None, feed)
        logits = np.asarray(outputs[0])
        if logits.ndim == 3:
            # Shape [1, seq_len, num_labels] -> index 0 is sentence boundary logit in SaT.
            token_logit = float(logits[0, seam_token_idx, 0])
        elif logits.ndim == 2:
            token_logit = float(logits[0, seam_token_idx])
        else:
            raise ValueError(f"Unexpected SaT ONNX output shape: {logits.shape}")
        return float(_sigmoid(np.asarray(token_logit, dtype=np.float64)))

    def __call__(self, candidate: Any) -> dict[str, Any]:
        """对单个段落续接候选执行打分并返回 continue/separate/uncertain 决策。"""
        left = str(_candidate_field(candidate, "previous_tail") or _candidate_field(candidate, "previous_text", ""))
        right = str(_candidate_field(candidate, "next_head") or _candidate_field(candidate, "next_text", ""))
        p_boundary = self.score_pair(left, right)
        p_continue = 1.0 - p_boundary
        if p_boundary <= self.continue_threshold:
            decision = "continue"
        elif p_boundary >= self.separate_threshold:
            decision = "separate"
        else:
            decision = "uncertain"
        return {
            "decision": decision,
            "score": round(p_continue, 6),
            "p_boundary": round(p_boundary, 6),
            "model": self.model_name,
        }


def get_sat_onnx_resolver() -> SaTOnnxResolver:
    """返回进程内惰性初始化的 SaT ONNX 解析器单例。"""
    global _SAT_RESOLVER_SINGLETON
    resolver = _SAT_RESOLVER_SINGLETON
    if resolver is not None:
        return resolver
    with _SINGLETON_LOCK:
        if _SAT_RESOLVER_SINGLETON is None:
            from ...model.vlm.runtime import register_shutdown_hook

            _SAT_RESOLVER_SINGLETON = SaTOnnxResolver()
            register_shutdown_hook(shutdown_sat_onnx_resolver)
        return _SAT_RESOLVER_SINGLETON


def shutdown_sat_onnx_resolver() -> None:
    """释放缓存的 SaT ONNX 解析器单例并关闭其会话引用。"""
    global _SAT_RESOLVER_SINGLETON
    with _SINGLETON_LOCK:
        resolver = _SAT_RESOLVER_SINGLETON
        _SAT_RESOLVER_SINGLETON = None
    if resolver is not None:
        resolver.close()


__all__ = [
    "DEFAULT_SAT_REPO_ID",
    "SaTOnnxResolver",
    "VALID_DECISIONS",
    "get_sat_onnx_resolver",
    "normalize_resolver_result",
    "shutdown_sat_onnx_resolver",
]
