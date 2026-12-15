"""English-prototype ONNX paragraph continuation resolvers and JSONL utilities for Hybrid mode."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SAT_REPO_ID = "segment-any-text/sat-3l-sm"
VALID_DECISIONS = {"continue", "separate", "uncertain"}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid."""
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable 1D softmax."""
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def normalize_resolver_result(raw: str | dict[str, Any], *, default_model: str = "custom") -> dict[str, Any]:
    """Validate and normalize a resolver return value to the canonical dict shape."""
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
    """Normalize line-end soft hyphenation or insert a single space at the join seam."""
    left_stripped = left.rstrip()
    right_stripped = right.lstrip()
    if (
        len(left_stripped) >= 2
        and left_stripped.endswith("-")
        and left_stripped[-2].isalpha()
        and right_stripped[:1].islower()
    ):
        left_norm = left_stripped[:-1]
        joined = f"{left_norm}{right_stripped}"
        return left_norm, joined
    joined = f"{left_stripped} {right_stripped}"
    return left_stripped, joined


def _select_seam_token_index(
    offsets: list[tuple[int, int]],
    seam_char_index: int,
) -> int | None:
    """Find the token index ending at or immediately spanning the seam boundary."""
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
    """Create an ONNX Runtime InferenceSession with deterministic CPU defaults."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers or ["CPUExecutionProvider"],
    )


def _resolve_hf_model_dir(repo_id: str, *, local_files_only: bool = False) -> Path:
    """Download or resolve a Hugging Face repository snapshot directory."""
    from huggingface_hub import snapshot_download

    allow_patterns = ["*.onnx", "*.onnx_data", "tokenizer.json", "tokenizer_config.json", "config.json", "*.json"]
    try:
        path_str = snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            local_files_only=True,
        )
    except Exception:
        if local_files_only:
            raise
        path_str = snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            local_files_only=False,
        )
    return Path(path_str)


def _find_onnx_file(model_dir: Path) -> Path:
    """Locate the primary ONNX weight file inside a model directory."""
    preferred = [
        model_dir / "model_optimized.onnx",
        model_dir / "model.onnx",
        model_dir / "onnx" / "model.onnx",
    ]
    for path in preferred:
        if path.is_file():
            return path
    found = sorted(model_dir.rglob("*.onnx"))
    if not found:
        raise FileNotFoundError(f"No .onnx file found under {model_dir}")
    return found[0]


def _resolve_tokenizer_path(model_dir: Path, *, local_files_only: bool = False) -> Path:
    """Resolve tokenizer.json locally or from config.json['base_model']."""
    tok_path = model_dir / "tokenizer.json"
    if tok_path.is_file():
        return tok_path
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_model = config.get("base_model")
        if isinstance(base_model, str) and base_model.strip():
            from huggingface_hub import hf_hub_download

            repo = base_model.strip()
            try:
                downloaded = hf_hub_download(
                    repo_id=repo,
                    filename="tokenizer.json",
                    local_files_only=True,
                )
            except Exception:
                if local_files_only:
                    raise
                downloaded = hf_hub_download(
                    repo_id=repo,
                    filename="tokenizer.json",
                    local_files_only=False,
                )
            return Path(downloaded)
    raise FileNotFoundError(
        f"Missing {tok_path} and no usable 'base_model' in {cfg_path}"
    )


def _load_tokenizer(model_dir: Path, *, local_files_only: bool = False) -> Any:
    """Load a Hugging Face tokenizers.Tokenizer from model_dir or base_model."""
    from tokenizers import Tokenizer

    tok_path = _resolve_tokenizer_path(model_dir, local_files_only=local_files_only)
    return Tokenizer.from_file(str(tok_path))


def _candidate_field(candidate: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a ParagraphCandidate dataclass or dict."""
    if isinstance(candidate, dict):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


class SaTOnnxResolver:
    """ONNX Runtime adapter for SaT (Segment any Text) boundary scoring."""

    def __init__(
        self,
        *,
        repo_id: str = DEFAULT_SAT_REPO_ID,
        local_dir: Path | None = None,
        local_files_only: bool = False,
        providers: list[str] | None = None,
        continue_threshold: float = 0.25,
        separate_threshold: float = 0.75,
        session: Any = None,
        tokenizer: Any = None,
    ) -> None:
        if not 0.0 <= continue_threshold <= separate_threshold <= 1.0:
            raise ValueError("Expected 0 <= continue_threshold <= separate_threshold <= 1")
        self.repo_id = repo_id
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.local_files_only = local_files_only
        self.providers = providers or ["CPUExecutionProvider"]
        self.continue_threshold = continue_threshold
        self.separate_threshold = separate_threshold
        self._session = session
        self._tokenizer = tokenizer
        self.model_name = self.local_dir.name if self.local_dir is not None else repo_id

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        model_dir = self.local_dir if self.local_dir is not None else _resolve_hf_model_dir(
            self.repo_id,
            local_files_only=self.local_files_only,
        )
        if self._tokenizer is None:
            self._tokenizer = _load_tokenizer(model_dir, local_files_only=self.local_files_only)
        if self._session is None:
            self._session = _load_onnx_session(_find_onnx_file(model_dir), providers=self.providers)
        return self._session, self._tokenizer

    def score_pair(self, left: str, right: str) -> float:
        """Return P(sentence boundary at seam | left, right) in [0, 1]."""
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


class EncoderOnnxResolver:
    """ONNX Runtime adapter for fine-tuned English encoder (e.g. ModernBERT-base) seam classifiers."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        providers: list[str] | None = None,
        seam_token: str | None = "[SEAM]",
        calibration_path: Path | None = None,
        continue_threshold: float = 0.65,
        separate_threshold: float = 0.35,
        session: Any = None,
        tokenizer: Any = None,
        model_name: str | None = None,
    ) -> None:
        if not 0.0 <= separate_threshold <= continue_threshold <= 1.0:
            raise ValueError("Expected 0 <= separate_threshold <= continue_threshold <= 1")
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.providers = providers or ["CPUExecutionProvider"]
        self.seam_token = seam_token
        self.calibration_path = Path(calibration_path) if calibration_path is not None else None
        self.continue_threshold = continue_threshold
        self.separate_threshold = separate_threshold
        self._session = session
        self._tokenizer = tokenizer
        self.model_name = model_name or (self.model_dir.name if self.model_dir is not None else "encoder-onnx")
        self._calibration = self._load_calibration(self.calibration_path)

    @staticmethod
    def _load_calibration(path: Path | None) -> dict[str, Any] | None:
        if path is None:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        if self.model_dir is None:
            raise ValueError("model_dir is required for EncoderOnnxResolver when session/tokenizer are not supplied")
        if self._tokenizer is None:
            self._tokenizer = _load_tokenizer(self.model_dir)
        if self._session is None:
            self._session = _load_onnx_session(_find_onnx_file(self.model_dir), providers=self.providers)
        return self._session, self._tokenizer

    def _encode_candidate(self, tokenizer: Any, left: str, right: str) -> tuple[list[int], list[int]]:
        if self.seam_token:
            text = f"{left.rstrip()} {self.seam_token} {right.lstrip()}"
            encoding = tokenizer.encode(text)
        else:
            encoding = tokenizer.encode(left.rstrip(), right.lstrip())
        ids = list(encoding.ids)
        attention = list(getattr(encoding, "attention_mask", [1] * len(ids)))
        return ids, attention

    def score_pair(self, candidate: Any) -> float:
        """Return P(continue | candidate) in [0, 1], optionally fused with layout calibration weights."""
        session, tokenizer = self._ensure_loaded()
        left = str(_candidate_field(candidate, "previous_tail") or _candidate_field(candidate, "previous_text", ""))
        right = str(_candidate_field(candidate, "next_head") or _candidate_field(candidate, "next_text", ""))
        ids, attention = self._encode_candidate(tokenizer, left, right)

        feed: dict[str, np.ndarray] = {}
        for inp in session.get_inputs():
            name = inp.name
            if "input" in name or name == "ids":
                feed[name] = np.asarray([ids], dtype=np.int64)
            elif "mask" in name:
                feed[name] = np.asarray([attention], dtype=np.int64)
            elif "token_type" in name:
                feed[name] = np.zeros((1, len(ids)), dtype=np.int64)

        outputs = session.run(None, feed)
        logits = np.asarray(outputs[0]).squeeze()
        if logits.ndim == 0:
            p_text = float(_sigmoid(np.asarray(float(logits), dtype=np.float64)))
        elif logits.ndim == 1 and logits.shape[0] == 1:
            p_text = float(_sigmoid(np.asarray(float(logits[0]), dtype=np.float64)))
        elif logits.ndim == 1 and logits.shape[0] >= 2:
            probs = _softmax(logits[:2].astype(np.float64))
            p_text = float(probs[1])
        else:
            raise ValueError(f"Unexpected encoder ONNX output shape: {np.asarray(outputs[0]).shape}")

        if self._calibration is None:
            return p_text
        return self._apply_calibration(p_text, candidate)

    def _apply_calibration(self, p_text: float, candidate: Any) -> float:
        """Combine encoder text probability with scalar layout features via logistic calibration."""
        cal = self._calibration or {}
        intercept = float(cal.get("intercept", 0.0))
        weights = cal.get("weights", {})
        features: dict[str, float] = {
            "p_text": p_text,
            "previous_line_fill_ratio": float(_candidate_field(candidate, "previous_line_fill_ratio", 0.0)),
            "next_line_indented": float(bool(_candidate_field(candidate, "next_line_indented", False))),
            "page_has_indented_body_paragraph": float(
                bool(_candidate_field(candidate, "page_has_indented_body_paragraph", False))
            ),
            "column_width_ratio": float(_candidate_field(candidate, "column_width_ratio", 1.0)),
            "next_starts_bold": float(bool(_candidate_field(candidate, "next_starts_bold", False))),
            "next_starts_list_item": float(bool(_candidate_field(candidate, "next_starts_list_item", False))),
            "previous_ends_colon": float(bool(_candidate_field(candidate, "previous_ends_colon", False))),
            "previous_ends_sentence": float(bool(_candidate_field(candidate, "previous_ends_sentence", False))),
        }
        z = intercept + sum(float(weight) * features.get(name, 0.0) for name, weight in weights.items())
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))

    def __call__(self, candidate: Any) -> dict[str, Any]:
        p_continue = self.score_pair(candidate)
        if p_continue >= self.continue_threshold:
            decision = "continue"
        elif p_continue <= self.separate_threshold:
            decision = "separate"
        else:
            decision = "uncertain"
        return {
            "decision": decision,
            "score": round(p_continue, 6),
            "p_continue": round(p_continue, 6),
            "model": self.model_name,
        }


def build_resolver(
    name: str,
    *,
    model_dir: Path | None = None,
    local_files_only: bool = False,
) -> tuple[str, Any]:
    """Map a CLI policy/resolver name to (resolver_mode, resolver_callable_or_none)."""
    if name == "baseline":
        return "disabled", None
    if name == "hybrid":
        return "hybrid", None
    if name == "sat-onnx":
        return "hybrid", SaTOnnxResolver(local_dir=model_dir, local_files_only=local_files_only)
    if name == "sat-onnx-only":
        return "resolver_only", SaTOnnxResolver(local_dir=model_dir, local_files_only=local_files_only)
    if name in {"encoder-onnx", "encoder-onnx-only"}:
        if model_dir is None:
            raise ValueError(f"--paragraph-model-dir is required for resolver {name!r}")
        mode = "hybrid" if name == "encoder-onnx" else "resolver_only"
        return mode, EncoderOnnxResolver(model_dir=model_dir)
    raise ValueError(f"Unsupported paragraph resolver: {name!r}")


def write_candidates_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """Write candidate records to a UTF-8 JSONL file and return the written line count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def read_candidates_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from a candidate or gold-label JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


__all__ = [
    "DEFAULT_SAT_REPO_ID",
    "EncoderOnnxResolver",
    "SaTOnnxResolver",
    "build_resolver",
    "normalize_resolver_result",
    "read_candidates_jsonl",
    "write_candidates_jsonl",
]
