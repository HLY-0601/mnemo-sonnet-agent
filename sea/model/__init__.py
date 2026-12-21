"""模型层工厂：按配置字符串创建后端。"""
import os
import sys
import warnings
from typing import Optional

from .api import APIBackend
from .base import (BASE_VARIANT, MOCK_VARIANT, MODEL_FAMILY, MODEL_TAGLINE,
                   GenerationConfig, Message, ModelBackend, extract_json)
from .local import HFBackend
from .mock import MockBackend
from .numpy_backend import NumpyBackend

__all__ = ["ModelBackend", "HFBackend", "APIBackend", "MockBackend", "NumpyBackend",
           "build_backend", "GenerationConfig", "Message", "extract_json",
           "MODEL_FAMILY", "MODEL_TAGLINE", "BASE_VARIANT", "MOCK_VARIANT"]

_KINDS = ("auto", "mock", "numpy", "api", "hf")


def _warn(msg: str) -> None:
    warnings.warn(msg, UserWarning, stacklevel=3)
    print(f"⚠️ [model] {msg}", file=sys.stderr)


def _expand(path: Optional[str]) -> Optional[str]:
    return os.path.expanduser(path) if path else path


def build_backend(kind: str = "auto", model_name_or_path: Optional[str] = None,
                  adapter_path: Optional[str] = None, **kwargs) -> ModelBackend:
    kind = (kind or "auto").strip().lower()
    if kind == "local":  # 与 cascade 的 planner_kind 叫法对齐
        kind = "hf"
    if kind not in _KINDS:
        raise ValueError(
            f"未知后端 kind: {kind!r}（可选: {', '.join(_KINDS)}）；"
            "不静默降级，拼写错误必须暴露")
    adapter_path = _expand(adapter_path)
    if kind == "mock":
        return MockBackend(**{k: v for k, v in kwargs.items() if k == "flaky"})
    if kind == "numpy":
        if not model_name_or_path:
            raise ValueError("numpy 后端需要 model_name_or_path")
        return NumpyBackend(_expand(model_name_or_path), **kwargs)
    if kind == "api":
        return APIBackend(model=model_name_or_path or os.getenv("SEA_MODEL", "deepseek-chat"),
                          **kwargs)
    if kind == "hf":
        if not model_name_or_path:
            raise ValueError("hf 后端需要 model_name_or_path")
        return HFBackend(_expand(model_name_or_path),
                         adapter_path=adapter_path, **kwargs)
    # ── auto：本地权重 → API → mock，每一步降级都出声 ──
    local_path = _expand(model_name_or_path)
    if local_path and os.path.exists(local_path):
        try:
            if local_path.endswith(".npz"):
                return NumpyBackend(local_path, **kwargs)
            return HFBackend(local_path, adapter_path=adapter_path, **kwargs)
        except Exception as e:
            _warn(f"本地模型加载失败（{local_path}: {type(e).__name__}: {e}），尝试降级")
    elif local_path and (local_path.startswith(("/", "./", "../", "~/"))
                         or local_path.endswith(".npz")
                         or (os.path.dirname(local_path)
                             and os.path.isdir(os.path.dirname(local_path)))):
        # 像本地路径却不存在才警告；"Qwen/Qwen2.5-0.5B" 这类 hub id 不算。
        _warn(f"本地模型路径不存在: {local_path}，尝试降级")
    if os.getenv("SEA_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("SEA_API_BASE"):
        if local_path and os.path.exists(local_path):
            _warn("已降级为 API 后端（本地模型不可用）")
        api_kwargs = {k: v for k, v in kwargs.items()
                      if k in ("api_key", "base_url", "timeout")}
        return APIBackend(model=(model_name_or_path
                                 if model_name_or_path and not os.path.exists(local_path or "")
                                 else os.getenv("SEA_MODEL", "deepseek-chat")),
                          **api_kwargs)
    _warn("无本地模型、无 API key，已降级为 MockBackend"
          "（输出为模拟结果，不是真模型）")
    return MockBackend()
