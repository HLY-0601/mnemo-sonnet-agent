"""远端 API 后端（OpenAI 兼容 chat/completions）。"""
from __future__ import annotations

import os
from typing import List, Optional

from .base import GenerationConfig, Message, ModelBackend

_DEFAULT_TIMEOUT = 60.0


def _env_timeout() -> float:
    raw = os.getenv("SEA_API_TIMEOUT")
    if not raw:
        return _DEFAULT_TIMEOUT
    try:
        val = float(raw)
    except ValueError:
        return _DEFAULT_TIMEOUT
    return val if val > 0 else _DEFAULT_TIMEOUT


class APIBackend(ModelBackend):
    name = "api"

    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: Optional[float] = None):
        self.model = model
        self.api_key = api_key or os.getenv("SEA_API_KEY") or os.getenv("OPENAI_API_KEY")
        # 接口地址可配：默认 DeepSeek 官方；指向本地 llama-server / Ollama 等
        # OpenAI 兼容端点（SEA_API_BASE=http://127.0.0.1:8080/v1）即可换脑，
        # GGUF 模型走这条路接入，不需要转换权重。
        self.base_url = (base_url or os.getenv("SEA_API_BASE")
                         or "https://api.deepseek.com/v1").rstrip("/")
        self.timeout = _env_timeout() if timeout is None else float(timeout)
        if self.timeout <= 0:
            raise ValueError(f"timeout 必须为正数，得到 {timeout!r}")
        self._version = model

    def generate(self, messages: List[Message],
                 config: Optional[GenerationConfig] = None) -> str:
        cfg = config or GenerationConfig()
        import requests
        payload = {"model": self.model, "messages": messages,
                   "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
        if cfg.stop:
            payload["stop"] = list(cfg.stop)
        if cfg.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(f"{self.base_url}/chat/completions",
                             headers=headers, json=payload,
                             timeout=self.timeout)
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            body = (getattr(resp, "text", "") or "")[:300]
            raise RuntimeError(
                f"API 请求失败 HTTP {status}（{self.base_url}，model={self.model}）：{body}")
        try:
            data = resp.json()
        except Exception as e:
            body = (getattr(resp, "text", "") or "")[:300]
            raise RuntimeError(f"API 返回非 JSON（HTTP {status}）：{body}") from e
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            raise RuntimeError(f"API 返回无 choices：{str(data)[:300]}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            # 推理模型偶尔 content=None、只有 reasoning_content；
            # 都没有就返回空串，绝不把 None 漏给调用方。
            content = message.get("reasoning_content") or ""
        return content if isinstance(content, str) else str(content)
