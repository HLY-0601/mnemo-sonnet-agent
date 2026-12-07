"""远端 API 后端。"""
from __future__ import annotations
import os
from typing import List, Optional
from .base import GenerationConfig, Message, ModelBackend

class APIBackend(ModelBackend):
    name = "api"
    def __init__(self, model: str = "deepseek-chat", api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.getenv("SEA_API_KEY") or os.getenv("OPENAI_API_KEY")
        # 接口地址可配：默认 DeepSeek 官方；指向本地 llama-server / Ollama 等
        # OpenAI 兼容端点（SEA_API_BASE=http://127.0.0.1:8080/v1）即可换脑，
        # GGUF 模型走这条路接入，不需要转换权重。
        self.base_url = (base_url or os.getenv("SEA_API_BASE")
                         or "https://api.deepseek.com/v1").rstrip("/")
        self._version = model
    def generate(self, messages: List[Message], config: Optional[GenerationConfig] = None) -> str:
        cfg = config or GenerationConfig()
        import requests
        resp = requests.post(f"{self.base_url}/chat/completions",
                             headers={"Authorization": f"Bearer {self.api_key}"},
                             json={"model": self.model, "messages": messages,
                                   "temperature": cfg.temperature, "max_tokens": cfg.max_tokens})
        return resp.json()["choices"][0]["message"]["content"]
