"""纯 numpy 模型后端（Mnemo-Sonnet 权重）。

加载 .npz 权重（格式与 models/mnemo_load.py 互换），用 NumpyLM 做
带三层约束解码的推理：给定任务直接输出工具调用 JSON。
"""
from __future__ import annotations
import os
from typing import List, Optional
from .base import GenerationConfig, Message, ModelBackend
from .numpy_lm import NumpyLM

class NumpyBackend(ModelBackend):
    name = "numpy"
    def __init__(self, weights_path: str, constrained: bool = True):
        self.model, self.meta = NumpyLM.load(weights_path)
        self.constrained = constrained
        self.weights_path = weights_path
        self._version = os.path.basename(weights_path).replace(".npz", "")
    def generate(self, messages: List[Message], config: Optional[GenerationConfig] = None) -> str:
        task = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                task = m["content"]
                break
        if not task:
            return "{}"
        return self.model.infer(task, constrained=self.constrained)
    def describe(self) -> str:
        n = self.meta.get("n_params")
        n_txt = f"{n:,}" if isinstance(n, int) else str(n if n is not None else "?")
        return (f"{self.version} [numpy] — {self.meta.get('arch', 'char-transformer')}, "
                f"{n_txt} 参数, "
                f"约束解码={'开' if self.constrained else '关'}")
