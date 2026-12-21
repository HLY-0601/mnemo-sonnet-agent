"""融合层：模型 × Agent × 记忆 × 进化。"""
from __future__ import annotations

from typing import Optional

from ..agent import AgentConfig, ReActAgent
from ..memory import MemoryEngine
from ..model import ModelBackend, build_backend
from ..types import MemoryLayer


class FusedAgent:
    def __init__(self, backend: Optional[ModelBackend] = None,
                 memory: Optional[MemoryEngine] = None,
                 config: Optional[AgentConfig] = None):
        self.backend = backend or build_backend()
        self.memory = memory
        self.agent = ReActAgent(self.backend, self.memory, config=config)

    def chat(self, task: str) -> str:
        traj = self.agent.run(task)
        return traj.final_answer

    def teach(self, subject: str, predicate: str, obj: str) -> str:
        """教一条事实，并保证之后能被 recall 召回。

        旧版只写时序图谱 graph，而 MemoryEngine.recall 只查语义
        向量索引——教进去的东西永远召不回。现在图谱与语义记忆
        双写；没有 memory 时明确报错，不假装记住。
        返回写入的记忆文本。
        """
        if self.memory is None:
            raise RuntimeError(
                "teach 需要 memory（构造 FusedAgent 时传入 MemoryEngine），"
                "当前未绑定记忆，无法保存")
        parts = [str(p).strip() for p in (subject, predicate, obj)]
        if not all(parts):
            raise ValueError("subject / predicate / obj 均不能为空")
        subject, predicate, obj = parts
        self.memory.graph.add(subject, predicate, obj)
        text = f"{subject} {predicate} {obj}"
        self.memory.remember(
            text, layer=MemoryLayer.SEMANTIC, kind="fact", salience=0.9,
            meta={"subject": subject, "predicate": predicate, "obj": obj})
        return text

    def hot_swap(self, adapter_path: Optional[str]) -> None:
        self.backend.reload(adapter_path)

    def model_card(self) -> str:
        return self.backend.describe()
