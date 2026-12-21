"""DAG 任务定义。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Task:
    name: str
    description: str = ""
    depends_on: List[str] = field(default_factory=list)
    worker: str = "main"

    def __post_init__(self):
        if not self.name or not str(self.name).strip():
            raise ValueError("任务名不能为空")
        self.name = str(self.name).strip()
        deps = []
        for d in self.depends_on or []:
            d = str(d).strip()
            if d and d not in deps:
                deps.append(d)
        self.depends_on = deps
