"""多 Agent 编排器：按依赖拓扑序真执行。

旧实现 ``run()`` 不执行任何东西，直接把全部任务名报成 completed
（假报完成）。现在：
- 先校验：重名、未知依赖、依赖环一律抛 ValueError，不假报；
- ``run(executor)`` 按拓扑序逐个调用 ``executor(task, dep_results)``，
  任一任务抛异常立即上抛（已完成的在异常的 ``completed`` 属性里），
  不把失败/未执行的任务报成完成；
- 不给 executor 就明确报错——没有执行者就没有「完成」可言；
  只想要顺序用 ``topological_order()``。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .dag import Task


class OrchestratorError(RuntimeError):
    """执行中途失败：携带已完成名单与失败任务名。"""

    def __init__(self, message: str, completed: List[str], failed: str):
        super().__init__(message)
        self.completed = list(completed)
        self.failed = failed


class Orchestrator:
    def __init__(self, executor: Optional[Callable] = None):
        self.tasks: List[Task] = []
        self.executor = executor

    def add_task(self, task: Task):
        if not task.name or not str(task.name).strip():
            raise ValueError("任务名不能为空")
        if any(t.name == task.name for t in self.tasks):
            raise ValueError(f"任务重名: {task.name!r}")
        self.tasks.append(task)
        return task

    def topological_order(self) -> List[Task]:
        """校验依赖并返回拓扑序（依赖在前）。环/未知依赖抛 ValueError。"""
        by_name: Dict[str, Task] = {}
        for t in self.tasks:
            if t.name in by_name:
                raise ValueError(f"任务重名: {t.name!r}")
            by_name[t.name] = t
        for t in self.tasks:
            for dep in t.depends_on or []:
                if dep == t.name:
                    raise ValueError(f"任务 {t.name!r} 依赖自己（环）")
                if dep not in by_name:
                    raise ValueError(f"任务 {t.name!r} 依赖未知任务 {dep!r}")
        order: List[Task] = []
        state: Dict[str, int] = {}  # 0=未访 1=在栈中 2=完成
        stack: List[str] = []

        def visit(task: Task) -> None:
            s = state.get(task.name, 0)
            if s == 2:
                return
            if s == 1:
                i = stack.index(task.name)
                cycle = " -> ".join(stack[i:] + [task.name])
                raise ValueError(f"依赖成环: {cycle}")
            state[task.name] = 1
            stack.append(task.name)
            for dep in task.depends_on or []:
                visit(by_name[dep])
            stack.pop()
            state[task.name] = 2
            order.append(task)

        for t in self.tasks:
            visit(t)
        return order

    def run(self, executor: Optional[Callable] = None) -> Dict[str, Any]:
        """按拓扑序真执行。executor(task, dep_results) -> 任意结果。

        dep_results 是 {依赖任务名: 其返回值}。全部成功才返回
        {"completed": [...拓扑序...], "results": {名: 返回值}}；
        中途失败抛 OrchestratorError（.completed 为已真完成的名单）。
        """
        order = self.topological_order()  # 环/未知依赖在此明确报错
        fn = executor if executor is not None else self.executor
        if fn is None:
            raise RuntimeError(
                "Orchestrator.run 需要 executor(task, dep_results) 才能真执行；"
                "没有执行者不假报完成（只看顺序请用 topological_order()）")
        results: Dict[str, Any] = {}
        completed: List[str] = []
        for task in order:
            dep_results = {d: results[d] for d in (task.depends_on or [])}
            try:
                results[task.name] = fn(task, dep_results)
            except Exception as e:
                raise OrchestratorError(
                    f"任务 {task.name!r} 执行失败: {type(e).__name__}: {e}"
                    f"（已完成 {completed}，其余未执行）",
                    completed=completed, failed=task.name) from e
            completed.append(task.name)
        return {"completed": completed, "results": results}
