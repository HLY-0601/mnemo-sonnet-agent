"""双时序知识图谱（Graphiti 风格）。"""
from __future__ import annotations
import copy, sys, time
from typing import List, Optional
from ..types import TemporalFact
from ..util import read_json, write_json


class TemporalGraph:
    def __init__(self, path: str):
        self.path = path
        self.facts: List[TemporalFact] = []
        records = read_json(path, [])
        if not isinstance(records, list):
            records = []
        for d in records:
            try:
                self.facts.append(TemporalFact.from_dict(d))
            except Exception as e:  # 坏记录逐条跳过，不拖垮整图
                print(f"[memory] 跳过坏 TemporalFact 记录: {e}", file=sys.stderr)

    def add(self, subject: str, predicate: str, obj: str, source: str = "") -> TemporalFact:
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("TemporalFact subject 不能为空")
        if not isinstance(predicate, str) or not predicate.strip():
            raise ValueError("TemporalFact predicate 不能为空")
        now = time.time()
        for f in self.facts:
            if f.subject == subject and f.predicate == predicate and f.valid_to is None:
                f.valid_to = now
        f = TemporalFact(subject=subject, predicate=predicate, obj=str(obj),
                         source=str(source or ""))
        self.facts.append(f)
        self.save()
        return copy.deepcopy(f)

    def query(self, subject: Optional[str] = None, predicate: Optional[str] = None,
              include_expired: bool = False) -> List[TemporalFact]:
        """统一过滤：默认只返回当前有效的事实（无论传不传 subject/predicate），
        include_expired=True 才含已失效的；返回深拷贝，改返回值不影响图内数据。"""
        now = time.time()
        out = []
        for f in self.facts:
            if not include_expired and f.valid_to is not None and f.valid_to <= now:
                continue
            if subject and f.subject != subject:
                continue
            if predicate and f.predicate != predicate:
                continue
            out.append(copy.deepcopy(f))
        return out

    def save(self) -> None:
        write_json(self.path, [f.to_dict() for f in self.facts])
