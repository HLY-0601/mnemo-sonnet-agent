"""统一记忆引擎：工作/情景/语义/程序四层。"""
from __future__ import annotations
import math, os, sys
from dataclasses import dataclass
from typing import Dict, List, Optional
from ..types import MemoryItem, MemoryLayer
from ..util import read_json, write_json
from .embedder import Embedder, build_embedder
from .skill_library import SkillLibrary
from .temporal_graph import TemporalGraph
from .vector_index import VectorIndex

# recall 相关度阈值：低于此余弦相似度视为无关，不返回凑数结果。
DEFAULT_RECALL_MIN_SCORE = 0.15


@dataclass
class Recalled:
    item: MemoryItem
    score: float


class MemoryEngine:
    def __init__(self, root: str = "data/memory", embedder: Optional[Embedder] = None,
                 embedder_kind: str = "hashing", working_capacity: int = 20,
                 embedder_kwargs: Optional[Dict] = None):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.embedder = embedder or build_embedder(
            embedder_kind, **(embedder_kwargs or {}))
        self.dim = self.embedder.dim
        self.working: List[MemoryItem] = []
        try:
            self.working_capacity = max(0, int(working_capacity))
        except (TypeError, ValueError):
            self.working_capacity = 20
        self.items: Dict[str, MemoryItem] = {}
        self.episodic = VectorIndex(self.dim, os.path.join(root, "episodic.npz"))
        self.semantic = VectorIndex(self.dim, os.path.join(root, "semantic.npz"))
        self.graph = TemporalGraph(os.path.join(root, "facts.json"))
        self.skills = SkillLibrary(os.path.join(root, "skills"), embedder=self.embedder)
        records = read_json(os.path.join(root, "items.json"), [])
        if not isinstance(records, list):
            records = []
        for d in records:
            try:
                it = MemoryItem.from_dict(d)
            except Exception as e:  # 坏记录逐条跳过
                print(f"[memory] 跳过坏 MemoryItem 记录: {e}", file=sys.stderr)
                continue
            self.items[it.id] = it

    def remember(self, text: str, layer: MemoryLayer = MemoryLayer.SEMANTIC,
                 kind: str = "note", salience: float = 0.5,
                 meta: Optional[Dict] = None) -> MemoryItem:
        if not isinstance(layer, MemoryLayer):
            layer = MemoryLayer(str(layer).strip().lower())
        try:
            salience = float(salience)
        except (TypeError, ValueError):
            salience = 0.5
        if not math.isfinite(salience):
            salience = 0.5
        it = MemoryItem(layer=layer, kind=str(kind or "note"), text=str(text),
                        salience=min(1.0, max(0.0, salience)),
                        meta=dict(meta) if isinstance(meta, dict) else {})
        if layer == MemoryLayer.WORKING:
            self.working.append(it)
            while len(self.working) > self.working_capacity:
                self.working.pop(0)
            return it
        index = {MemoryLayer.EPISODIC: self.episodic,
                 MemoryLayer.SEMANTIC: self.semantic}.get(layer)
        if index is not None:
            vec = self.embedder.encode_one(it.text)  # 先编码，失败不留孤儿条目
            index.add(vec, it.id)
        self.items[it.id] = it
        try:
            self._save()
        except Exception:
            # 落盘失败回滚内存状态，避免 items 与索引不一致。
            self.items.pop(it.id, None)
            if index is not None:
                index.remove(it.id)
            raise
        return it

    def recall(self, query: str, top_k: int = 5,
               min_score: float = DEFAULT_RECALL_MIN_SCORE) -> List[Recalled]:
        """合并 episodic + semantic 两层检索，去重后按相关度排序。

        低于 min_score 阈值的无关结果不返回；top_k 钳制到 >= 0。
        """
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            k = 0
        if k <= 0 or not str(query or "").strip():
            return []
        try:
            threshold = float(min_score)
        except (TypeError, ValueError):
            threshold = DEFAULT_RECALL_MIN_SCORE
        qv = self.embedder.encode_one(str(query))
        best: Dict[str, float] = {}
        for index in (self.episodic, self.semantic):
            for score, idx in index.search(qv, k):
                if score >= threshold and score > best.get(idx, float("-inf")):
                    best[idx] = score
        out = [Recalled(self.items[idx], score)
               for idx, score in best.items() if idx in self.items]
        out.sort(key=lambda r: (-r.score, -r.item.salience, -r.item.ts))
        return out[:k]

    def build_context(self, query: str, k: int = 4) -> str:
        hits = self.recall(query, top_k=k)
        if not hits:
            return ""
        return "\n".join(f"- [{h.item.kind}] {h.item.text[:150]}" for h in hits)

    def _save(self) -> None:
        write_json(os.path.join(self.root, "items.json"),
                   [it.to_dict() for it in self.items.values()])
        self.episodic.save()
        self.semantic.save()
        self.graph.save()
