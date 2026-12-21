"""核心数据结构：事件流、轨迹、记忆、技能、时序事实。"""
from __future__ import annotations
import hashlib, json, math, time, uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"

def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _require_dict(d: Any, cls_name: str) -> Dict[str, Any]:
    if not isinstance(d, dict):
        raise ValueError(f"{cls_name} 记录必须是 dict，收到 {type(d).__name__}")
    return d

def _req_str(d: Dict[str, Any], key: str, cls_name: str) -> str:
    v = d.get(key)
    if not isinstance(v, str) or not v:
        raise ValueError(f"{cls_name}.{key} 必须是非空字符串")
    return v

def _req_text(d: Dict[str, Any], key: str, cls_name: str, nonempty: bool = False) -> str:
    v = d.get(key)
    if not isinstance(v, str) or (nonempty and not v):
        raise ValueError(f"{cls_name}.{key} 必须是{'非空' if nonempty else ''}字符串")
    return v

def _opt_str(d: Dict[str, Any], key: str, default: str = "") -> str:
    v = d.get(key, default)
    return v if isinstance(v, str) else str(v) if v is not None else default

def _opt_float(d: Dict[str, Any], key: str, default: float) -> float:
    try:
        v = float(d.get(key, default))
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default

def _opt_int(d: Dict[str, Any], key: str, default: int, minimum: int = None) -> int:
    try:
        v = int(d.get(key, default))
    except (TypeError, ValueError):
        v = default
    return max(minimum, v) if minimum is not None else v

class EventType(str, Enum):
    TASK = "task"; PLAN = "plan"; ACTION = "action"; OBSERVATION = "observation"
    REFLECTION = "reflection"; ERROR = "error"; FINAL = "final"; SYSTEM = "system"

class MemoryLayer(str, Enum):
    WORKING = "working"; EPISODIC = "episodic"; SEMANTIC = "semantic"; PROCEDURAL = "procedural"

@dataclass
class Event:
    type: EventType
    session_id: str
    agent_id: str
    content: Dict[str, Any] = field(default_factory=dict)
    parent: Optional[str] = None
    id: str = field(default_factory=lambda: new_id("ev"))
    ts: float = field(default_factory=time.time)

@dataclass
class MemoryItem:
    layer: MemoryLayer
    kind: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)
    salience: float = 0.5
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: new_id("mem"))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["layer"] = self.layer.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MemoryItem":
        _require_dict(d, "MemoryItem")
        try:
            layer = d["layer"] if isinstance(d.get("layer"), MemoryLayer) \
                else MemoryLayer(str(d.get("layer", "")).strip().lower())
        except ValueError as e:
            raise ValueError(f"MemoryItem.layer 不合法: {d.get('layer')!r}") from e
        meta = d.get("meta")
        return cls(
            layer=layer,
            kind=_req_str(d, "kind", "MemoryItem"),
            text=_req_text(d, "text", "MemoryItem"),
            meta=dict(meta) if isinstance(meta, dict) else {},
            salience=min(1.0, max(0.0, _opt_float(d, "salience", 0.5))),
            ts=_opt_float(d, "ts", time.time()),
            id=_opt_str(d, "id") or new_id("mem"),
        )

@dataclass
class TemporalFact:
    subject: str
    predicate: str
    obj: str
    event_time: float = field(default_factory=time.time)
    ingest_time: float = field(default_factory=time.time)
    valid_to: Optional[float] = None
    source: str = ""
    id: str = field(default_factory=lambda: new_id("fact"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TemporalFact":
        _require_dict(d, "TemporalFact")
        valid_to = d.get("valid_to")
        return cls(
            subject=_req_str(d, "subject", "TemporalFact"),
            predicate=_req_str(d, "predicate", "TemporalFact"),
            obj=_req_text(d, "obj", "TemporalFact"),
            event_time=_opt_float(d, "event_time", time.time()),
            ingest_time=_opt_float(d, "ingest_time", time.time()),
            valid_to=_opt_float(d, "valid_to", 0.0) if valid_to is not None else None,
            source=_opt_str(d, "source"),
            id=_opt_str(d, "id") or new_id("fact"),
        )

@dataclass
class Skill:
    name: str
    description: str
    code: str
    preconditions: str = ""
    postconditions: str = ""
    tests: str = ""
    source_traj: str = ""
    version: int = 1
    success: int = 0
    failure: int = 0
    tags: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: new_id("skill"))
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Skill":
        _require_dict(d, "Skill")
        tags = d.get("tags")
        if isinstance(tags, str):
            tags = [tags]
        elif isinstance(tags, (list, tuple)):
            tags = [t for t in tags if isinstance(t, str)]
        else:
            tags = []
        return cls(
            name=_req_str(d, "name", "Skill"),
            description=_opt_str(d, "description"),
            code=_req_text(d, "code", "Skill", nonempty=True),
            preconditions=_opt_str(d, "preconditions"),
            postconditions=_opt_str(d, "postconditions"),
            tests=_opt_str(d, "tests"),
            source_traj=_opt_str(d, "source_traj"),
            version=_opt_int(d, "version", 1, minimum=1),
            success=_opt_int(d, "success", 0, minimum=0),
            failure=_opt_int(d, "failure", 0, minimum=0),
            tags=tags,
            id=_opt_str(d, "id") or new_id("skill"),
            created_at=_opt_float(d, "created_at", time.time()),
        )

    @property
    def fingerprint(self) -> str:
        return sha1(self.code + self.tests)

    @property
    def confidence(self) -> float:
        s, f = max(0, self.success or 0), max(0, self.failure or 0)
        return (s + 1.0) / (s + f + 2.0)

@dataclass
class Trajectory:
    task: str
    session_id: str
    agent_id: str = "agent"
    events: List[Event] = field(default_factory=list)
    final_answer: str = ""
    success: Optional[bool] = None
    score: float = 0.0
    reflections: List[str] = field(default_factory=list)
    model_version: str = "base"
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("traj"))
    created_at: float = field(default_factory=time.time)

    def add(self, type: EventType, content: Dict[str, Any], parent: Optional[str] = None) -> Event:
        ev = Event(type=type, session_id=self.session_id, agent_id=self.agent_id, content=content, parent=parent)
        self.events.append(ev)
        return ev

    @property
    def n_steps(self) -> int:
        return sum(1 for e in self.events if e.type == EventType.ACTION)

def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
