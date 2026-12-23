"""可执行技能库（Voyager 风格）。"""
from __future__ import annotations
import math, os, re, sys
from typing import Dict, List, Optional, Tuple, Union
from ..types import Skill
from ..util import read_json, run_isolated, write_json
from .embedder import Embedder

_CJK_RUN = re.compile(r"[一-鿿㐀-䶿぀-ヿ가-힣]+")
_LATIN_WORD = re.compile(r"[a-z0-9]+")


def _search_tokens(text: str) -> set:
    """中英混合分词：英文单词 + CJK unigram/bigram（中文无空格也能检索）。"""
    t = str(text or "").lower()
    toks = set(_LATIN_WORD.findall(t))
    for run in _CJK_RUN.findall(t):
        toks.update(run)
        toks.update(run[i:i + 2] for i in range(len(run) - 1))
    return toks


class SkillLibrary:
    def __init__(self, root: str, embedder: Optional[Embedder] = None):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.embedder = embedder
        self.skills: Dict[str, Skill] = {}
        records = read_json(os.path.join(root, "skills.json"), [])
        if not isinstance(records, list):
            records = []
        for d in records:
            try:
                s = Skill.from_dict(d)
            except Exception as e:  # 坏记录逐条跳过
                print(f"[memory] 跳过坏 Skill 记录: {e}", file=sys.stderr)
                continue
            self.skills[s.name] = s

    # -- 增删 -------------------------------------------------------------
    def add(self, skill: Union[Skill, str], description: str = "", code: str = "",
            **kwargs) -> Skill:
        """添加/更新技能：add(Skill(...)) 或 add(name, description, code, tests=...)。

        同名已存在则替换，version 自动 +1（显式传 version 时以传入为准）。
        """
        if isinstance(skill, Skill):
            if description or code or kwargs:
                raise ValueError("add(Skill) 时不要再传 description/code/其他字段")
            new = skill
        elif isinstance(skill, str):
            new = Skill(name=skill, description=description, code=code, **kwargs)
        else:
            raise ValueError(f"add 需要 Skill 或技能名 str，收到 {type(skill).__name__}")
        if not isinstance(new.name, str) or not new.name.strip():
            raise ValueError("Skill.name 不能为空")
        if not isinstance(new.code, str) or not new.code.strip():
            raise ValueError("Skill.code 不能为空")
        old = self.skills.get(new.name)
        if old is not None and new.version <= old.version:
            new.version = old.version + 1
        self.skills[new.name] = new
        self._save()
        return new

    # 兼容别名
    register = add
    put = add

    def get(self, name: str) -> Optional[Skill]:
        return self.skills.get(name)

    def __len__(self) -> int:
        return len(self.skills)

    # -- 检索 -------------------------------------------------------------
    def search(self, query: str, top_k: int = 1,
               min_confidence: float = 0.0,
               min_score: float = 0.2) -> List[Tuple[Skill, float]]:
        """按相关度检索（0~1 分）：CJK ngram 重叠 + 可选 embedder 余弦取较大者。

        只返回分数 >= min_score 的技能；无命中返回 []，不拿无关技能凑数
        （哈希嵌入对无关文本也有 ~0.1 的碰撞噪声分）。
        """
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            k = 0
        if k <= 0 or not str(query or "").strip():
            return []
        candidates = [s for s in self.skills.values()
                      if s.confidence >= (min_confidence or 0.0)]
        if not candidates:
            return []
        q_tokens = _search_tokens(query)
        embed_scores: Dict[str, float] = {}
        if self.embedder is not None:
            try:
                texts = [query] + [
                    f"{s.name} {s.description} {' '.join(s.tags or [])}"
                    for s in candidates]
                vecs = self.embedder.encode(texts)
                qv = vecs[0]
                qn = float((qv @ qv) ** 0.5)
                for s, v in zip(candidates, vecs[1:]):
                    vn = float((v @ v) ** 0.5)
                    if qn > 0 and vn > 0:
                        embed_scores[s.name] = max(0.0, float(qv @ v) / (qn * vn))
            except Exception as e:  # embedder 挂了退回 ngram 检索，不拖垮 search
                print(f"[memory] skill embedder 检索失败，退回 ngram: {e}",
                      file=sys.stderr)
                embed_scores = {}
        scored: List[Tuple[Skill, float]] = []
        for s in candidates:
            doc = f"{s.name} {s.description} {' '.join(s.tags or [])}"
            d_tokens = _search_tokens(doc)
            overlap = len(q_tokens & d_tokens)
            token_score = 0.0
            if overlap and q_tokens and d_tokens:
                cosine = overlap / math.sqrt(len(q_tokens) * len(d_tokens))
                containment = overlap / min(len(q_tokens), len(d_tokens))
                token_score = max(cosine, 0.8 * containment)
            score = max(token_score, embed_scores.get(s.name, 0.0))
            if str(query).strip() and str(query).strip() in doc:
                score = max(score, 0.9)
            if score >= max(0.0, min_score or 0.0) and score > 0:
                scored.append((s, round(min(1.0, score), 6)))
        scored.sort(key=lambda x: (-x[1], -x[0].confidence, x[0].name))
        return scored[:k]

    # -- 验证 / 执行 --------------------------------------------------------
    def validate(self, skill: Skill, timeout: float = 5.0) -> Tuple[bool, str]:
        """真判失败：技能/测试代码在隔离子进程执行，出错/超时/断言失败返回 False。

        测试与技能代码在同一命名空间执行，tests 里可直接调用 run()；
        tests 定义了 test() 则调用它，只有顶层 assert 也算数。
        """
        if skill is None or not getattr(skill, "tests", ""):
            return False, "无测试"
        if not getattr(skill, "code", ""):
            return False, "无技能代码"
        import ast as _ast
        try:
            code_tree = _ast.parse(skill.code)
            test_tree = _ast.parse(skill.tests)
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"
        if not any(isinstance(n, _ast.FunctionDef) and n.name == "run"
                   for n in code_tree.body):
            return False, "技能代码未定义可调用的 run()"
        has_test = any(isinstance(n, _ast.FunctionDef) and n.name == "test"
                       for n in test_tree.body)
        ok, _, out = run_isolated(f"{skill.code}\n{skill.tests}",
                                  entry="test" if has_test else None,
                                  timeout=timeout)
        return (True, "通过") if ok else (False, out)

    def execute(self, name: str, _timeout: float = 5.0, **kwargs):
        """在隔离子进程执行技能 run(**kwargs)，返回 (结果, 信息)。

        代码出错/无 run/run 抛错/超时都记 failure 并返回 (None, 错误描述)；
        结果须 JSON 可序列化（跨进程回传）。
        """
        s = self.skills.get(name)
        if s is None:
            return None, f"未找到技能: {name}"
        ok, result, out = run_isolated(s.code, entry="run", kwargs=kwargs,
                                       timeout=_timeout)
        if ok:
            s.success = max(0, s.success or 0) + 1
            self._save_quietly()
            return result, "成功"
        s.failure = max(0, s.failure or 0) + 1
        self._save_quietly()
        return None, out

    def _save_quietly(self) -> None:
        try:
            self._save()
        except Exception as e:
            print(f"[memory] 技能库保存失败: {e}", file=sys.stderr)

    def _save(self) -> None:
        write_json(os.path.join(self.root, "skills.json"),
                   [s.to_dict() for s in self.skills.values()])
