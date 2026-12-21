"""文本向量化：默认零依赖哈希嵌入，可选 sentence-transformers。"""
from __future__ import annotations
import hashlib, inspect, re, sys
from typing import List
import numpy as np

# CJK 字符段（汉字 + 假名 + 谚文）：按连续段切 unigram+bigram，
# 单字查询（如「猫」）也能与长句匹配，不再只有 bigram。
_CJK_RUN = re.compile(r"[一-鿿㐀-䶿぀-ヿ가-힣]+")
_LATIN_WORD = re.compile(r"[a-z0-9]+")


class Embedder:
    name = "base"
    dim = 256

    def encode(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashingEmbedder(Embedder):
    name = "hashing"

    def __init__(self, dim: int = 256, ngram: int = 2):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"HashingEmbedder dim 必须是正整数，收到 {dim!r}")
        if isinstance(ngram, bool) or not isinstance(ngram, int) or ngram <= 0:
            raise ValueError(f"HashingEmbedder ngram 必须是正整数，收到 {ngram!r}")
        self.dim = dim
        self.ngram = ngram

    def _tokens(self, text: str) -> List[str]:
        t = str(text).lower()
        toks: List[str] = list(_LATIN_WORD.findall(t))
        for run in _CJK_RUN.findall(t):
            toks.extend(run)  # unigram
            if self.ngram > 1:
                toks.extend(run[i:i + self.ngram]
                            for i in range(max(0, len(run) - self.ngram + 1)))
        return toks or ([t] if t else ["<empty>"])

    def encode(self, texts: List[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts or [])
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            vec = out[i]
            for tok in self._tokens(text):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 20) & 1 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        return out


class STEmbedder(Embedder):
    name = "st"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        if self.dim <= 0:
            raise ValueError(f"STEmbedder 维度异常: {self.dim}")

    def encode(self, texts: List[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in (texts or [])]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = self.model.encode(texts, normalize_embeddings=True)
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (len(texts), self.dim):
            raise ValueError(f"STEmbedder 输出 shape 异常: {arr.shape}")
        return arr


_KIND_ALIASES = {
    "hashing": "hashing", "hash": "hashing",
    "st": "st", "sentence-transformers": "st", "sentence_transformers": "st",
    "sbert": "st",
}


def _filtered_kwargs(cls, kwargs: dict) -> dict:
    """只保留 cls.__init__ 认识的 kwargs（回退时过滤掉另一实现的参数）。"""
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    kept = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(kept))
    if dropped:
        print(f"[memory] {cls.__name__} 忽略未知参数: {', '.join(dropped)}",
              file=sys.stderr)
    return kept


def build_embedder(kind: str = "hashing", **kwargs) -> Embedder:
    """按 kind 构建嵌入器；未知 kind 直接报错，ST 不可用时带过滤参数回退哈希。"""
    normalized = _KIND_ALIASES.get(str(kind or "hashing").strip().lower())
    if normalized is None:
        raise ValueError(
            f"未知 embedder kind: {kind!r}（可用: hashing / st / sentence-transformers / sbert）")
    if normalized == "st":
        try:
            return STEmbedder(**_filtered_kwargs(STEmbedder, kwargs))
        except Exception as e:
            print(f"[memory] sentence-transformers 不可用({e})，回退哈希嵌入",
                  file=sys.stderr)
            return HashingEmbedder(**_filtered_kwargs(HashingEmbedder, kwargs))
    return HashingEmbedder(**_filtered_kwargs(HashingEmbedder, kwargs))
