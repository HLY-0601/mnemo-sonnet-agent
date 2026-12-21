"""向量索引（暴力余弦，万级够用）。"""
from __future__ import annotations
import os, tempfile
from typing import List, Tuple
import numpy as np


class VectorIndex:
    def __init__(self, dim: int, path: str):
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
            raise ValueError(f"VectorIndex dim 必须是正整数，收到 {dim!r}")
        self.dim = int(dim)
        self.path = path
        self.ids: List[str] = []
        self.mat = np.zeros((0, self.dim), dtype=np.float32)
        if os.path.exists(path):
            try:
                with np.load(path, allow_pickle=True) as d:
                    ids = list(d["ids"])
                    mat = np.asarray(d["mat"], dtype=np.float32)
            except Exception as e:
                raise ValueError(f"向量索引文件损坏 {path}: {type(e).__name__}: {e}") from e
            if mat.ndim != 2 or mat.shape[1] != self.dim:
                raise ValueError(
                    f"向量索引维度不符 {path}: 文件 mat shape={mat.shape}，期望 (*, {self.dim})")
            if len(ids) != mat.shape[0]:
                raise ValueError(
                    f"向量索引 ids/mat 错位 {path}: ids {len(ids)} 条，mat {mat.shape[0]} 行")
            if not np.all(np.isfinite(mat)):
                raise ValueError(f"向量索引含 NaN/Inf {path}")
            self.ids = [str(i) for i in ids]
            self.mat = mat

    def _validate_vec(self, vec, what: str = "向量") -> np.ndarray:
        try:
            arr = np.asarray(vec, dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{what} 不是数值向量: {e}") from e
        if arr.shape == (1, self.dim):
            arr = arr[0]
        if arr.shape != (self.dim,):
            raise ValueError(f"{what}维度不符: shape={arr.shape}，期望 ({self.dim},)")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{what}含 NaN/Inf")
        return arr

    def add(self, vec: np.ndarray, idx: str) -> None:
        """校验通过才同时更新 ids 与 mat；失败抛错且两者都不变（不错位）。"""
        if idx is None or str(idx) == "":
            raise ValueError("VectorIndex.add 的 idx 不能为空")
        row = self._validate_vec(vec).reshape(1, self.dim)
        new_mat = np.vstack([self.mat, row]) if len(self.ids) else row.copy()
        # 先算好新矩阵再一起提交，任何失败都不会留下 ids/mat 错位。
        self.mat = new_mat
        self.ids.append(str(idx))

    def remove(self, idx: str) -> bool:
        """删除某 id 的全部行（回滚/清理用），返回是否删到。"""
        keep = [i for i, x in enumerate(self.ids) if x != str(idx)]
        if len(keep) == len(self.ids):
            return False
        self.ids = [self.ids[i] for i in keep]
        self.mat = self.mat[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        return True

    def search(self, q: np.ndarray, top_k: int = 5) -> List[Tuple[float, str]]:
        query = self._validate_vec(q, "查询向量")
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            k = 0
        k = max(0, min(k, len(self.ids)))  # top_k 钳制到 [0, 条数]
        if k == 0:
            return []
        denom = np.linalg.norm(self.mat, axis=1) * np.linalg.norm(query)
        sims = np.divide(self.mat @ query, denom,
                         out=np.zeros(len(self.ids), dtype=np.float64),
                         where=denom > 0)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(float(sims[i]), self.ids[i]) for i in order]

    def save(self) -> None:
        """原子保存：临时文件写完再 os.replace。"""
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, ids=np.array(self.ids), mat=self.mat)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def __len__(self) -> int:
        return len(self.ids)
