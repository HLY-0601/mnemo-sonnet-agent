"""numpy 语言模型（手写 Transformer：前向 + 反向训练 + 约束解码推理）。

权重格式与 models/mnemo_load.py 的独立推理脚本完全一致：
npz 内含 __cfg__ / __vocab__ / __meta__ 三个 JSON 串，其余键为
``P::<参数名>`` 数组。两边训出的 .npz 可以互换加载。

模型学的是 Agent 决策协议：输入 ``TASK:{task}|OUT:``，输出工具调用
JSON。参数值靠三层约束解码从输入里「抄」，不靠背。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

SPECIALS = ["<pad>", "<eos>", "<bos>"]
PAD, EOS, BOS = SPECIALS

DEFAULT_TOKEN_RE = r"\s|[^\s]"
_TOKEN_RE = re.compile(DEFAULT_TOKEN_RE, re.UNICODE)


def tokenize(text: str):
    return _TOKEN_RE.findall(text)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)


def _ln_forward(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    xn = xc / std
    return xn * g + b, (xn, std, g)


def _ln_backward(dy, cache):
    xn, std, g = cache
    T, D = dy.shape
    dg = (dy * xn).sum(axis=0)
    db = dy.sum(axis=0)
    dxn = dy * g
    dx = (dxn - dxn.mean(axis=-1, keepdims=True)
          - xn * (dxn * xn).mean(axis=-1, keepdims=True)) / std
    return dx, dg, db


class NumpyLM:
    """字符级 Transformer（GPT 结构），参数布局与 mnemo_load.py 一致。"""

    ARG_KEYS = ("expression", "query", "path", "code", "content", "command")
    LEGAL_KEYS = ("thought", "action", "final", "tool", "args") + ARG_KEYS
    WORD_KEYS = ("query", "path", "content", "command")
    _SEP = set(" \t\n\"',;:")

    def __init__(self, vocab: List[str], d_model: int = 64, n_head: int = 4,
                 n_layer: int = 3, max_len: int = 192, seed: int = 0):
        if not vocab:
            raise ValueError("vocab 不能为空")
        if len(set(vocab)) != len(vocab):
            raise ValueError("vocab 含重复 token")
        missing = [s for s in SPECIALS if s not in vocab]
        if missing:
            raise ValueError(f"vocab 缺少特殊 token: {missing}")
        for name, val in (("d_model", d_model), ("n_head", n_head),
                          ("n_layer", n_layer), ("max_len", max_len)):
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"{name} 必须为正整数，得到 {val!r}")
        if d_model % n_head != 0:
            raise ValueError(
                f"d_model({d_model}) 必须能被 n_head({n_head}) 整除")
        if max_len < 4:
            raise ValueError(f"max_len 至少为 4，得到 {max_len}")
        self.itos = list(vocab)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.cfg = {"d_model": d_model, "n_head": n_head,
                    "n_layer": n_layer, "max_len": max_len}
        rng = np.random.default_rng(seed)
        self.P = self._init_params(rng)
        self.steps_trained = 0

    # ── 参数 ──────────────────────────────────────────────────────────
    def _init_params(self, rng) -> Dict[str, np.ndarray]:
        D, V, L, T = self.cfg["d_model"], len(self.itos), self.cfg["n_layer"], self.cfg["max_len"]

        def w(fan_in, shape):
            return rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=shape)

        P = {"Wte": w(D, (V, D)), "Wpe": np.zeros((T, D)),
             "lnf.g": np.ones(D), "lnf.b": np.zeros(D), "Wlm": w(D, (D, V))}
        for i in range(L):
            P[f"b{i}.ln1.g"] = np.ones(D)
            P[f"b{i}.ln1.b"] = np.zeros(D)
            for nm in ("Wq", "Wk", "Wv", "Wo"):
                P[f"b{i}.{nm}"] = w(D, (D, D))
            P[f"b{i}.ln2.g"] = np.ones(D)
            P[f"b{i}.ln2.b"] = np.zeros(D)
            P[f"b{i}.W1"] = w(D, (D, 4 * D))
            P[f"b{i}.b1"] = np.zeros(4 * D)
            P[f"b{i}.W2"] = w(4 * D, (4 * D, D))
            P[f"b{i}.b2"] = np.zeros(D)
        return P

    @property
    def n_params(self) -> int:
        return int(sum(p.size for p in self.P.values()))

    # ── 前向（带缓存，供训练） ────────────────────────────────────────
    def _forward_cache(self, ids: np.ndarray):
        P, cfg = self.P, self.cfg
        D, H = cfg["d_model"], cfg["n_head"]
        Dh = D // H
        T = ids.shape[0]
        x = P["Wte"][ids] + P["Wpe"][:T]
        causal = np.tril(np.ones((T, T)))
        layers = []
        for i in range(cfg["n_layer"]):
            h, ln1 = _ln_forward(x, P[f"b{i}.ln1.g"], P[f"b{i}.ln1.b"])
            q = (h @ P[f"b{i}.Wq"]).reshape(T, H, Dh).transpose(1, 0, 2)
            k = (h @ P[f"b{i}.Wk"]).reshape(T, H, Dh).transpose(1, 0, 2)
            v = (h @ P[f"b{i}.Wv"]).reshape(T, H, Dh).transpose(1, 0, 2)
            S = (q @ k.transpose(0, 2, 1)) / np.sqrt(Dh)
            S = np.where(causal[None] > 0, S, -1e9)
            A = _softmax(S, axis=-1)
            o = (A @ v).transpose(1, 0, 2).reshape(T, D)
            x = x + o @ P[f"b{i}.Wo"]
            h2, ln2 = _ln_forward(x, P[f"b{i}.ln2.g"], P[f"b{i}.ln2.b"])
            a1 = h2 @ P[f"b{i}.W1"] + P[f"b{i}.b1"]
            r = np.maximum(a1, 0.0)
            x = x + r @ P[f"b{i}.W2"] + P[f"b{i}.b2"]
            layers.append({"h": h, "ln1": ln1, "q": q, "k": k, "v": v, "A": A,
                           "o": o, "h2": h2, "ln2": ln2, "a1": a1, "r": r})
        hf, lnf = _ln_forward(x, P["lnf.g"], P["lnf.b"])
        logits = hf @ P["Wlm"]
        return logits, {"x0": x, "layers": layers, "hf": hf, "lnf": lnf}

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """推理用前向：输入 (B, T) 返回 (B, T, V) logits（与 mnemo_load 同构）。"""
        out = []
        for row in np.atleast_2d(idx):
            logits, _ = self._forward_cache(row)
            out.append(logits)
        return np.stack(out)

    # ── 训练 ──────────────────────────────────────────────────────────
    def encode_example(self, task: str, output: str) -> Tuple[List[int], int]:
        """编码一条样本，保证至少有 1 个输出 token 被监督。

        超长时旧版直接截断到 max_len：prompt 本身超长会把输出段
        全部截掉，mask 和为 0，loss 变 NaN 并毒化全部权重。
        现在：输出段优先保留（超长则截输出但保住末尾 EOS），
        prompt 截左保右（保住 ``|OUT:`` 尾部与 BOS）。
        """
        max_len = self.cfg["max_len"]
        prompt = f"TASK:{task}|OUT:"
        p_ids = [self.stoi[BOS]] + self._enc(prompt)
        o_ids = self._enc(output) + [self.stoi[EOS]]
        if len(p_ids) + len(o_ids) <= max_len:
            return p_ids + o_ids, len(p_ids)
        if len(o_ids) >= max_len - 1:
            # 输出本身就超长：只留 BOS + 输出前段 + EOS。
            keep = o_ids[: max_len - 2] + [self.stoi[EOS]]
            return [self.stoi[BOS]] + keep, 1
        room = max_len - len(o_ids)  # prompt 可用长度（含 BOS）
        p_kept = [p_ids[0]] + p_ids[-(room - 1):] if room > 1 else [p_ids[0]]
        return p_kept + o_ids, len(p_kept)

    def _enc(self, s: str) -> List[int]:
        return [self.stoi[t] for t in tokenize(s) if t in self.stoi]

    def _loss_grads(self, ids_list: List[int], prompt_len: int):
        if len(ids_list) < 2:
            raise ValueError(f"样本太短（{len(ids_list)} token），无法算 loss")
        if not 1 <= prompt_len < len(ids_list):
            # prompt_len >= len 时输出段为空，mask 和为 0 → NaN。
            raise ValueError(
                f"prompt_len({prompt_len}) 必须在 [1, {len(ids_list)}) 内，"
                "否则没有输出 token 被监督")
        if len(ids_list) > self.cfg["max_len"]:
            raise ValueError(
                f"样本长 {len(ids_list)} 超过 max_len={self.cfg['max_len']}")
        if min(ids_list) < 0 or max(ids_list) >= len(self.itos):
            raise ValueError("样本 token id 超出词表范围")
        ids = np.array(ids_list, dtype=np.int64)
        inp, tgt = ids[:-1], ids[1:]
        logits, cache = self._forward_cache(inp)
        T = inp.shape[0]
        probs = _softmax(logits, axis=-1)
        # 损失只算输出段：目标位置 >= prompt_len-1 起（即预测首个输出 token 起）
        mask = (np.arange(T) >= prompt_len - 1).astype(np.float64)
        n = mask.sum()
        loss = float(-np.log(probs[np.arange(T), tgt] + 1e-12) @ mask / n)

        dlogits = probs.copy()
        dlogits[np.arange(T), tgt] -= 1.0
        dlogits *= (mask / n)[:, None]

        P, cfg = self.P, self.cfg
        D, H = cfg["d_model"], cfg["n_head"]
        Dh = D // H
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in P.items()}
        grads["Wlm"] = cache["hf"].T @ dlogits
        dhf = dlogits @ P["Wlm"].T
        dx, dg, db = _ln_backward(dhf, cache["lnf"])
        grads["lnf.g"], grads["lnf.b"] = dg, db

        for i in reversed(range(cfg["n_layer"])):
            c = cache["layers"][i]
            # MLP 支路
            dr = dx @ P[f"b{i}.W2"].T
            grads[f"b{i}.W2"] = c["r"].T @ dx
            grads[f"b{i}.b2"] = dx.sum(axis=0)
            da1 = dr * (c["a1"] > 0)
            grads[f"b{i}.W1"] = c["h2"].T @ da1
            grads[f"b{i}.b1"] = da1.sum(axis=0)
            dh2 = da1 @ P[f"b{i}.W1"].T
            dx_mlp, dg, db = _ln_backward(dh2, c["ln2"])
            grads[f"b{i}.ln2.g"], grads[f"b{i}.ln2.b"] = dg, db
            dx = dx + dx_mlp
            # 注意力支路
            do = dx @ P[f"b{i}.Wo"].T
            grads[f"b{i}.Wo"] = c["o"].T @ dx
            dO = do.reshape(T, H, Dh).transpose(1, 0, 2)          # (H,T,Dh)
            dA = dO @ c["v"].transpose(0, 2, 1)                   # (H,T,T)
            dV = c["A"].transpose(0, 2, 1) @ dO                   # (H,T,Dh)
            dS = c["A"] * (dA - (dA * c["A"]).sum(axis=-1, keepdims=True)) / np.sqrt(Dh)
            dQ = dS @ c["k"]                                      # (H,T,Dh)
            dK = dS.transpose(0, 2, 1) @ c["q"]                   # (H,T,Dh)
            dh = (dQ.transpose(1, 0, 2).reshape(T, D) @ P[f"b{i}.Wq"].T
                  + dK.transpose(1, 0, 2).reshape(T, D) @ P[f"b{i}.Wk"].T
                  + dV.transpose(1, 0, 2).reshape(T, D) @ P[f"b{i}.Wv"].T)
            grads[f"b{i}.Wq"] = c["h"].T @ dQ.transpose(1, 0, 2).reshape(T, D)
            grads[f"b{i}.Wk"] = c["h"].T @ dK.transpose(1, 0, 2).reshape(T, D)
            grads[f"b{i}.Wv"] = c["h"].T @ dV.transpose(1, 0, 2).reshape(T, D)
            dx_attn, dg, db = _ln_backward(dh, c["ln1"])
            grads[f"b{i}.ln1.g"], grads[f"b{i}.ln1.b"] = dg, db
            dx = dx + dx_attn

        grads["Wpe"][:T] += dx
        np.add.at(grads["Wte"], inp, dx)
        return loss, grads

    def train(self, examples: List[Tuple[List[int], int]], steps: int = 300,
              batch: int = 16, lr: float = 3e-3, seed: int = 1,
              log_every: int = 0) -> float:
        """Adam 小批量训练。examples 为 encode_example 的产物。返回末步损失。

        无效样本（太短 / prompt_len 越界 / 超 max_len）在开训前
        过滤并出声，绝不让它们把 loss 变成 NaN 毒化权重；
        全部无效则明确报错。
        """
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError(f"steps 必须为正整数，得到 {steps!r}")
        if not isinstance(batch, int) or batch <= 0:
            raise ValueError(f"batch 必须为正整数，得到 {batch!r}")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr 必须为有限正数，得到 {lr!r}")
        valid, dropped = [], 0
        for ids_list, prompt_len in examples or []:
            if (2 <= len(ids_list) <= self.cfg["max_len"]
                    and 1 <= prompt_len < len(ids_list)):
                valid.append((ids_list, prompt_len))
            else:
                dropped += 1
        if dropped:
            print(f"⚠️ [numpy_lm] 丢弃 {dropped} 条无效/超长样本"
                  f"（保留 {len(valid)} 条）")
        if not valid:
            raise ValueError("没有可训练样本（全部无效或为空）")
        examples = valid
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.P.items()}
        v = {k: np.zeros_like(v) for k, v in self.P.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        loss = float("nan")
        for step in range(1, steps + 1):
            idx = rng.integers(0, len(examples), size=batch)
            gsum = {k: np.zeros_like(val) for k, val in self.P.items()}
            loss = 0.0
            for j in idx:
                l, g = self._loss_grads(*examples[int(j)])
                loss += l / batch
                for k in gsum:
                    gsum[k] += g[k] / batch
            if not math.isfinite(loss):
                raise RuntimeError(
                    f"训练 loss 非有限（step {step}: {loss}），已停训，"
                    "权重未被本步更新")
            for k, p in self.P.items():
                g = np.clip(gsum[k], -5.0, 5.0)
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * g * g
                mh = m[k] / (1 - b1 ** step)
                vh = v[k] / (1 - b2 ** step)
                p -= lr * mh / (np.sqrt(vh) + eps)
            self.steps_trained += 1
            if log_every and step % log_every == 0:
                print(f"  step {step}/{steps}  loss {loss:.4f}")
        return loss

    # ── 存取（与 mnemo_load.py 互换） ─────────────────────────────────
    def save(self, path: str, version: str = "", trained_on: str = "") -> str:
        """保存权重，返回实际落盘路径。

        父目录不存在则创建；路径缺 ``.npz`` 后缀时补上——
        np.savez 本来就会悄悄补后缀，旧版调用方以为文件在
        ``path``、实际在 ``path.npz``，对不上。
        """
        path = os.path.expanduser(str(path))
        if not path.endswith(".npz"):
            path += ".npz"
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        meta = {
            "model_family": "Mnemo-Sonnet",
            "version": version,
            "arch": (f"char-transformer d{self.cfg['d_model']} "
                     f"L{self.cfg['n_layer']} H{self.cfg['n_head']}"),
            "n_params": self.n_params,
            "vocab_size": len(self.itos),
            "steps": self.steps_trained,
            "trained_on": trained_on,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tokenizer_pattern": DEFAULT_TOKEN_RE,
        }
        data = {f"P::{k}": val for k, val in self.P.items()}
        data["__cfg__"] = np.array(json.dumps(self.cfg))
        data["__vocab__"] = np.array(json.dumps(self.itos, ensure_ascii=False))
        data["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
        # 用文件句柄写，np.savez 不会再改名。
        with open(path, "wb") as f:
            np.savez(f, **data)
        return path

    @classmethod
    def load(cls, path: str):
        path = os.path.expanduser(str(path))
        # allow_pickle=False：权重文件可能来自外部，绝不反序列化 pickle。
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in ("__cfg__", "__vocab__", "__meta__")
                       if k not in z.files]
            if missing:
                raise ValueError(f"权重文件缺键 {missing}: {path}")
            cfg = json.loads(str(z["__cfg__"]))
            itos = json.loads(str(z["__vocab__"]))
            meta = json.loads(str(z["__meta__"]))
            params = {k[3:]: z[k].astype(np.float64)
                      for k in z.files if k.startswith("P::")}
        if not isinstance(cfg, dict) or not isinstance(itos, list) or not itos:
            raise ValueError(f"权重文件 cfg/vocab 格式不对: {path}")
        # 借 __init__ 的参数校验（构造一个空壳只为校验 cfg/vocab）。
        probe = cls.__new__(cls)
        try:
            d_model = int(cfg["d_model"]); n_head = int(cfg["n_head"])
            n_layer = int(cfg["n_layer"]); max_len = int(cfg["max_len"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"权重文件 cfg 不完整: {cfg!r}") from e
        if d_model <= 0 or n_head <= 0 or d_model % n_head != 0 \
                or n_layer <= 0 or max_len < 4:
            raise ValueError(f"权重文件 cfg 参数非法: {cfg!r}")
        if any(s not in itos for s in SPECIALS):
            raise ValueError("权重文件 vocab 缺少特殊 token")
        expected = {"Wte": (len(itos), d_model), "Wpe": (max_len, d_model),
                    "Wlm": (d_model, len(itos))}
        for key, shape in expected.items():
            if key not in params:
                raise ValueError(f"权重文件缺参数 {key}: {path}")
            if params[key].shape != shape:
                raise ValueError(
                    f"权重参数 {key} 形状 {params[key].shape} 与 cfg/vocab "
                    f"期望 {shape} 不符")
        for i in range(n_layer):
            for nm in ("Wq", "Wk", "Wv", "Wo"):
                key = f"b{i}.{nm}"
                if key not in params or params[key].shape != (d_model, d_model):
                    raise ValueError(f"权重参数 {key} 缺失或形状不对")
        obj = probe
        obj.itos = itos
        obj.stoi = {c: i for i, c in enumerate(itos)}
        obj.cfg = {"d_model": d_model, "n_head": n_head,
                   "n_layer": n_layer, "max_len": max_len}
        obj.P = params
        obj.steps_trained = int(meta.get("steps", 0)) if isinstance(meta, dict) else 0
        return obj, meta if isinstance(meta, dict) else {}

    # ── 约束解码推理（与 models/mnemo_load.py 同构） ─────────────────
    @staticmethod
    def _is_subseq(needle, hay) -> bool:
        n = len(needle)
        if n == 0:
            return True
        return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))

    @staticmethod
    def _scan_string_state(s):
        i, last_open, in_str, esc = 0, None, False, False
        while i < len(s):
            c = s[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str, last_open = False, None
            elif c == '"':
                in_str, last_open = True, i
            i += 1
        if not in_str or last_open is None:
            return None, ""
        prefix = s[last_open + 1:]
        j = last_open - 1
        while j >= 0 and s[j] in " \t\n":
            j -= 1
        if j < 0:
            return "key", prefix
        return ("value", prefix) if s[j] == ":" else ("key", prefix)

    def _word_start_flags(self, src_ids):
        flags, prev_sep = [False] * len(src_ids), True
        for i, tid in enumerate(src_ids):
            c = self.itos[tid] if tid < len(self.itos) else ""
            flags[i] = bool(prev_sep and c and c not in self._SEP
                            and c.strip() and ord(c) < 128)
            prev_sep = (not c.strip()) or (c in self._SEP) or ord(c) >= 128
        return flags

    def _copy_mask(self, logits, gen_ids, src_ids):
        """约束解码三层：键名白名单 → 词首起点 → 完整词闭合。"""
        generated = "".join(self.itos[i] for i in gen_ids if i < len(self.itos))
        q = self.stoi.get('"')
        kind, prefix = self._scan_string_state(generated)

        if kind == "key":
            cands = [k for k in self.LEGAL_KEYS if k.startswith(prefix)]
            if not cands:
                allowed = {q} if q is not None else set()
            else:
                nxt = {c[len(prefix)] for c in cands if len(c) > len(prefix)}
                allowed = {self.stoi[c] for c in nxt if c in self.stoi}
                if prefix in self.LEGAL_KEYS and q is not None:
                    allowed.add(q)
            return self._apply(logits, allowed)

        if kind != "value":
            return logits

        matches = list(re.finditer(r'"(\w+)"\s*:\s*"', generated))
        if not matches or matches[-1].group(1) not in self.ARG_KEYS:
            return logits
        key = matches[-1].group(1)
        cut = matches[-1].end()
        if '"' in generated[cut:]:
            return logits
        pos, k = 0, len(gen_ids)
        for i, tid in enumerate(gen_ids):
            pos += len(self.itos[tid]) if tid < len(self.itos) else 0
            if pos >= cut:
                k = i + 1
                break
        value = gen_ids[k:]

        if key not in self.WORD_KEYS:
            src_t = tuple(src_ids)
            allowed = set(src_ids) if not value else {
                t for t in set(src_ids) if self._is_subseq(tuple(value) + (t,), src_t)}
            masked = self._apply(logits, allowed)
            if q is not None and value and masked.max() > -1e29:
                masked[q] = logits[q] - 4.0
            return masked

        chars = [self.itos[t] for t in src_ids if t < len(self.itos)]
        flags = self._word_start_flags(src_ids)
        if not value:
            return self._apply(logits, {t for t, f in zip(src_ids, flags) if f})

        base = tuple(value)
        nxt_chars, complete = set(), False
        for st in range(len(src_ids)):
            if not flags[st]:
                continue
            if tuple(src_ids[st:st + len(base)]) != base:
                continue
            j = st + len(base)
            if j < len(src_ids):
                nxt_chars.add(src_ids[j])
                if chars[j] in self._SEP or ord(chars[j]) >= 128:
                    complete = True
            else:
                complete = True
        allowed = set(nxt_chars)
        if complete and q is not None:
            allowed.add(q)
        return self._apply(logits, allowed)

    def _apply(self, logits, allowed):
        if not allowed:
            return logits
        masked = np.full_like(logits, -1e30)
        for t in allowed:
            if 0 <= t < masked.shape[0]:
                masked[t] = logits[t]
        return logits if masked.max() <= -1e29 else masked

    def infer(self, task: str, max_new: int = 0, constrained: bool = True) -> str:
        if max_new < 0:
            raise ValueError(f"max_new 不能为负，得到 {max_new}")
        prompt = f"TASK:{task}|OUT:"
        ids = [self.stoi[BOS]] + self._enc(prompt)
        n_prompt = len(ids)
        src = self._enc(task)
        eos = self.stoi[EOS]
        max_new = max_new or min(160, self.cfg["max_len"])
        for _ in range(max_new):
            ctx = ids[-self.cfg["max_len"]:]
            logits = self.forward(np.array([ctx]))[0, -1]
            if constrained:
                logits = self._copy_mask(logits, ids[n_prompt:], src)
            nxt = int(np.argmax(logits))
            if nxt == eos:
                break
            ids.append(nxt)
        return "".join(self.itos[i] for i in ids[n_prompt:] if i < len(self.itos))
