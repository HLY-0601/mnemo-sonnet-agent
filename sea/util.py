"""公共工具：受限执行沙箱、文件 IO、时间/文本助手。"""
from __future__ import annotations
import ast, io, json, math, os, signal, sys, tempfile, threading, time
from contextlib import redirect_stdout
from typing import Any, Dict, Optional, Tuple

_ALLOWED_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round,
    "sorted": sorted, "range": range, "enumerate": enumerate, "zip": zip,
    "int": int, "float": float, "str": str, "bool": bool, "list": list,
    "dict": dict, "set": set, "tuple": tuple, "print": print, "isinstance": isinstance,
    # 异常类型：技能代码 raise ValueError(...) 不应变成 NameError
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "RuntimeError": RuntimeError, "KeyError": KeyError, "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError, "AssertionError": AssertionError,
    "StopIteration": StopIteration, "NotImplementedError": NotImplementedError,
}

# safe_eval 量级上限：结果整数最多约 1 万位十进制，序列最多 10 万元素。
_MAX_POW_EXPONENT = 10_000
_MAX_POW_DIGITS = 10_000
_MAX_INT_BITS = 33_219  # ≈ 10_000 位十进制
_MAX_SEQ_LEN = 100_000
_MAX_EXPR_LEN = 10_000
_MAX_EXPR_NODES = 1_000
_MAX_STDOUT_CHARS = 100_000


def _check_eval_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v.bit_length() > _MAX_INT_BITS:
        raise ValueError("计算结果量级过大")
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("计算结果超出浮点范围")
    if isinstance(v, (str, list, tuple, set, dict)) and len(v) > _MAX_SEQ_LEN:
        raise ValueError("计算结果量级过大")
    return v


def _checked_pow(base: Any, exp: Any) -> Any:
    if isinstance(base, (int, float)) and isinstance(exp, (int, float)) \
            and not isinstance(base, bool) and not isinstance(exp, bool):
        if abs(exp) > _MAX_POW_EXPONENT and abs(base) not in (0, 1):
            raise ValueError(f"幂指数过大（上限 {_MAX_POW_EXPONENT}）")
        if exp > 0 and abs(base) > 1:
            digits = exp * math.log10(abs(base))
            if digits > _MAX_POW_DIGITS:
                raise ValueError("幂运算结果量级过大")
        if isinstance(base, float) or isinstance(exp, float):
            if base != 0 and exp != 0:
                log10_abs = exp * math.log10(abs(base))
                if log10_abs > 308:
                    raise ValueError("幂运算结果超出浮点范围")
    try:
        return _check_eval_value(base ** exp)
    except OverflowError as e:
        raise ValueError("幂运算结果量级过大") from e


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)) or node.value is None:
            return _check_eval_value(node.value)
        raise ValueError(f"不允许的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _checked_pow(_eval_node(node.left), _eval_node(node.right))
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Mult):
            # 拦截 'a' * 10**9 / [0] * 大数 这类序列重复放大。
            for seq, n in ((left, right), (right, left)):
                if isinstance(seq, (str, list, tuple)) and isinstance(n, int) \
                        and len(seq) * max(n, 0) > _MAX_SEQ_LEN:
                    raise ValueError("计算结果量级过大")
            if isinstance(left, int) and isinstance(right, int) \
                    and left.bit_length() + right.bit_length() > _MAX_INT_BITS:
                raise ValueError("计算结果量级过大")
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
               ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
        fn = ops.get(type(node.op))
        if fn is None:
            raise ValueError(f"不允许的运算符: {type(node.op).__name__}")
        return _check_eval_value(fn(left, right))
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _check_eval_value(+v)
        if isinstance(node.op, ast.USub):
            return _check_eval_value(-v)
        if isinstance(node.op, ast.Not):
            return not v
        if isinstance(node.op, ast.Invert):
            return _check_eval_value(~v)
        raise ValueError(f"不允许的运算符: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        result = _eval_node(node.values[0])
        for sub in node.values[1:]:
            if isinstance(node.op, ast.And) and not result:
                return result
            if isinstance(node.op, ast.Or) and result:
                return result
            result = _eval_node(sub)
        return result
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        cmp_ops = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
                   ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
                   ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                   ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
        for op, comparator in zip(node.ops, node.comparators):
            fn = cmp_ops.get(type(op))
            if fn is None:
                raise ValueError(f"不允许的比较符: {type(op).__name__}")
            right = _eval_node(comparator)
            if not fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body if _eval_node(node.test) else node.orelse)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = [_eval_node(e) for e in node.elts]
        return _check_eval_value(
            items if isinstance(node, ast.List)
            else tuple(items) if isinstance(node, ast.Tuple) else set(items))
    if isinstance(node, ast.Dict):
        return _check_eval_value({
            _eval_node(k) if k is not None else None: _eval_node(v)
            for k, v in zip(node.keys, node.values)})
    if isinstance(node, ast.Call):
        raise ValueError("表达式中不允许函数调用")
    raise ValueError(f"不允许的语法: {type(node).__name__}")


def safe_eval(expression: str) -> Any:
    """受限算术求值：只允许字面量与运算符，幂/结果量级有上限。"""
    if not isinstance(expression, str):
        raise ValueError("表达式必须是字符串")
    if len(expression) > _MAX_EXPR_LEN:
        raise ValueError("表达式过长")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > _MAX_EXPR_NODES:
        raise ValueError("表达式过于复杂")
    try:
        return _eval_node(tree)
    except RecursionError as e:
        raise ValueError("表达式嵌套过深") from e


class _SafeExecTimeout(BaseException):
    """内部超时信号。用 BaseException 避免被沙箱代码的 except Exception 吞掉。"""


class _LimitedStringIO(io.StringIO):
    def __init__(self, limit: int = _MAX_STDOUT_CHARS):
        super().__init__()
        self._limit = limit
        self._written = 0
        self.truncated = False

    def write(self, s: str) -> int:  # type: ignore[override]
        s = str(s)
        room = self._limit - self._written
        if room <= 0:
            self.truncated = True
            return len(s)
        if len(s) > room:
            super().write(s[:room])
            self._written += room
            self.truncated = True
        else:
            super().write(s)
            self._written += len(s)
        return len(s)


def _exec_with_timeout(code: str, g: Dict[str, Any], timeout: Optional[float]) -> None:
    if timeout is None:
        exec(code, g)
        return
    use_signal = (
        hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread())
    if use_signal:
        def _handler(signum, frame):  # noqa: ANN001
            # 重新布防：即便被 except BaseException 吞掉，下一次仍会打断。
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            raise _SafeExecTimeout()
        old_handler = signal.getsignal(signal.SIGALRM)
        old_delay, old_interval = signal.getitimer(signal.ITIMER_REAL)
        started = time.monotonic()
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            exec(code, g)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            if old_delay > 0:
                remaining = old_delay - (time.monotonic() - started)
                signal.setitimer(signal.ITIMER_REAL, max(remaining, 1e-6), old_interval)
        return
    # 非主线程 / 无 SIGALRM 平台（Windows）：用 settrace 按行检查截止时间。
    # 注意：单个 C 层长调用（如 sum(range(大数))）内部无法被行级追踪打断。
    deadline = time.monotonic() + timeout
    counter = [0]
    old_trace = sys.gettrace()

    def _tracer(frame, event, arg):  # noqa: ANN001
        counter[0] += 1
        if counter[0] % 256 == 0 and time.monotonic() >= deadline:
            raise _SafeExecTimeout()
        if old_trace is not None:
            old_trace(frame, event, arg)
        return _tracer

    sys.settrace(_tracer)
    try:
        exec(code, g)
    finally:
        sys.settrace(old_trace)


def safe_exec(code: str, timeout: float = 5.0,
              extra_globals: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    """受限执行代码，返回 (命名空间, 输出)。

    成功时命名空间 ``__error__`` 为 None、输出为 stdout；
    失败/超时时 ``__error__`` 为 "类型: 信息"（超时为 "TimeoutError: ..."），
    输出在已产生的 stdout 后附 ``[执行错误] ...`` / ``[执行超时] ...`` 标记，
    调用方据此（或 __error__）即可感知失败，不必猜。timeout=None 表示不限时。
    """
    g: Dict[str, Any] = {}
    if extra_globals:
        g.update(extra_globals)
    if not isinstance(g.get("__builtins__"), dict):
        g["__builtins__"] = dict(_ALLOWED_BUILTINS)
    g["__error__"] = None

    def _fail(marker: str, err: str, stdout: str = "") -> Tuple[Dict[str, Any], str]:
        g["__error__"] = err
        out = f"{marker} {err}"
        return g, f"{stdout}\n{out}" if stdout else out

    if not isinstance(code, str):
        return _fail("[执行错误]", f"TypeError: code 必须是 str，收到 {type(code).__name__}")
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
                or not math.isfinite(timeout) or timeout <= 0:
            return _fail("[执行错误]", f"ValueError: timeout 必须为正数或 None，收到 {timeout!r}")
        timeout = float(timeout)
    buf = _LimitedStringIO()
    try:
        with redirect_stdout(buf):
            _exec_with_timeout(code, g, timeout)
    except _SafeExecTimeout:
        return _fail("[执行超时]", f"TimeoutError: 执行超过 {timeout} 秒", buf.getvalue())
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # 含 SystemExit：沙箱代码不得杀死宿主进程
        return _fail("[执行错误]", f"{type(e).__name__}: {e}", buf.getvalue())
    out = buf.getvalue()
    if buf.truncated:
        out += f"\n[输出已截断，上限 {_MAX_STDOUT_CHARS} 字符]"
    return g, out


def safe_exec_failed(namespace: Dict[str, Any], output: str = "") -> Optional[str]:
    """safe_exec 是否失败：失败返回错误描述，成功返回 None。"""
    err = namespace.get("__error__") if isinstance(namespace, dict) else None
    if err:
        return str(err)
    for marker in ("[执行错误]", "[执行超时]"):
        if marker in (output or ""):
            return output[output.index(marker):].strip()
    return None


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _quarantine_corrupt(path: str, reason: str) -> Optional[str]:
    """把损坏文件隔离改名为 *.corrupt-<时间戳> 备份，绝不静默覆盖/丢弃。"""
    stamp = time.strftime("%Y%m%d%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}-{os.getpid()}"
    dest = f"{path}.corrupt-{stamp}"
    try:
        os.replace(path, dest)
    except OSError as e:
        print(f"[util] 损坏文件隔离失败 {path}: {e}", file=sys.stderr)
        return None
    print(f"[util] {path} 损坏（{reason}），已隔离备份为 {dest}", file=sys.stderr)
    return dest


def read_json(path: str, default: Any) -> Any:
    """读 JSON；文件不存在返回 default；损坏/类型不符则隔离备份后返回 default。"""
    if not os.path.exists(path):
        return default
    if not os.path.isfile(path):
        print(f"[util] {path} 不是普通文件，返回默认值", file=sys.stderr)
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        _quarantine_corrupt(path, f"{type(e).__name__}: {e}")
        return default
    if isinstance(default, (list, dict)) and not isinstance(data, type(default)):
        _quarantine_corrupt(
            path, f"顶层类型应为 {type(default).__name__}，实际 {type(data).__name__}")
        return default
    return data


def write_json(path: str, obj: Any) -> None:
    """原子写 JSON：同目录临时文件写完 fsync 后 os.replace，崩溃不留半截文件。"""
    directory = os.path.dirname(os.path.abspath(path))
    ensure_dir(directory)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_jsonl(path: str) -> list:
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue  # 坏行逐条跳过
    return out


def append_jsonl(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def _yaml_scalar(s: str) -> Any:
    s = s.strip()
    if s in ("null", "Null", "NULL", "~", ""):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    return s


def load_config(path: str = "config/default.yaml") -> Dict[str, Any]:
    """零依赖读取 config/default.yaml（只支持两层嵌套 + 标量）。

    文件不存在或为空时返回 {}，调用方自行回退默认值。
    键的对应关系：model.* → build_backend；memory.root/embedder →
    MemoryEngine；agent.* → AgentConfig 同名字段；evolution.* →
    EvolutionLoop（min_score_for_sft→min_score、min_samples_to_train→
    min_samples，其余同名）；workdir 为数据根目录。
    """
    cfg: Dict[str, Any] = {}
    if not os.path.exists(path):
        return cfg
    section: Optional[str] = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, _, val = line.strip().partition(":")
            if indent == 0:
                if val.strip():
                    cfg[key.strip()] = _yaml_scalar(val)
                    section = None
                else:
                    section = key.strip()
                    cfg[section] = {}
            elif section is not None:
                cfg[section][key.strip()] = _yaml_scalar(val)
    return cfg


def recency_score(ts: float, half_life_hours: float = 72.0) -> float:
    age_h = max(0.0, (time.time() - ts) / 3600.0)
    return math.pow(0.5, age_h / max(1e-6, half_life_hours))


def truncate(text: str, n: int = 400) -> str:
    text = str(text)
    n = max(0, n)
    return text if len(text) <= n else text[:n] + "…"
