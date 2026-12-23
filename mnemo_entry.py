#!/usr/bin/env python3
"""PyInstaller 入口（放在仓根目录，与 mnemo.spec 一起用）。

修两个冻结后才暴露的问题，源码模式下行为不变：
1. run_demo 用 __file__ 推 ROOT，冻结后 __file__ 在临时解包目录里，
   config/ 与 models/ 权重按 datas 放在解包根目录，原推导找不到，
   会静默降级成「无权重，纯规则」。这里把 ROOT 指回解包根目录。
2. sea.util.run_isolated 用 [sys.executable, "-I", "-c", runner] 起
   子进程；冻结后 sys.executable 是 exe 本身，会把演示再跑一遍。
   这里让 exe 以 --mnemo-sandbox-child 自调用充当子进程 runner，
   仍是独立子进程 + 超时终止 + 临时 cwd + 最小环境。
   注意：Windows 上没有 bwrap/unshare/rlimit，网络与资源限制弱于
   Linux 版，子进程隔离与受限 builtins 仍在。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

CHILD_FLAG = "--mnemo-sandbox-child"


def _resource_root() -> str:
    # PyInstaller onefile: datas 解包到 sys._MEIPASS；源码模式: 仓根目录
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def _run_child() -> int:
    from sea.util import _CHILD_RUNNER

    exec(compile(_CHILD_RUNNER, "<mnemo-sandbox-child>", "exec"),
         {"__name__": "__main__"})
    return 0


def _frozen_run_isolated(code, entry=None, kwargs=None, timeout=5.0):
    payload = json.dumps({"code": code, "entry": entry, "kwargs": kwargs or {}})
    with tempfile.TemporaryDirectory(prefix="mnemo-sandbox-") as cwd:
        try:
            # Windows onefile 子进程自调用要解包到临时目录：最小环境必须
            # 带上 TEMP/TMP/SYSTEMROOT，否则子 exe 起不来（Linux 无此问题）。
            child_env = {"PATH": os.environ.get("PATH", ""),
                         "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
            for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE"):
                if os.environ.get(k):
                    child_env[k] = os.environ[k]
            proc = subprocess.run(
                [sys.executable, CHILD_FLAG], input=payload,
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", cwd=cwd, env=child_env,
                timeout=timeout + 2)
        except subprocess.TimeoutExpired:
            return False, None, "[执行错误] TimeoutError: 超时已终止"
    try:
        out = json.loads(proc.stdout)
    except (ValueError, TypeError):
        return False, None, f"[执行错误] 子进程异常退出: {(proc.stderr or proc.stdout)[:500]}"
    if not out.get("ok"):
        return False, None, f"[执行错误] {out.get('error')}"
    return True, out.get("result"), out.get("stdout", "")


def main() -> int:
    # Windows 控制台默认 cp1252，demo 里的 ✓/中文会 UnicodeEncodeError；
    # 冻结 exe 不一定吃 PYTHONUTF8，这里直接把输出切到 utf-8。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if CHILD_FLAG in sys.argv[1:]:
        return _run_child()

    root = _resource_root()
    for p in (root, os.path.join(root, "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    if getattr(sys, "frozen", False):
        import sea.agent.tools
        import sea.memory.skill_library
        import sea.util

        sea.util.run_isolated = _frozen_run_isolated
        sea.agent.tools.run_isolated = _frozen_run_isolated
        sea.memory.skill_library.run_isolated = _frozen_run_isolated

    import run_demo

    run_demo.ROOT = root
    run_demo.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
