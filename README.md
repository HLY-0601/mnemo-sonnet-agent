# Mnemo-Sonnet 记忆驱动的自我进化模型

> 记忆驱动的自我进化模型：能力不只在权重里，而在「权重 × 记忆 × 技能」的闭环中生长。

## 快速开始

```bash
python scripts/run_demo.py
python tests/run_tests.py
python -m unittest discover -s tests
```

## 核心模块

- `sea/agent/` — ReAct Agent + 工具调用
- `sea/memory/` — 记忆引擎（工作/情景/语义/程序四层）
- `sea/evolution/` — 自动进化闭环
- `sea/fusion/` — 融合层
- `sea/orch/` — 多 Agent 编排

## 模型卡

详见 [MODEL_CARD.md](MODEL_CARD.md)

## 子项目：mcpscope

`mcpscope/` 是一个零依赖的 MCP 服务器巡检 / 代理 / 监控 CLI（Go）：
`mcpscope demo` 一条命令跑通巡检与策略拦截，`mcpscope proxy` 在 agent 与
MCP server 之间做工具级拦截。构建：`cd mcpscope && go build .`，
详细用法见 [mcpscope/README.md](mcpscope/README.md)。

## 更新日志

见 [CHANGELOG.md](CHANGELOG.md)；快速上手见 [QUICKSTART.md](QUICKSTART.md)。

## License

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](LICENSE).
