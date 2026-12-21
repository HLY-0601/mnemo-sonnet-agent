# Changelog

## 2026-12-21 大更新

安全与正确性修复（审计发现 50 余处，逐项修复并加回归测试）：

- 工具层：参数白名单（拒绝注入 `root`）、路径 realpath 越界校验、文件读写限额；`fresh_workspace` 默认关且删除前校验；`safe_exec` 真超时、`safe_eval` 幂量级上限。
- 记忆层：损坏 JSON 隔离备份不静默覆盖、原子写；向量索引维度校验；技能库补 `add()`、中文搜索、validate/execute 真判失败；recall 合并情景+语义层并设阈值。
- 级联：硬特征不再劫持搜索任务、参数整串提取、calculator 负号/千分位/年份跳过、observation 后收尾、工具白名单校验、file_write 内容提取。
- 模型层：未知 kind 报错不静默降级 Mock；API 超时/状态码/content 空值处理；numpy 模型防 NaN、保存建目录、`allow_pickle=False` 加载。
- 编排层：Workspace 路径逃逸与危险根目录拒绝；Orchestrator 真拓扑执行，环/未知依赖报错，不再假报完成。
- 进化层：SFT 样本过滤与协议 JSON 统一（`final` 键）；评测逐题隔离异常；持平不再晋升；旧 sft.jsonl 失效处理。
- 新增 `tests/test_regressions.py`（12 项回归测试），CI 同步运行。
