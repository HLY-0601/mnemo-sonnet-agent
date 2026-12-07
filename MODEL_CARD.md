### 实测结果（13 例真 OOD）

| 配置 | 正确率 |
|---|---|
| 协议层单独（evo5 + 三层约束） | 62% |
| **级联（planner + 协议层）** | **100%** |

13 例全部走 rule 提取，零 formatter 回退——规则层是确定性的，planner 想得清楚，协议层就不用干活。

### 三条关键性质（都测了）

**1. 不会比不用更差**
用「只说工具名、不给参数」的弱 planner 测：级联 = 单独 = 71%。planner 想不清楚时自动回退，不会自信地输出错误。

**2. 规则层不编造**
铁律：参数必须是任务里的完整词。用故意编造参数的恶意 planner 验证过——规则层拒绝，回退协议层。**planner 可以想，不能编。**

**3. 收益随 planner 变强**
100% 是模拟 planner（上界），代表架构有效。真实模型效果已于 2026-12-07 本地实测，见文末「实测更新（2026-12-07）」。

### 又踩了同一个坑（第三次）
第一版用 `value in task` 判断参数合法性。planner 说「调用 search 工具」，任务是「什么是Elasticsearch？」——`search` 恰好是 `Elasticsearch` 的子串，朴素检查放行了。

第二版用 `re.split(r"[^\w.\-]+")` 切词，但 Python 的 `\w` 默认匹配中文，「什么是Nginx」被当成一整块，`Nginx` 永远匹配不上。

最终修法：显式按 ASCII 词 / 中文字符分词，中文视为分隔符。「字符串匹配要用词边界」这个教训在本项目第三次出现（前两次：约束解码起点、路径剥离）。

### 实测更新（2026-12-07）

上面表格与三条性质是历史记录：62% 是原作者 evo5 权重的数字，100% 是模拟 planner 的上界。以下是补齐缺失模块后在本地真跑出的结果。

**真模型级联**：planner 换成真模型 Hermes-3-Llama-3.2-3B（GGUF，llama-server 提供 OpenAI 兼容接口，APIBackend 经 `SEA_API_BASE` 接入）：

```bash
llama-server -m Hermes-3-Llama-3.2-3B.Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096
SEA_API_BASE=http://127.0.0.1:8080/v1 SEA_API_KEY=local \
  python scripts/cascade_demo.py --planner api --model hermes-3
```

结果 **12/13 = 92%**，13 例全部走 rule / rule_certain 提取，零 formatter 回退。唯一失败是 planner 自身的工具混淆：「什么是Nginx？」被判成 memory_search（参数 Nginx 抄对了）——正是 planner 模板里专门提醒的 search / memory_search 边界，3B 模型仍会踩。

**协议层权重可复现**：原 evo5 权重未随仓发布（.npz 被 gitignore），62% 无法从克隆复现。现在 `scripts/train_numpy_model.py` 已补齐：合成协议语料（480 对）+ 字符级 Transformer（d64 / L3 / H4，185,152 参数），默认 900 步训出的 `models/mnemo_sonnet_evo1.npz` 末批 loss 0.051，**协议层单独实测 9/13 = 69%**（与原 evo5 不是同一份权重，数字不可直接比较）。失败集中在 calculator 表达式抄写的收尾边界（多抄/少抄一两个字符）与个别工具误判。

```bash
python scripts/train_numpy_model.py --steps 900 --out models/mnemo_sonnet_evo1.npz
python scripts/cascade_demo.py --planner none --evo models/mnemo_sonnet_evo1.npz
```
