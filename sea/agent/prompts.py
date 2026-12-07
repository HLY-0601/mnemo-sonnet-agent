"""sea.agent.prompts — ReAct Agent 的提示词模板。

与 sea/agent/react.py 的调用点一一对应：
- SYSTEM.format(tools=..., memory=..., fewshot=...)
- OBSERVATION.format(result=...)
- STEP_HINT / FINALIZE（纯字符串，react.py 原样追加为 user 消息）
- REFLECT.format(task=..., answer=..., reason=...)
- fewshot_prompt() -> str

协议约定与 sea/model/base.py 的 MockBackend 对齐：
- 模型每步只输出一个 JSON 对象：调工具用
  {"thought":..., "action": {"tool":..., "args": {...}}}，
  作答用 {"thought":..., "final":...}。
- OBSERVATION 以「观察：」开头 —— MockBackend 按此识别观察消息并
  回以 {"thought":..., "final": "根据工具结果：…"}。
- REFLECT 文案含「反思」与「失败」—— MockBackend 命中该组合时返回
  {"diagnosis", "lesson", "next_plan"} 三段复盘 JSON，react._reflect
  正是按这三个键拼接经验文本的。
- STEP_HINT / FINALIZE 不得出现「反思/复盘 + 失败」的组合，也不得以
  「观察：/observation:」开头，否则会误触发 MockBackend 的其他分支。

注意：SYSTEM / OBSERVATION / REFLECT 都会过 str.format，模板里的
字面大括号必须双写 {{}}，只有花括号占位符是单写。
"""
from __future__ import annotations

SYSTEM = """你是一个 ReAct 智能体：交替进行思考（Thought）与行动（Action），借助工具完成任务，而不是凭记忆直接作答。


{tools}


{memory}


每一步只输出一个 JSON 对象，不要有任何前缀、解释或 markdown 代码块。两种形态二选一：
1. 调用工具：{{"thought": "你的简短思考", "action": {{"tool": "工具名", "args": {{"参数名": "参数值"}}}}}}
2. 给出最终答案：{{"thought": "你的简短思考", "final": "最终答案"}}
也可以用 finish 工具结束任务（args 里给 answer），效果与 final 相同。


- 涉及计算、查证、读写文件时，必须先调用工具核实，不要心算或凭印象作答。
- 查新知识（概念、文档、外部信息）用 search；只有回忆自己过去的记录与经验时才用 memory_search，不要混淆。
- 只有用户原话里已经写出代码时才用 python_exec，不要为了查名词自己编代码。
- 每次只调用一个工具；拿到观察结果后再决定下一步。
- 参数必须原样取自用户任务或观察结果，不要改写、不要编造。
- 信息足够时立刻用 final 作答，不要重复调用已经拿过结果的工具。


{fewshot}"""

OBSERVATION = """观察：{result}"""

STEP_HINT = ("请根据上面的观察结果继续下一步：还需要信息就再调用一个工具，"
             "信息已足够就直接输出 final 给出最终答案。只输出一个 JSON 对象。")

FINALIZE = ("步数即将用完，请立即根据已有的观察结果输出 final 给出最终答案，"
            "不要再调用工具。只输出一个 JSON 对象。")

REFLECT = """上一轮任务失败了，请做一次复盘反思，找出问题出在哪、教训是什么、下次怎么做。

任务：{task}
上一轮的回答：{answer}
失败原因：{reason}

只输出一个 JSON 对象，不要有任何其他文字，格式为：
{{"diagnosis": "失败根源的诊断", "lesson": "应当吸取的教训", "next_plan": "下一次的具体行动计划"}}"""


def fewshot_prompt() -> str:
    """给模型的完整示例回合：措辞与工具集和 MockBackend / tools.py 保持一致。"""
    return """用户：计算 (12 + 8) * 3 等于多少？
助手：{"thought": "需要先核实信息，调用 calculator", "action": {"tool": "calculator", "args": {"expression": "(12 + 8) * 3"}}}
观察：60
助手：{"thought": "工具已返回结果", "final": "根据工具结果：(12 + 8) * 3 = 60"}

用户：什么是 Transformer？
助手：{"thought": "需要先核实信息，调用 search", "action": {"tool": "search", "args": {"query": "什么是 Transformer？"}}}
观察：- Transformer 由 Vaswani 等人在 2017 年提出，核心是自注意力机制。
助手：{"thought": "工具已返回结果", "final": "根据工具结果：Transformer 由 Vaswani 等人在 2017 年提出，核心是自注意力机制。"}"""
