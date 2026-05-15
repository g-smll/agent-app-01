"""
planner.py — 规划器模块

提供 Router（路由判断）和 Planner（任务分解）功能，
将用户请求分为直接回答或多步规划执行两种路径。
"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage


# ──────────────────────────────────────────────
# 提示词常量
# ──────────────────────────────────────────────

ROUTER_PROMPT = """你是一个请求路由判断器。你的任务是判断用户的请求属于以下哪种类型：

- "direct": 简单问题，可以直接回答，无需调用多个工具或分步执行。
- "plan": 复合任务，需要调用多个技能或进行多步规划才能完成。

判断规则：
1. 如果用户的请求只涉及单一信息查询或简单对话，返回 "direct"。
2. 如果用户的请求涉及多个步骤、多个工具调用、或需要综合多种信息，返回 "plan"。

你只能返回 "plan" 或 "direct"，不要输出任何其他内容。"""

PLANNER_PROMPT = """你是一个任务规划器。根据用户的请求和可用的技能列表，将复合任务分解为有序的子任务步骤。

{skill_menu}

请将用户的请求分解为一个 JSON 数组，每个元素代表一个子任务步骤，格式如下：
[
  {{"step": 1, "skill_name": "技能调用名", "params": "参数字符串", "description": "步骤描述"}},
  {{"step": 2, "skill_name": "技能调用名", "params": "参数字符串", "description": "步骤描述", "depends_on": [1]}}
]

规则：
1. step: 步骤编号，从 1 开始递增。
2. skill_name: 必须是可用技能列表中的调用名。
3. params: 传给技能的参数字符串（空格分隔）。
4. description: 简短描述该步骤的目的。
5. depends_on: 可选，表示该步骤依赖哪些前置步骤的结果。

只输出 JSON 数组，不要输出其他内容。"""

SUMMARIZER_PROMPT = """你是一个结果汇总助手。用户提出了一个复合问题，系统已经分步执行并获取了各步骤的结果。

请根据用户的原始问题和各步骤执行结果，整合为一份连贯、自然、有条理的最终回答。

要求：
1. 回答要完整覆盖用户的原始问题。
2. 语言自然流畅，避免罗列原始数据。
3. 如果某个步骤执行失败，请在回答中说明该部分信息暂时无法获取。
4. 使用中文回答。"""


# ──────────────────────────────────────────────
# 核心函数
# ──────────────────────────────────────────────

def route_request(model, user_message: str) -> str:
    """
    路由判断：调用 LLM 判断用户请求是简单问题还是需要多步规划。

    返回: "plan" 或 "direct"
    """
    messages = [
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=user_message),
    ]
    response = model.invoke(messages)
    result = response.content.strip().lower()

    # 容错：只接受合法值，默认降级为 direct
    if result in ("plan", "direct"):
        return result
    # 尝试从响应中提取关键词
    if "plan" in result:
        return "plan"
    return "direct"


def generate_plan(model, user_message: str, skill_menu: str) -> list[dict]:
    """
    任务分解：调用 LLM 将用户的复合请求分解为结构化的子任务列表。

    返回: 子任务字典列表，每个字典包含 step, skill_name, params, description 等字段。
    """
    # 注入技能菜单到提示词模板
    planner_prompt = PLANNER_PROMPT.format(skill_menu=skill_menu)

    messages = [
        SystemMessage(content=planner_prompt),
        HumanMessage(content=user_message),
    ]
    response = model.invoke(messages)
    raw_output = response.content.strip()

    # 健壮的 JSON 解析
    return _parse_json_output(raw_output)


def summarize_results(model, user_message: str, results: dict) -> str:
    """
    结果汇总：将多步执行结果整合为一份连贯的最终回答。

    参数:
        model: ChatOpenAI 实例
        user_message: 用户原始问题
        results: 各步骤执行结果，格式为 {step_number: result_string}

    返回: 综合回答字符串
    """
    # 构建结果摘要文本
    results_text = _format_results(results)

    messages = [
        SystemMessage(content=SUMMARIZER_PROMPT),
        HumanMessage(content=f"用户原始问题：{user_message}\n\n各步骤执行结果：\n{results_text}"),
    ]
    response = model.invoke(messages)
    return response.content.strip()


# ──────────────────────────────────────────────
# 内部辅助函数
# ──────────────────────────────────────────────

def _parse_json_output(raw: str) -> list[dict]:
    """
    健壮的 JSON 解析：先尝试直接解析，失败后尝试提取 markdown 代码块中的 JSON。
    """
    # 第一次尝试：直接解析
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # 第二次尝试：提取 ```json ... ``` 代码块
    code_block_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
    if code_block_match:
        try:
            parsed = json.loads(code_block_match.group(1).strip())
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # 第三次尝试：查找第一个 [ ... ] 结构
    bracket_match = re.search(r"\[.*\]", raw, re.DOTALL)
    if bracket_match:
        try:
            parsed = json.loads(bracket_match.group(0))
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # 解析失败，返回空列表
    return []


def _format_results(results: dict) -> str:
    """将步骤执行结果字典格式化为可读文本。"""
    lines = []
    for step_num in sorted(results.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
        lines.append(f"步骤 {step_num}: {results[step_num]}")
    return "\n".join(lines)
