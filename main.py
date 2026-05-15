"""
main.py — 自定义 LangGraph StateGraph 智能体

实现 Router → (direct 路径 | plan 路径) 的双路径架构：
  - direct 路径: 使用 ReAct Agent 直接回答简单问题
  - plan 路径: Planner → Executor 循环 → Summarizer 处理复合任务
"""

import os
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from skill_loader import load_all_skills
from planner import route_request, generate_plan, summarize_results

# ──────────────────────────────────────────────
# 初始化：加载环境变量、Skills、模型
# ──────────────────────────────────────────────

load_dotenv()

# 动态加载所有 Skills
tools, skill_prompt_section = load_all_skills()

# execute_skill 工具引用（用于 executor_node 直接调用）
execute_skill_tool = tools[0]

# 创建 LLM 实例
model = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "deepseek-v4-pro"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE"),
)

# 构建系统提示词（用于 direct 路径的 ReAct Agent）
system_prompt = f"""你是智能助手。你可以通过调用工具来帮助用户完成各种任务。

{skill_prompt_section}

当用户的请求匹配某个技能时，请使用 execute_skill 工具来执行相应的技能脚本。"""

# 创建 ReAct Agent（用于 direct 路径，保留完整工具调用能力）
react_agent = create_react_agent(model, tools=tools, prompt=system_prompt)


# ──────────────────────────────────────────────
# State 定义
# ──────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话消息历史
    plan: list[dict]                         # 任务计划步骤列表
    results: dict                            # {step_number: result_string}
    current_step: int                        # 当前执行到第几步
    route: str                               # "plan" 或 "direct"


# ──────────────────────────────────────────────
# 节点实现
# ──────────────────────────────────────────────

def router_node(state: AgentState) -> dict:
    """路由节点：判断用户请求走 direct 还是 plan 路径。"""
    # 从消息历史中取最后一条用户消息
    user_message = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("role") == "user"):
            user_message = msg.content if isinstance(msg, HumanMessage) else msg["content"]
            break

    # 调用路由判断
    result = route_request(model, user_message)
    return {"route": result}


def direct_node(state: AgentState) -> dict:
    """直接回答节点：使用 ReAct Agent 处理简单请求（保留工具调用能力）。"""
    # 将消息传递给 react agent 处理
    result = react_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}


def planner_node(state: AgentState) -> dict:
    """规划节点：将复合任务分解为多步子任务计划，并将计划输出为可见消息。"""
    # 提取用户原始消息
    user_message = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("role") == "user"):
            user_message = msg.content if isinstance(msg, HumanMessage) else msg["content"]
            break

    # 生成执行计划
    plan_list = generate_plan(model, user_message, skill_prompt_section)

    # 将计划格式化为可读文本，写入 messages 以便 agent-chat-ui 持久展示
    plan_text = "📋 **任务规划：**\n"
    for step in plan_list:
        deps = f" (依赖步骤 {step.get('depends_on', [])})" if step.get('depends_on') else ""
        plan_text += f"\n{step['step']}. {step['description']}{deps}"

    return {
        "plan": plan_list,
        "current_step": 0,
        "results": {},
        "messages": [AIMessage(content=plan_text)],
    }


def executor_node(state: AgentState) -> dict:
    """执行节点：按计划逐步执行 Skill，处理步骤间依赖。"""
    plan = state["plan"]
    current_step = state["current_step"]
    results = state.get("results", {})

    # 获取当前步骤信息
    step = plan[current_step]
    skill_name = step["skill_name"]
    params = step.get("params", "")

    # 处理依赖：将前序步骤结果追加到参数中
    depends_on = step.get("depends_on", [])
    if depends_on:
        dep_texts = []
        for dep_step in depends_on:
            dep_result = results.get(dep_step, "")
            if dep_result:
                dep_texts.append(dep_result)
        if dep_texts:
            # 用换行分隔，将依赖结果追加到参数
            params = params + "\n" + "\n".join(dep_texts) if params else "\n".join(dep_texts)

    # 调用 execute_skill 工具
    result = execute_skill_tool.invoke({"skill_name": skill_name, "params": params})

    # 更新结果（使用步骤编号作为 key）
    step_num = step.get("step", current_step + 1)
    new_results = dict(results)
    new_results[step_num] = result

    return {"results": new_results, "current_step": current_step + 1}


def summarizer_node(state: AgentState) -> dict:
    """汇总节点：将多步执行结果整合为连贯的最终回答。"""
    # 提取用户原始消息
    user_message = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("role") == "user"):
            user_message = msg.content if isinstance(msg, HumanMessage) else msg["content"]
            break

    # 调用汇总函数
    summary = summarize_results(model, user_message, state["results"])
    return {"messages": [AIMessage(content=summary)]}


# ──────────────────────────────────────────────
# 路由函数
# ──────────────────────────────────────────────

def route_decision(state: AgentState) -> str:
    """路由判断：根据 state['route'] 决定下一步走向。"""
    return state["route"]


def check_plan_complete(state: AgentState) -> str:
    """检查计划是否执行完毕。"""
    if state["current_step"] >= len(state["plan"]):
        return "done"
    return "continue"


# ──────────────────────────────────────────────
# 构建 StateGraph
# ──────────────────────────────────────────────

graph = StateGraph(AgentState)

# 添加节点
graph.add_node("router", router_node)
graph.add_node("direct", direct_node)
graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)
graph.add_node("summarizer", summarizer_node)

# 设置入口点
graph.set_entry_point("router")

# 添加边和条件边
graph.add_conditional_edges("router", route_decision, {"direct": "direct", "plan": "planner"})
graph.add_edge("planner", "executor")
graph.add_conditional_edges("executor", check_plan_complete, {"continue": "executor", "done": "summarizer"})
graph.add_edge("direct", END)
graph.add_edge("summarizer", END)

# 编译图，导出 agent 变量（langgraph.json 指向 ./main.py:agent）
agent = graph.compile()


# ──────────────────────────────────────────────
# 直接运行入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    res = agent.invoke({
        "messages": [{"role": "user", "content": "我下周要去杭州出差3天，帮我做一下出行准备"}]
    })
    # 打印最后一条消息
    print(res["messages"][-1].content)
