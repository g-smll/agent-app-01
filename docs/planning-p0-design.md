# Planning P0: 显式任务分解实现方案

## 架构升级概览

```
当前：  用户 → create_agent(ReAct循环) → 回答

升级后：
        ┌───────────┐     ┌──────────┐     ┌───────────┐
用户 →  │  Router   │ ──► │ Planner  │ ──► │ Executor  │ ──► Summarizer ──► 回答
        │ (判断复杂度)│     │ (分解任务) │     │ (逐步执行) │
        └─────┬─────┘     └──────────┘     └───────────┘
              │
              └─── 简单问题 ──► 直接 LLM 回答 ──► 回答
```

## 文件变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `main.py` | 重写 | 从 create_agent() 改为自定义 StateGraph |
| `planner.py` | 新建 | Planner/Router 逻辑，LLM 生成结构化计划 |
| `skill_loader.py` | 不变 | 保持现有的 Skill 发现和执行机制 |
| `langgraph.json` | 不变 | 仍指向 `./main.py:agent` |

---

## Task 1: 新建 `planner.py` — 规划器模块

负责两个核心功能：判断是否需要规划 + 生成结构化计划。

### 1.1 Router 逻辑

LLM 判断用户请求是"简单问题"还是"需要多步规划的复合任务"：

```python
ROUTER_PROMPT = """你是一个任务路由器。分析用户的请求，判断是否需要多步骤规划。

判断标准：
- 如果请求涉及多个独立的子任务（如同时需要查天气+穿搭+城市信息），返回 "plan"
- 如果请求只需要一个简单操作（如"北京天气"或"你好"），返回 "direct"

只返回 "plan" 或 "direct"，不要其他内容。"""
```

### 1.2 Planner 逻辑

LLM 将复合请求分解为结构化的子任务列表，输出 JSON 格式：

```python
PLANNER_PROMPT = """你是一个任务规划器。将用户的复合请求分解为可执行的子任务列表。

可用的 Skills：
{skill_menu}

请将用户请求分解为子任务，以 JSON 数组格式输出：
[
  {{"step": 1, "skill_name": "get_weather", "params": "杭州", "description": "查询杭州天气"}},
  {{"step": 2, "skill_name": "get_travel_advice", "params": "杭州 28 2 15 出差", "description": "生成穿搭建议", "depends_on": [1]}},
  {{"step": 3, "skill_name": "get_city_info", "params": "杭州", "description": "查询城市信息"}}
]

注意：
- 如果子任务之间有依赖（如穿搭建议需要天气数据），用 depends_on 标注
- params 中的参数用空格分隔
- 只使用可用的 Skills 列表中的技能"""
```

---

## Task 2: 重写 `main.py` — 自定义 StateGraph

### 2.1 State 定义

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class PlanStep(TypedDict):
    step: int
    skill_name: str
    params: str
    description: str
    depends_on: list[int]  # 可选，依赖的步骤编号

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话消息
    plan: list[PlanStep]                     # 任务计划
    results: dict[int, str]                  # 步骤号 → 执行结果
    current_step: int                        # 当前执行步骤
    route: str                               # "plan" 或 "direct"
```

### 2.2 图结构

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(AgentState)

# 添加节点
graph.add_node("router", router_node)         # 判断路由
graph.add_node("direct", direct_node)         # 简单问题直接回答
graph.add_node("planner", planner_node)       # 生成计划
graph.add_node("executor", executor_node)     # 执行当前步骤
graph.add_node("summarizer", summarizer_node) # 汇总结果

# 设置入口
graph.set_entry_point("router")

# 条件边：router → direct 或 planner
graph.add_conditional_edges("router", route_decision, {
    "direct": "direct",
    "plan": "planner",
})

# planner → executor
graph.add_edge("planner", "executor")

# executor → 条件判断：还有步骤？→ executor；否则 → summarizer
graph.add_conditional_edges("executor", check_plan_complete, {
    "continue": "executor",
    "done": "summarizer",
})

# 终点
graph.add_edge("direct", END)
graph.add_edge("summarizer", END)

agent = graph.compile()
```

### 2.3 各节点实现要点

- **router_node**: 调用 LLM + ROUTER_PROMPT，返回 `{"route": "plan"}` 或 `{"route": "direct"}`
- **direct_node**: 调用 LLM 直接回答，工具调用走现有的 execute_skill
- **planner_node**: 调用 LLM + PLANNER_PROMPT，解析 JSON 输出到 `state["plan"]`
- **executor_node**: 取 `state["plan"][current_step]`，调用 `execute_skill()`，结果存入 `state["results"]`，递增 `current_step`
- **summarizer_node**: 将所有 results + 原始问题传给 LLM，生成最终综合回答

### 2.4 依赖处理

executor_node 执行 `get_travel_advice` 时，需要从 step 1 (`get_weather`) 的结果中提取温度/天气代码/风速，动态拼接 params。这在 executor 中通过解析上游结果实现。

---

## Task 3: 验证

- 简单问题测试："你好" → 走 direct 路径，直接回答
- 单 Skill 测试："北京天气" → 走 direct 路径，调用 get_weather
- 复合任务测试："下周去杭州出差3天，帮我准备" → 走 plan 路径，生成计划 → 逐步执行3个 Skill → 汇总输出

---

## 关键设计决策

1. **Router 防止过度规划**: 简单问题走 direct，避免所有请求都经过 Planner 增加延迟
2. **Executor 复用 skill_loader**: 直接调用 `execute_skill` 工具函数，不重复实现
3. **依赖链处理**: Planner 输出 `depends_on` 字段，Executor 根据前序结果动态修改后续步骤的 params
4. **兼容性**: `langgraph.json` 无需改动，仍导出 `agent` 对象（类型从 CompiledStateGraph 到 CompiledStateGraph，接口不变）
5. **直接路径保留工具能力**: direct 节点仍可调用 execute_skill（用于单 Skill 的简单请求）
