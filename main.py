import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from skill_loader import load_all_skills

# 加载 .env 配置
load_dotenv()

# 动态加载 Skills
tools, skill_prompt_section = load_all_skills()

# 构建系统提示词
system_prompt = f"""你是智能助手。你可以通过调用工具来帮助用户完成各种任务。

{skill_prompt_section}

当用户的请求匹配某个技能时，请使用 execute_skill 工具来执行相应的技能脚本。"""

# 创建 Agent（通过百炼 OpenAI 兼容接口）
model = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "qwen-plus"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE"),
)

agent = create_agent(model, tools=tools, system_prompt=system_prompt)

# 直接运行（python main.py）
if __name__ == "__main__":
    res = agent.invoke({
        "messages": [{"role": "user", "content": "上海天气如何？"}]
    })
    print(res["messages"][-1].content)
