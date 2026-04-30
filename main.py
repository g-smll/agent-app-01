import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool

# 加载 .env 配置
load_dotenv()

# 1. 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city} 天气晴朗，25°C"

# 2. 创建 Agent（通过百炼 OpenAI 兼容接口）
model = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "qwen-plus"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE"),
)

agent = create_agent(
    model,
    tools=[get_weather],
    system_prompt="你是智能助手，可调用工具回答"
)

# 3. 直接运行（python main.py）
if __name__ == "__main__":
    res = agent.invoke({
        "messages": [{"role": "user", "content": "上海天气如何？"}]
    })
    print(res["messages"][-1].content)
