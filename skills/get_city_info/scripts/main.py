"""
get_city_info skill — 使用 Tavily API 获取城市交通/美食/景点信息
Usage: python main.py <城市名> [类别]
类别可选：交通、美食、景点、综合（默认：综合）
"""

import os
import sys
import io
from pathlib import Path

# 强制 stdout/stderr 使用 UTF-8 编码（解决 Windows GBK 问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 加载项目根目录的 .env 文件
from dotenv import load_dotenv
project_root = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(project_root / ".env")

from tavily import TavilyClient


def get_city_info(city: str, category: str = "综合") -> str:
    """使用 Tavily 搜索 API 获取城市出行信息"""

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "❌ 错误：未配置 TAVILY_API_KEY 环境变量"

    client = TavilyClient(api_key=api_key)

    # 根据类别构建搜索查询
    if category == "交通":
        query = f"{city}交通指南 怎么去 地铁 公交 高铁"
    elif category == "美食":
        query = f"{city}美食推荐 特色小吃 必吃餐厅"
    elif category == "景点":
        query = f"{city}热门景点 必去打卡地 旅游攻略"
    else:  # 综合
        query = f"{city}出行攻略 交通美食景点推荐"

    # 调用 Tavily 搜索
    response = client.search(
        query=query,
        search_depth="basic",
        max_results=5,
        include_answer=True,
    )

    # 格式化输出
    lines = []
    lines.append(f"🏙️ {city} 出行信息（{category}）")
    lines.append("")

    # 如果 Tavily 返回了综合答案
    if response.get("answer"):
        lines.append("📋 综合摘要：")
        lines.append(response["answer"])
        lines.append("")

    # 列出搜索结果
    lines.append("🔍 详细信息来源：")
    for i, result in enumerate(response.get("results", []), 1):
        title = result.get("title", "")
        content = result.get("content", "")
        url = result.get("url", "")
        # 截取内容前150字符
        content_preview = content[:150] + "..." if len(content) > 150 else content
        lines.append(f"\n{i}. {title}")
        lines.append(f"   {content_preview}")
        if url:
            lines.append(f"   🔗 {url}")

    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <城市名> [类别]", file=sys.stderr)
        print("类别可选：交通、美食、景点、综合（默认：综合）", file=sys.stderr)
        print("示例: python main.py 杭州", file=sys.stderr)
        print("示例: python main.py 成都 美食", file=sys.stderr)
        sys.exit(1)

    city_name = sys.argv[1]
    category_name = sys.argv[2] if len(sys.argv) >= 3 else "综合"

    # 验证类别
    valid_categories = ["交通", "美食", "景点", "综合"]
    if category_name not in valid_categories:
        category_name = "综合"

    try:
        result = get_city_info(city_name, category_name)
        print(result)
    except Exception as e:
        print(f"❌ 获取{city_name}城市信息失败: {e}", file=sys.stderr)
        sys.exit(1)
