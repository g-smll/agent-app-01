"""
get_travel_advice skill — 使用 LLM 根据天气数据生成穿搭建议
Usage: python main.py <城市名> <温度> <天气代码> <风速> [场景]
"""

import os
import sys
import io
from pathlib import Path

# 强制 stdout/stderr 使用 UTF-8 编码（解决 Windows GBK 无法编码 emoji 的问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 加载项目根目录的 .env 文件
from dotenv import load_dotenv

# 向上查找 .env 文件（脚本在 skills/get_travel_advice/scripts/ 下）
project_root = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(project_root / ".env")

from openai import OpenAI

# WMO 天气代码映射（用于构建 prompt 时显示天气描述）
WEATHER_CODE_MAP = {
    0: "晴天", 1: "大部晴朗", 2: "多云", 3: "阴天",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "中毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "小冻雨", 67: "大冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "中阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷暴", 96: "雷暴伴冰雹", 99: "雷暴伴强冰雹",
}


def get_travel_advice(city: str, temp: float, weather_code: int, wind_speed: float, scene: str = "出差") -> str:
    """调用 LLM 生成穿搭建议"""

    weather_desc = WEATHER_CODE_MAP.get(weather_code, "未知天气")

    # 构建 Prompt
    prompt = f"""你是一位专业的出行顾问。请根据以下天气条件，为即将{scene}的用户提供详细的穿搭和装备建议。

目的地：{city}
当前温度：{temp}°C
天气状况：{weather_desc}
风速：{wind_speed} km/h
出行场景：{scene}

请按以下格式输出建议：

🎒 {city}{scene}穿搭建议

👔 穿搭推荐：
（列出3-5条具体的穿衣建议，结合温度和天气）

🧳 必带物品：
（列出3-5件必带物品，结合天气和场景）

💡 温馨提示：
（列出2-3条实用提示，可结合城市特色）

注意：建议要具体实用，结合{city}的城市特色和{scene}场景的需求。"""

    # 创建 OpenAI 客户端（使用 DashScope 兼容接口）
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )

    # 调用 LLM
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "deepseek-v4-pro"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=800,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python main.py <城市名> <温度> <天气代码> <风速> [场景]", file=sys.stderr)
        print("示例: python main.py 杭州 28.5 2 15.0 出差", file=sys.stderr)
        print("场景可选: 出差、旅游、户外运动（默认: 出差）", file=sys.stderr)
        sys.exit(1)

    city_name = sys.argv[1]

    try:
        temp_val = float(sys.argv[2])
        weather_code_val = int(sys.argv[3])
        wind_speed_val = float(sys.argv[4]) if len(sys.argv) >= 5 else 0.0
    except (ValueError, IndexError):
        print("错误: 温度、天气代码、风速必须为数字", file=sys.stderr)
        print("示例: python main.py 杭州 28.5 2 15.0 出差", file=sys.stderr)
        sys.exit(1)

    scene_name = sys.argv[5] if len(sys.argv) >= 6 else "出差"

    try:
        result = get_travel_advice(city_name, temp_val, weather_code_val, wind_speed_val, scene_name)
        print(result)
    except Exception as e:
        print(f"❌ 生成穿搭建议失败: {e}", file=sys.stderr)
        sys.exit(1)
