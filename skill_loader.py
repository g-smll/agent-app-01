"""
skill_loader.py — OpenClaw 风格的动态 Skill 发现与加载模块

提供 Skill 目录扫描、元数据解析、系统提示词构建和可执行工具创建功能。
"""

import os
import sys
import subprocess
import re
from langchain.tools import tool

# 模块基础路径（项目根目录）
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _parse_skill_md(md_path: str) -> dict:
    """解析 SKILL.md 文件，提取 Skill 名称、描述和参数信息。"""
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 提取 Skill 显示名称（第一行 # 开头）
    name_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    name = name_match.group(1).strip() if name_match else os.path.basename(os.path.dirname(md_path))

    # 提取描述（## 描述 和下一个 ## 之间的内容）
    desc_match = re.search(r"##\s*描述\s*\n(.*?)(?=\n##|\Z)", content, re.DOTALL)
    description = desc_match.group(1).strip() if desc_match else ""

    # 提取参数说明（## 参数 和下一个 ## 之间的内容）
    params_match = re.search(r"##\s*参数\s*\n(.*?)(?=\n##|\Z)", content, re.DOTALL)
    parameters = params_match.group(1).strip() if params_match else ""

    return {
        "name": name,
        "description": description,
        "parameters": parameters,
    }


def _validate_skill_name(skill_name: str) -> bool:
    """安全校验：Skill 名称只允许字母数字、连字符和下划线。"""
    return bool(re.match(r"^[a-zA-Z0-9_-]+$", skill_name))


def discover_skills(skills_dir: str = "skills") -> list[dict]:
    """
    扫描 skills 目录下所有子目录，读取 SKILL.md，返回 Skill 元数据列表。

    每个元数据 dict 包含: name, description, parameters, script_path, dir_name
    """
    # 解析为绝对路径（相对于本文件所在目录）
    if not os.path.isabs(skills_dir):
        skills_dir = os.path.join(_BASE_DIR, skills_dir)

    skills = []

    if not os.path.isdir(skills_dir):
        return skills

    for entry in sorted(os.listdir(skills_dir)):
        skill_path = os.path.join(skills_dir, entry)

        # 跳过非目录和无效名称
        if not os.path.isdir(skill_path):
            continue
        if not _validate_skill_name(entry):
            continue

        # 检查 SKILL.md 是否存在
        md_path = os.path.join(skill_path, "SKILL.md")
        if not os.path.isfile(md_path):
            continue

        # 检查 scripts/main.py 是否存在
        script_path = os.path.join(skill_path, "scripts", "main.py")
        if not os.path.isfile(script_path):
            continue

        # 解析 SKILL.md
        metadata = _parse_skill_md(md_path)
        metadata["script_path"] = script_path
        metadata["dir_name"] = entry

        skills.append(metadata)

    return skills


def build_skill_prompt(skills: list[dict]) -> str:
    """
    根据 Skill 元数据列表，构建可注入系统提示词的格式化文本（Skill 菜单）。
    """
    if not skills:
        return ""

    lines = []
    lines.append("## 可用 Skills")
    lines.append("")
    lines.append("你可以通过 `execute_skill` 工具调用以下 Skills：")
    lines.append("")

    for skill in skills:
        lines.append(f"### {skill['name']} (调用名: `{skill['dir_name']}`)")
        if skill.get("description"):
            lines.append(f"**描述:** {skill['description']}")
        if skill.get("parameters"):
            lines.append(f"**参数:**")
            lines.append(skill["parameters"])
        lines.append("")

    return "\n".join(lines)


def create_skill_executor_tool(skills_dir: str = "skills"):
    """
    创建并返回一个 LangChain @tool 装饰的 execute_skill 函数。

    该工具可以按名称执行指定 Skill，传入参数并返回执行结果。
    """
    # 解析为绝对路径
    if not os.path.isabs(skills_dir):
        skills_dir = os.path.join(_BASE_DIR, skills_dir)

    @tool
    def execute_skill(skill_name: str, params: str = "") -> str:
        """执行指定的 Skill 脚本。skill_name 为要执行的 Skill 名称，params 为空格分隔的参数字符串。"""

        # 安全校验：Skill 名称格式
        if not _validate_skill_name(skill_name):
            return f"错误: Skill 名称 '{skill_name}' 包含非法字符，仅允许字母数字、连字符和下划线。"

        # 构建脚本路径
        script_path = os.path.join(skills_dir, skill_name, "scripts", "main.py")

        # 安全校验：防止目录遍历攻击
        real_script = os.path.realpath(script_path)
        real_skills_dir = os.path.realpath(skills_dir)
        if not real_script.startswith(real_skills_dir + os.sep):
            return f"错误: 安全校验失败，脚本路径不在允许的目录范围内。"

        # 检查脚本是否存在
        if not os.path.isfile(script_path):
            return f"错误: Skill '{skill_name}' 的脚本不存在，路径: {script_path}"

        # 解析参数（按空格分隔）
        args = params.split() if params.strip() else []

        # 执行脚本（强制 UTF-8 编码，避免 Windows GBK 问题）
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            result = subprocess.run(
                [sys.executable, script_path] + args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                cwd=os.path.join(skills_dir, skill_name),
                env=env,
            )

            # 返回结果：优先 stdout，失败时返回 stderr
            if result.returncode == 0:
                output = result.stdout.strip()
                if result.stderr.strip():
                    output += f"\n[stderr]: {result.stderr.strip()}"
                return output if output else "(执行成功，无输出)"
            else:
                error_msg = result.stderr.strip() or result.stdout.strip()
                return f"错误 (退出码 {result.returncode}): {error_msg}"

        except subprocess.TimeoutExpired:
            return f"错误: Skill '{skill_name}' 执行超时（30秒限制）。"
        except FileNotFoundError:
            return f"错误: Python 解释器或脚本未找到。"
        except Exception as e:
            return f"错误: 执行 Skill '{skill_name}' 时发生异常: {str(e)}"

    return execute_skill


def load_all_skills(skills_dir: str = "skills") -> tuple[list, str]:
    """
    高级接口：一次性完成 Skill 发现、提示词构建和工具创建。

    返回:
        (tools_list, skill_prompt_section)
        - tools_list: 包含 execute_skill 工具的列表
        - skill_prompt_section: 可追加到系统提示词的 Skill 菜单文本
    """
    # 发现所有可用 Skills
    skills = discover_skills(skills_dir)

    # 构建系统提示词中的 Skill 描述部分
    skill_prompt_section = build_skill_prompt(skills)

    # 创建可执行工具
    execute_skill_tool = create_skill_executor_tool(skills_dir)

    tools_list = [execute_skill_tool]

    return (tools_list, skill_prompt_section)
