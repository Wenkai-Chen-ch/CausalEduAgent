
import logging
import os

from unittest.mock import patch

from eduagent import Orchestrator
from eduagent.agents.causal_agent import CausalTeachingAgent


logging.basicConfig(level=logging.INFO)

orchestrator = Orchestrator(
    model=os.getenv("DASHSCOPE_MODEL", "qwen-plus")
)

agent = CausalTeachingAgent()
orchestrator.register(agent)

print("已注册工具：")

for schema in agent.tools.get_schema():
    print(schema["function"]["name"])


# 记录真实工具调用结果
tool_results = {}

original_call = agent.tools.call


def tracked_call(name, *args, **kwargs):

    result = original_call(name, *args, **kwargs)

    tool_results.setdefault(name, []).append(result)

    return result


task = """
请使用本地 DoWhy GCM 工具，
分析模拟学生综合考核成绩异常的根因。

必须实际执行因果计算工具，
给出归因结果及针对性的教学改进建议，
明确标注本次使用的是模拟数据。

归因得分不是成绩差值，
不得将两者直接进行数值比较。
AVICI 候选因果图不能直接替代
DoWhy 使用的已知模拟因果图。
"""


# 监控智能体实际执行的工具
with patch.object(
    agent.tools,
    "call",
    side_effect=tracked_call
):
    output = agent.run(task)


print("\n========== 智能体分析报告 ==========\n")
print(output)


print("\n========== 实际工具执行情况 ==========\n")

successful_tools = []

for name, results in tool_results.items():

    for result in results:

        success = (
            isinstance(result, dict)
            and result.get("success") is True
        )

        if success:
            successful_tools.append(name)

        print(
            f"[{'OK' if success else 'FAIL'}] {name}"
        )

        if isinstance(result, dict):
            print(
                "计算耗时：",
                result.get("elapsed_seconds", "未知"),
                "秒"
            )


assert "causal_diagnosis" in successful_tools, (
    "DoWhy GCM 未返回成功的计算结果"
)

print("\n" + "=" * 50)
print("因果智能体自主工具调用测试通过")
print("=" * 50)
