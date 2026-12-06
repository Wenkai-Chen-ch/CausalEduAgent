
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

from dowhy import gcm

ROOT = Path(__file__).resolve().parents[1]

np.random.seed(42)

# 生成正常学情数据
n = 500

prior_score = np.random.normal(70, 8, n)

practice_time = (
    0.08 * prior_score
    + np.random.normal(0, 0.8, n)
)

skill_score = (
    0.5 * prior_score
    + 4 * practice_time
    + np.random.normal(0, 3, n)
)

final_score = (
    0.8 * skill_score
    + np.random.normal(0, 2, n)
)

data = pd.DataFrame({
    "prior_score": prior_score,
    "practice_time": practice_time,
    "skill_score": skill_score,
    "final_score": final_score
})

# 构建已知真实因果图
graph = nx.DiGraph([
    ("prior_score", "practice_time"),
    ("prior_score", "skill_score"),
    ("practice_time", "skill_score"),
    ("skill_score", "final_score")
])

print("正在构建可逆结构因果模型...")

model = gcm.InvertibleStructuralCausalModel(
    graph
)

# 自动分配因果机制
gcm.auto.assign_causal_mechanisms(
    model,
    data
)

# 拟合因果机制
gcm.fit(model, data)

print("因果机制拟合完成")

# 构造一名练习时间异常偏少的学生
student_prior = 70.0
student_practice = 0.5

student_skill = (
    0.5 * student_prior
    + 4 * student_practice
)

student_final = 0.8 * student_skill

student = pd.DataFrame({
    "prior_score": [student_prior],
    "practice_time": [student_practice],
    "skill_score": [student_skill],
    "final_score": [student_final]
})

print("\n异常学生数据:")
print(student)

# 执行根因归因
scores = gcm.attribute_anomalies(
    model,
    target_node="final_score",
    anomaly_samples=student
)

result = pd.DataFrame([
    {
        "variable": name,
        "attribution": float(
            np.asarray(value).reshape(-1)[0]
        )
    }
    for name, value in scores.items()
])

result = result.sort_values(
    "attribution",
    ascending=False
)

assert np.isfinite(result["attribution"]).all()

print("\n学情根因归因结果:")
print(result)

result.to_csv(
    ROOT / "outputs" / "causal" / "dowhy_attribution.csv",
    index=False
)

student.to_csv(
    ROOT / "data" / "demo" / "anomalous_student.csv",
    index=False
)

print("\n[OK] DoWhy GCM 实际推理测试通过")
