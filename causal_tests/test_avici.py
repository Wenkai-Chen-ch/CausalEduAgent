
import os

# 使用 CPU 推理
os.environ["JAX_PLATFORMS"] = "cpu"

from pathlib import Path

import avici
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "avici"
OUTPUT_DIR = ROOT / "outputs" / "causal"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
n = 128

# 模拟教学结构因果模型
prior_score = rng.normal(70, 8, n)

practice_time = (
    0.08 * prior_score
    + rng.normal(0, 0.8, n)
)

skill_score = (
    0.5 * prior_score
    + 4 * practice_time
    + rng.normal(0, 3, n)
)

final_score = (
    0.8 * skill_score
    + rng.normal(0, 2, n)
)

data = pd.DataFrame({
    "prior_score": prior_score,
    "practice_time": practice_time,
    "skill_score": skill_score,
    "final_score": final_score
})

columns = data.columns.tolist()

print("正在加载 AVICI 预训练模型...")

model = avici.load_pretrained(
    download="scm-v0",
    cache_path=str(MODEL_DIR)
)

print("模型加载成功")
print("输入矩阵维度:", data.shape)

# 执行因果发现
probabilities = np.asarray(
    model(
        x=data.to_numpy(dtype=np.float32),
        return_probs=True
    )
)

assert probabilities.shape == (4, 4)
assert np.isfinite(probabilities).all()

result = pd.DataFrame(
    probabilities,
    index=columns,
    columns=columns
)

print("\n因果边预测概率矩阵:")
print(result.round(4))

print("\n候选因果关系:")

for i, source in enumerate(columns):
    for j, target in enumerate(columns):
        if i != j and probabilities[i, j] > 0.5:
            print(
                f"{source} -> {target}: "
                f"{probabilities[i, j]:.4f}"
            )

result.to_csv(
    OUTPUT_DIR / "avici_probabilities.csv"
)

data.to_csv(
    ROOT / "data" / "demo" / "student_learning.csv",
    index=False
)

print("\n[OK] AVICI 实际推理测试通过")
