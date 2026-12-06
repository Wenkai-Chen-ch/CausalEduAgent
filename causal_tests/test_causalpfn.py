
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from causalpfn import CATEEstimator, ATEEstimator

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "causalpfn"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
torch.manual_seed(42)

# 控制测试规模，优先保证 Mac CPU 可以运行
n = 256

# 模拟干预前的学生特征
X = rng.normal(
    size=(n, 3)
).astype(np.float32)

# 真实异质性教学干预效应
true_effect = 5 - 2 * np.tanh(X[:, 0])

# 随机分配教学干预
T = rng.binomial(
    1, 0.5, n
).astype(np.float32)

# 未接受教学干预的学习成绩
Y0 = (
    65
    + 5 * X[:, 0]
    + 3 * X[:, 1]
    + rng.normal(0, 1, n)
)

# 实际观测成绩
Y = (
    Y0 + T * true_effect
).astype(np.float32)

# 划分历史数据和测试学生
train_idx = np.arange(240)
test_idx = np.arange(240, n)

X_train = X[train_idx]
T_train = T[train_idx]
Y_train = Y[train_idx]

X_test = X[test_idx]

options = {
    "device": torch.device("cpu"),
    "cache_dir": str(MODEL_DIR),
    "max_context_length": 256,
    "max_query_length": 32,
    "num_neighbours": 128,
    "verbose": True
}

print("正在加载 CausalPFN 模型...")

# 条件平均处理效应估计
cate_model = CATEEstimator(**options)

cate_model.fit(
    X_train,
    T_train,
    Y_train
)

cate = np.asarray(
    cate_model.estimate_cate(X_test)
).reshape(-1)

assert cate.shape == (len(test_idx),)
assert np.isfinite(cate).all()

result = pd.DataFrame({
    "student": np.arange(len(test_idx)),
    "true_cate": true_effect[test_idx],
    "estimated_cate": cate
})

print("\n个性化干预效应:")
print(result.round(4))

result.to_csv(
    ROOT / "outputs" / "causal" / "causalpfn_cate.csv",
    index=False
)

# 计算异质性处理效应估计误差
pehe = np.sqrt(
    np.mean(
        (cate - true_effect[test_idx]) ** 2
    )
)

print("\nPEHE:", float(pehe))

# 释放 CATE 模型，减少内存占用
del cate_model

# 平均处理效应估计
ate_model = ATEEstimator(**options)

ate_model.fit(
    X_train,
    T_train,
    Y_train
)

ate = float(ate_model.estimate_ate())
true_ate = float(true_effect[train_idx].mean())

assert np.isfinite(ate)

print("\n真实 ATE:", true_ate)
print("估计 ATE:", ate)

# 保存模拟历史干预数据
history = pd.DataFrame(
    X_train,
    columns=[
        "prior_knowledge_z",
        "practice_level_z",
        "learning_engagement_z"
    ]
)

history["treatment"] = T_train
history["outcome"] = Y_train

history.to_csv(
    ROOT / "data" / "demo" / "intervention_history.csv",
    index=False
)

print("\n[OK] CausalPFN 实际推理测试通过")
