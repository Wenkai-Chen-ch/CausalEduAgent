
import numpy as np
import torch

from causalpfn import CATEEstimator, ATEEstimator

from . import MODEL_DIR, prepare_data


def estimate_intervention(
    history_records,
    student_records,
    feature_columns,
    treatment="treatment",
    outcome="outcome",
    strategy_name="针对性补偿教学",
    cost=0.0,
    cost_weight=0.0
):
    """
    参数:
        history_records: 历史教学干预数据
        student_records: 待干预学生特征
        feature_columns: 干预前协变量
        treatment: 干预标记列
        outcome: 干预后结果列
        strategy_name: 教学干预策略名称
        cost: 单名学生干预时间成本
        cost_weight: 时间成本惩罚系数
    """

    if not feature_columns:
        raise ValueError("必须指定干预前特征")

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("特征名称存在重复")

    if treatment == outcome:
        raise ValueError("处理变量和结果变量不能相同")

    if treatment in feature_columns:
        raise ValueError("特征不能包含处理变量")

    if outcome in feature_columns:
        raise ValueError("特征不能包含干预结果")

    if not np.isfinite([cost, cost_weight]).all():
        raise ValueError("成本参数必须为有限数值")

    if cost < 0 or cost_weight < 0:
        raise ValueError("成本参数不能为负")

    history = prepare_data(
        history_records,
        columns=feature_columns + [treatment, outcome],
        min_rows=20
    )

    students = prepare_data(
        student_records,
        columns=feature_columns
    )

    if (history[feature_columns].nunique() <= 1).any():
        raise ValueError("历史特征包含常量变量")

    x_train = history[feature_columns].to_numpy(
        dtype=np.float32
    )

    t_train = history[treatment].to_numpy(
        dtype=np.float32
    )

    y_train = history[outcome].to_numpy(
        dtype=np.float32
    )

    x_test = students.to_numpy(
        dtype=np.float32
    )

    if set(np.unique(t_train)) != {0.0, 1.0}:
        raise ValueError("处理变量必须同时包含 0 和 1")

    treated_count = int(np.sum(t_train == 1))
    control_count = int(np.sum(t_train == 0))

    if min(treated_count, control_count) < 5:
        raise ValueError("干预组或对照组样本过少")

    cache_dir = MODEL_DIR / "causalpfn"
    cache_dir.mkdir(parents=True, exist_ok=True)

    options = {
        "device": torch.device("cpu"),
        "cache_dir": str(cache_dir),
        "max_context_length": 256,
        "max_query_length": 32,
        "num_neighbours": min(128, len(history)),
        "verbose": False
    }

    torch.manual_seed(42)
    np.random.seed(42)

    # 条件平均处理效应
    cate_model = CATEEstimator(**options)

    cate_model.fit(
        x_train,
        t_train,
        y_train
    )

    # 分批处理，限制查询规模
    cate_parts = []

    for start in range(0, len(x_test), 32):

        batch = x_test[start:start + 32]

        predictions = np.asarray(
            cate_model.estimate_cate(batch)
        ).reshape(-1)

        cate_parts.append(predictions)

    cate = np.concatenate(cate_parts)

    del cate_model

    # 平均处理效应
    ate_model = ATEEstimator(**options)

    ate_model.fit(
        x_train,
        t_train,
        y_train
    )

    ate = float(
        np.asarray(
            ate_model.estimate_ate()
        ).item()
    )

    if len(cate) != len(students):
        raise ValueError("CATE 输出数量异常")

    if not np.isfinite(cate).all():
        raise ValueError("CATE 存在非法数值")

    if not np.isfinite(ate):
        raise ValueError("ATE 存在非法数值")

    # 计算成本约束下的教学干预效用
    utility = cate - cost_weight * cost

    reports = []

    for i, effect in enumerate(cate):

        reports.append({
            "student_index": i,
            "strategy": strategy_name,
            "cate": float(effect),
            "cost_minutes": float(cost),
            "utility": float(utility[i]),
            "positive_utility": bool(utility[i] > 0)
        })

    return {
        "algorithm": "CausalPFN",
        "strategy": strategy_name,
        "history_count": len(history),
        "treated_count": treated_count,
        "control_count": control_count,
        "ATE": ate,
        "mean_query_CATE": float(cate.mean()),
        "reports": reports
    }
