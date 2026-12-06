
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "causal"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_data(records, columns=None, min_rows=1):
    """将输入数据转换为合法的数值型 DataFrame。"""

    data = pd.DataFrame(records).copy()

    if columns is not None:
        missing = set(columns) - set(data.columns)

        if missing:
            raise ValueError(f"缺少数据列: {missing}")

        data = data[columns]

    if len(data) < min_rows:
        raise ValueError(
            f"数据量不足，至少需要 {min_rows} 条记录"
        )

    if data.shape[1] == 0:
        raise ValueError("没有可用的数据变量")

    if not data.columns.is_unique:
        raise ValueError("数据列名称存在重复")

    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if not np.isfinite(
        data.to_numpy(dtype=float)
    ).all():
        raise ValueError("数据包含缺失值或无穷值")

    return data
