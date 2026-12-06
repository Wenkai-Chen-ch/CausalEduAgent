
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from functools import lru_cache

import avici
import numpy as np
import networkx as nx

from . import MODEL_DIR, prepare_data


@lru_cache(maxsize=1)
def load_avici_model():
    """加载本地 AVICI 预训练模型。"""

    cache_dir = MODEL_DIR / "avici"
    cache_dir.mkdir(parents=True, exist_ok=True)

    return avici.load_pretrained(
        download="scm-v0",
        cache_path=str(cache_dir)
    )


def discover_causal_graph(
    records,
    threshold=0.5,
    stages=None
):
    """
    参数:
        records: 学情数据
        threshold: 因果边筛选阈值
        stages: 教学阶段映射字典

    返回:
        因果概率矩阵、候选DAG及约束处理结果
    """

    if not 0 <= threshold <= 1:
        raise ValueError("threshold 必须位于 [0, 1]")

    data = prepare_data(records, min_rows=20)

    columns = data.columns.tolist()

    if len(columns) < 2:
        raise ValueError("至少需要两个学情变量")

    if (data.nunique() <= 1).any():
        raise ValueError("数据中存在常量变量")

    if stages is not None:
        if set(stages) != set(columns):
            raise ValueError("教学阶段必须覆盖所有变量")

    x = data.to_numpy(dtype=np.float32)

    model = load_avici_model()

    probabilities = np.asarray(
        model(x=x, return_probs=True)
    )

    d = len(columns)

    if probabilities.shape != (d, d):
        raise ValueError("因果概率矩阵维度异常")

    if not np.isfinite(probabilities).all():
        raise ValueError("模型输出存在非法数值")

    graph = nx.DiGraph()
    graph.add_nodes_from(columns)

    candidates = []
    rejected = []

    # 第一阶段：概率筛选与教学时序约束
    for i, source in enumerate(columns):
        for j, target in enumerate(columns):

            if i == j:
                continue

            probability = float(probabilities[i, j])

            if probability < threshold:
                continue

            edge = {
                "source": source,
                "target": target,
                "probability": probability
            }

            if stages is not None:
                if stages[source] > stages[target]:
                    rejected.append({
                        **edge,
                        "reason": "教学时序冲突"
                    })
                    continue

            candidates.append(edge)

    # 第二阶段：概率降序排列
    candidates.sort(
        key=lambda edge: edge["probability"],
        reverse=True
    )

    # 第三阶段：DAG 无环约束
    accepted = []

    for edge in candidates:

        source = edge["source"]
        target = edge["target"]

        graph.add_edge(
            source,
            target,
            weight=edge["probability"]
        )

        if not nx.is_directed_acyclic_graph(graph):

            graph.remove_edge(source, target)

            rejected.append({
                **edge,
                "reason": "产生有向环"
            })

        else:
            accepted.append(edge)

    adjacency = nx.to_numpy_array(
        graph,
        nodelist=columns,
        weight=None,
        dtype=int
    )

    return {
        "algorithm": "AVICI",
        "sample_count": len(data),
        "nodes": columns,
        "edges": accepted,
        "rejected_edges": rejected,
        "probability_matrix": probabilities.tolist(),
        "adjacency_matrix": adjacency.tolist(),
        "edge_count": len(accepted),
        "is_dag": bool(
            nx.is_directed_acyclic_graph(graph)
        ),
        "threshold": threshold,
        "graph_status": "candidate"
    }
