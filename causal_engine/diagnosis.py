
import numpy as np
import networkx as nx

from dowhy import gcm

from . import prepare_data


def diagnose_student(
    reference_records,
    student_records,
    nodes,
    edges,
    target="final_score",
    graph_approved=False
):
    """
    参数:
        reference_records: 正常学情参考数据
        student_records: 待诊断学生数据
        nodes: 因果图节点
        edges: 因果图边
        target: 诊断目标变量
        graph_approved: 是否经过因果图审核

    返回:
        每名学生的异常根因归因结果
    """

    if not graph_approved:
        raise ValueError("因果图尚未审核")

    reference = prepare_data(
        reference_records,
        columns=nodes,
        min_rows=20
    )

    students = prepare_data(
        student_records,
        columns=nodes
    )

    if target not in nodes:
        raise ValueError(f"目标变量不存在: {target}")

    if (reference.nunique() <= 1).any():
        raise ValueError("参考数据存在常量变量")

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    for edge in edges:

        source = edge["source"]
        destination = edge["target"]

        if source not in nodes or destination not in nodes:
            raise ValueError("因果边包含未知节点")

        graph.add_edge(source, destination)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("输入因果图必须为 DAG")

    # 仅保留目标节点及其全部祖先节点
    relevant_nodes = nx.ancestors(graph, target)
    relevant_nodes.add(target)

    if len(relevant_nodes) == 1:
        raise ValueError("目标变量没有上游因果节点")

    graph = graph.subgraph(relevant_nodes).copy()

    relevant_columns = [
        node for node in nodes
        if node in relevant_nodes
    ]

    reference = reference[relevant_columns]
    students = students[relevant_columns]

    # 构建可逆结构因果模型
    model = gcm.InvertibleStructuralCausalModel(
        graph
    )

    # 自动分配因果机制
    gcm.auto.assign_causal_mechanisms(
        model,
        reference
    )

    # 拟合因果机制
    gcm.fit(model, reference)

    # 异常根因归因
    scores = gcm.attribute_anomalies(
        model,
        target_node=target,
        anomaly_samples=students
    )

    scores = {
        node: np.asarray(values).reshape(-1)
        for node, values in scores.items()
    }

    for values in scores.values():
        if len(values) != len(students):
            raise ValueError("归因结果数量异常")

        if not np.isfinite(values).all():
            raise ValueError("归因结果包含非法数值")

    reports = []

    for i in range(len(students)):

        attributions = [
            {
                "variable": node,
                "attribution": float(values[i])
            }
            for node, values in scores.items()
        ]

        attributions.sort(
            key=lambda item: item["attribution"],
            reverse=True
        )

        # 保留正向异常贡献项
        root_causes = [
            item for item in attributions
            if item["attribution"] > 0
        ]

        reports.append({
            "student_index": i,
            "observed_value": float(
                students.iloc[i][target]
            ),
            "reference_mean": float(
                reference[target].mean()
            ),
            "attributions": attributions,
            "top_root_causes": root_causes[:3]
        })

    return {
        "algorithm": "DoWhy GCM",
        "target": target,
        "reference_count": len(reference),
        "student_count": len(students),
        "reports": reports
    }
