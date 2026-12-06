
import json

from pathlib import Path

import pandas as pd

from eduagent.causal_client import CausalClient


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "demo"
OUTPUT_DIR = ROOT / "outputs" / "causal"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def to_records(data):
    return json.loads(
        data.to_json(orient="records")
    )


def save_result(filename, response):

    with (OUTPUT_DIR / filename).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            response,
            file,
            ensure_ascii=False,
            indent=2
        )


def main():

    client = CausalClient(timeout=600)

    # ==============================
    # 1. 读取已有模拟数据
    # ==============================

    learning_data = pd.read_csv(
        DATA_DIR / "student_learning.csv"
    )

    student_data = pd.read_csv(
        DATA_DIR / "anomalous_student.csv"
    )

    history_data = pd.read_csv(
        DATA_DIR / "intervention_history.csv"
    )

    # ==============================
    # 2. AVICI 因果结构发现
    # ==============================

    print("\n[1/3] 执行因果结构发现...")

    stages = {
        "prior_score": 0,
        "practice_time": 1,
        "skill_score": 1,
        "final_score": 2
    }

    discovery = client.discover(
        records=to_records(learning_data),
        threshold=0.5,
        stages=stages
    )

    graph = discovery["result"]

    assert graph["is_dag"]

    print("因果节点:", graph["nodes"])
    print("因果边数量:", graph["edge_count"])

    for edge in graph["edges"]:
        print(
            edge["source"],
            "->",
            edge["target"],
            round(edge["probability"], 4)
        )

    save_result(
        "integration_discovery.json",
        discovery
    )

    print(
        "[OK] AVICI 跨环境调用成功",
        discovery["elapsed_seconds"],
        "秒"
    )

    # ==============================
    # 3. DoWhy GCM 根因诊断
    # ==============================

    print("\n[2/3] 执行学情根因诊断...")

    # 首次联调使用已知模拟真实图
    # 避免因果发现误差影响接口测试
    approved_edges = [
        {
            "source": "prior_score",
            "target": "practice_time"
        },
        {
            "source": "prior_score",
            "target": "skill_score"
        },
        {
            "source": "practice_time",
            "target": "skill_score"
        },
        {
            "source": "skill_score",
            "target": "final_score"
        }
    ]

    diagnosis = client.diagnose(
        reference_records=to_records(learning_data),
        student_records=to_records(student_data),
        nodes=learning_data.columns.tolist(),
        edges=approved_edges,
        target="final_score",
        graph_approved=True
    )

    for report in diagnosis["result"]["reports"]:

        print("学生:", report["student_index"])

        for cause in report["top_root_causes"]:

            print(
                cause["variable"],
                round(cause["attribution"], 4)
            )

    save_result(
        "integration_diagnosis.json",
        diagnosis
    )

    print(
        "[OK] DoWhy GCM 跨环境调用成功",
        diagnosis["elapsed_seconds"],
        "秒"
    )

    # ==============================
    # 4. CausalPFN 干预效应估计
    # ==============================

    print("\n[3/3] 执行教学干预效应估计...")

    features = [
        "prior_knowledge_z",
        "practice_level_z",
        "learning_engagement_z"
    ]

    # 构建与历史数据同尺度的测试学生
    query_students = pd.DataFrame([
        [-1.5, -1.0, -0.5],
        [0.0, 0.0, 0.0],
        [1.5, 1.0, 0.5]
    ], columns=features)

    intervention = client.intervene(
        history_records=to_records(history_data),
        student_records=to_records(query_students),
        feature_columns=features,
        strategy_name="针对性补偿教学",
        cost=20.0,
        cost_weight=0.1
    )

    print(
        "ATE:",
        intervention["result"]["ATE"]
    )

    for report in intervention["result"]["reports"]:

        print(
            "学生:", report["student_index"],
            "CATE:", round(report["cate"], 4),
            "效用:", round(report["utility"], 4)
        )

    save_result(
        "integration_intervention.json",
        intervention
    )

    print(
        "[OK] CausalPFN 跨环境调用成功",
        intervention["elapsed_seconds"],
        "秒"
    )

    print("\n" + "=" * 50)
    print("三个因果算法跨环境集成测试全部通过")
    print("=" * 50)


if __name__ == "__main__":
    main()
