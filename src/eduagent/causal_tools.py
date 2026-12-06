"""Tools for the synthetic competition demo; never read uploaded student files."""
import json
from pathlib import Path
import pandas as pd
from .core.tools import ToolRegistry
from .causal_client import CausalClient

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / 'data' / 'demo'
FEATURES = ['prior_knowledge_z', 'practice_level_z', 'learning_engagement_z']
STAGES = {'prior_score': 0, 'practice_time': 1, 'skill_score': 1, 'final_score': 2}
APPROVED_EDGES = [{'source': a, 'target': b} for a, b in [
    ('prior_score','practice_time'), ('prior_score','skill_score'),
    ('practice_time','skill_score'), ('skill_score','final_score')]]

def to_records(frame):
    return json.loads(frame.to_json(orient='records'))

def demo_read(name):
    return pd.read_csv(DEMO / name)

def build_causal_tools():
    registry = ToolRegistry()

    @registry.register(name='causal_discovery', description='AVICI：发现模拟学情数据中的候选因果结构。无参数。')
    def causal_discovery():
        data = demo_read('student_learning.csv')[list(STAGES)]
        response = CausalClient().discover(to_records(data), threshold=0.5, stages=STAGES)
        return {**response, 'data_source': '模拟学情数据；候选图未经审核'}

    @registry.register(name='causal_diagnosis', description='DoWhy GCM：基于已知模拟因果图对异常模拟学生进行归因。无参数。')
    def causal_diagnosis():
        reference = demo_read('student_learning.csv')[list(STAGES)]
        students = demo_read('anomalous_student.csv')[list(STAGES)]
        response = CausalClient().diagnose(to_records(reference), to_records(students), list(STAGES), APPROVED_EDGES, target='final_score', graph_approved=True)
        return {**response, 'data_source': '模拟学情数据', 'graph_source': '已知模拟数据生成图，非AVICI预测图'}

    @registry.register(name='causal_intervention', description='CausalPFN：估计独立模拟干预实验的ATE、CATE及单策略效用。无参数。')
    def causal_intervention():
        history = demo_read('intervention_history.csv')
        students = demo_read('query_students.csv')
        response = CausalClient().intervene(to_records(history), to_records(students), FEATURES, strategy_name='针对性补偿教学', cost=20.0, cost_weight=0.1)
        return {**response, 'data_source': '独立模拟干预实验；与诊断样本不是同一学生'}
    return registry
