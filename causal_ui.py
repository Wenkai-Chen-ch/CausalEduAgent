"""Local Gradio callbacks. Uploaded records are never sent to the online LLM."""
import html
import json
import uuid
from collections import defaultdict
from pathlib import Path
import pandas as pd
from eduagent.causal_client import CausalClient

DEMO = Path(__file__).resolve().parent / 'data' / 'demo'

def records(frame):
    return json.loads(frame.to_json(orient='records'))

def parse_columns(text):
    columns = [v.strip() for v in (text or '').split(',') if v.strip()]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError('请填写不重复的字段名称（英文逗号分隔）')
    return columns

def read_csv(path):
    if not path:
        raise ValueError('请先上传CSV文件')
    try:
        return pd.read_csv(path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gb18030')

def graph_to_html(graph):
    nodes, edges = graph['nodes'], graph['edges']
    levels = dict.fromkeys(nodes, 0)
    for _ in nodes:
        for e in edges:
            levels[e['target']] = max(levels[e['target']], levels[e['source']] + 1)
    groups = defaultdict(list)
    for node in nodes:
        groups[levels[node]].append(node)
    if not groups:
        return '<p>暂无节点</p>'
    width = max(640, max(map(len, groups.values())) * 240)
    height = (max(levels.values()) + 1) * 120
    pos = {node: (width*(i+1)/(len(group)+1), 50+120*level)
           for level, group in groups.items() for i,node in enumerate(group)}
    marker = 'arrow_' + uuid.uuid4().hex
    pieces = [f'<div style="overflow-x:auto"><svg role="img" aria-label="候选因果图" viewBox="0 0 {width} {height}" width="100%" style="min-width:{width}px">',
              f'<defs><marker id="{marker}" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0 0 L7 3 L0 6Z" fill="#146b68"/></marker></defs>']
    for e in edges:
        x1,y1=pos[e['source']]; x2,y2=pos[e['target']]
        pieces.append(f'<line x1="{x1}" y1="{y1+21}" x2="{x2}" y2="{y2-21}" stroke="#146b68" stroke-width="1.8" marker-end="url(#{marker})"/>')
        pieces.append(f'<text x="{(x1+x2)/2+7}" y="{(y1+y2)/2-4}" font-size="12" fill="#475569">{float(e["probability"]):.3f}</text>')
    for node,(x,y) in pos.items():
        label=html.escape(str(node)); short=html.escape(str(node)[:24]+('…' if len(str(node))>24 else ''))
        pieces.append(f'<g><title>{label}</title><rect x="{x-105}" y="{y-20}" width="210" height="40" rx="7" fill="#e5f2ef" stroke="#146b68"/><text x="{x}" y="{y+5}" text-anchor="middle" font-size="13" fill="#183033">{short}</text></g>')
    return ''.join(pieces)+'</svg></div>'

def run_discovery(data, columns_text, threshold, stages_text):
    try:
        if data is None:
            raise ValueError('请先在教学数据中心导入数据')
        columns=parse_columns(columns_text)
        selected=data[columns].apply(pd.to_numeric, errors='raise')
        stages=json.loads(stages_text) if (stages_text or '').strip() else None
        if stages is not None and (not isinstance(stages,dict) or any(type(v) is not int for v in stages.values())):
            raise ValueError('时序约束必须为字段到整数阶段的JSON对象')
        ref=records(selected)
        graph=CausalClient().discover(ref, threshold=float(threshold), stages=stages)['result']
        state={'graph':graph,'reference':ref}
        edges=pd.DataFrame(graph['edges'], columns=['source','target','probability'])
        rejected=pd.DataFrame(graph['rejected_edges'], columns=['source','target','probability','reason'])
        return state, graph_to_html(graph), edges, rejected, False, f"发现 {graph['edge_count']} 条候选因果边，排除 {len(rejected)} 条约束冲突边。请审核因果结构。"
    except Exception as exc:
        return None,'',pd.DataFrame(),pd.DataFrame(),False,f'因果发现失败：{exc}'

def run_diagnosis(data,state,approved,student_path,target):
    try:
        if state is None or not approved:
            raise ValueError('请先执行因果发现并确认当前候选图')
        graph=state['graph']; nodes=graph['nodes']
        if data is None or records(data[nodes].apply(pd.to_numeric, errors='raise'))!=state['reference']:
            raise ValueError('参考学情数据已经变化，请重新发现并审核因果图')
        student=read_csv(student_path)[nodes]
        result=CausalClient().diagnose(state['reference'],records(student),nodes,graph['edges'],target=target.strip(),graph_approved=True)['result']
        rows=[{'student_index':r['student_index'],'observed_value':r['observed_value'],'reference_mean':r['reference_mean'],**a}
              for r in result['reports'] for a in r['attributions']]
        return pd.DataFrame(rows),f"已完成 {result['student_count']} 名学生归因。得分并非百分比或干预效应，须结合模型假设审核。"
    except Exception as exc:
        return pd.DataFrame(),f'根因诊断失败：{exc}'

def run_intervention(history_path,student_path,feature_text,treatment,outcome,strategy,cost,cost_weight):
    try:
        features=parse_columns(feature_text)
        treatment=treatment.strip(); outcome=outcome.strip()
        history=read_csv(history_path); student=read_csv(student_path)
        result=CausalClient().intervene(records(history[features+[treatment,outcome]]),records(student[features]),features,
                     treatment=treatment,outcome=outcome,strategy_name=strategy,cost=float(cost),cost_weight=float(cost_weight))['result']
        summary=(f"### ATE：{result['ATE']:.4f}\n\n查询样本平均 CATE：{result['mean_query_CATE']:.4f}\n\n"
                 f"干预组：{result['treated_count']}；对照组：{result['control_count']}。\n\n"
                 '单策略效应及成本效用估计；未经混杂、重叠性和不确定性诊断，不直接用于学生评价。')
        return pd.DataFrame(result['reports']),summary
    except Exception as exc:
        return pd.DataFrame(),f'干预估计失败：{exc}'
