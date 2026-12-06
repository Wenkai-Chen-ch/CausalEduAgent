"""Causal agent: tool results precede grounded interpretation."""
import json
import logging
from ..core.agent import Agent
from ..causal_tools import build_causal_tools

logger = logging.getLogger(__name__)

class CausalTeachingAgent(Agent):
    def __init__(self, model='qwen-plus', mode='standard'):
        super().__init__(name='causal_teaching', model=model, mode=mode,
                         tools=build_causal_tools(), reflection='never')

    def get_system_prompt(self):
        return ('面向高职教学的因果分析智能体：负责因果发现、学情根因诊断、教学干预效应估计。'
                '仅使用预设模拟数据，不代表真实学生。按任务选择工具；不得编造因果边、归因或效应。'
                '候选图不是已验证的因果图，DoWhy使用已知模拟图，CausalPFN使用独立模拟干预实验。'
                '归因不是干预收益。说明失败、因果假设和局限，给出三阶段双主线教学建议。')

    def _call_llm_with_tools(self, system, prompt):
        if self.client is None:
            raise RuntimeError('LLM 客户端未配置')
        messages = [{'role':'system','content':system}, {'role':'user','content':prompt}]
        evidence = {}
        for i in range(4):
            reply = self.client.chat.completions.create(model=self.model, messages=messages,
                       tools=self.tools.get_schema(), tool_choice='auto',
                       temperature=0.1, max_tokens=4096).choices[0].message
            if not reply.tool_calls:
                return self._report(reply.content or '', evidence)
            messages.append({'role':'assistant','content':reply.content or '', 'tool_calls':[
                {'id': c.id, 'type':'function', 'function':{'name':c.function.name,'arguments':c.function.arguments}}
                for c in reply.tool_calls]})
            for call in reply.tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or '{}')
                    if args != {}:
                        raise ValueError('该模拟工具不接受参数')
                    if name not in evidence:
                        logger.info('执行因果工具: %s', name)
                        result = self.tools.call(name)
                        if not isinstance(result, dict) or result.get('success') is not True:
                            raise RuntimeError('工具未返回成功状态')
                        evidence[name] = result
                    result = evidence[name]
                except Exception as exc:
                    logger.exception('因果工具执行失败: %s', name)
                    result = {'success':False,'error':type(exc).__name__}
                    evidence[name] = result
                messages.append({'role':'tool','tool_call_id':call.id,
                                 'content':json.dumps(result, ensure_ascii=False, allow_nan=False)})
        reply = self.client.chat.completions.create(model=self.model, messages=messages + [
            {'role':'user','content':'停止工具调用，仅依据返回结果总结；注明未执行或失败的任务。'}],
            temperature=0.1,max_tokens=4096).choices[0].message
        return self._report(reply.content or '', evidence)

    @staticmethod
    def _report(text, evidence):
        ok = [name for name, result in evidence.items() if result.get('success') is True]
        failed = [name for name in evidence if name not in ok]
        if not ok:
            return '未成功执行任何因果工具，不能给出因果数值。失败工具：' + ', '.join(failed)
        return ('**模拟数据 · 实际执行工具：** ' + ', '.join(ok) + '\n\n**失败工具：** '
                + (', '.join(failed) or '无') + '\n\n' + text + '\n\n## 原始计算证据\n```json\n'
                + json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + '\n```')
