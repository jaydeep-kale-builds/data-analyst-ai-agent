import json
import pandas as pd
import pytest
from app.schemas.llm import LLMMessage, LLMResponse, ToolCall, TokenUsage
from app.services.tool_registry import ToolRegistry
from app.services.llm_agent import run_analysis, AgentExecutionError

class Fake:
    def __init__(self,*responses):
        self.responses=iter(responses); self.requests=[]
    def complete(self,request):
        self.requests.append(request)
        return next(self.responses)

def call(id='c1',name='aggregate_groups',args='{"group_column":"Region","measure_column":"Sales"}'):
    return ToolCall(id=id,name=name,arguments_json=args)

def tools(*calls):
    return LLMResponse(message=LLMMessage(role='assistant',tool_calls=calls),finish_reason='tool_calls',usage=TokenUsage(input_tokens=10,output_tokens=5,total_tokens=15))

def final(text='East leads with 60.',reason='stop'):
    return LLMResponse(message=LLMMessage(role='assistant',content=text),finish_reason=reason,usage=TokenUsage(input_tokens=10,output_tokens=5,total_tokens=15))

@pytest.fixture
def registry():
    return ToolRegistry(pd.DataFrame({'Region':['East','West'],'Sales':[60,40]}))

def run(registry,provider,**kwargs):
    return run_analysis('Which region leads?',registry,provider,allow_external_disclosure=True,**kwargs)

def test_end_to_end(registry):
    p=Fake(tools(call()),final()); result=run(registry,p)
    assert result.provider_calls==2 and result.total_tokens==30
    assert result.answer=='East leads with 60.'
    assert json.loads(p.requests[1].messages[-1].content)['data']['rows'][0]['total']==60
    assert result.evidence[0].status=='ok'

def test_disclosure(registry):
    p=Fake()
    with pytest.raises(AgentExecutionError,match='disclosure'):
        run_analysis('Sales?',registry,p)
    assert not p.requests

def test_no_evidence(registry):
    with pytest.raises(AgentExecutionError,match='No successful'):
        run(registry,Fake(final()))

def test_recovery(registry):
    p=Fake(tools(call(name='unknown')),tools(call('c2')),final())
    result=run(registry,p)
    assert [r.status for r in result.evidence]==['unknown_tool','ok']

def test_duplicate(registry):
    with pytest.raises(AgentExecutionError,match='Repeated'):
        run(registry,Fake(tools(call()),tools(call())))

def test_round_limit(registry):
    p=Fake(tools(call()))
    with pytest.raises(AgentExecutionError,match='Tool budget'):
        run(registry,p,max_rounds=1)
    assert not p.requests[0].tools

def test_call_limit(registry):
    with pytest.raises(AgentExecutionError,match='Tool budget'):
        run(registry,Fake(tools(call(),call('c2'))),max_tool_calls=1)

def test_token_limit(registry):
    with pytest.raises(AgentExecutionError,match='Token budget'):
        run(registry,Fake(tools(call())),max_total_tokens=10)

def test_history_limit(registry):
    p=Fake()
    with pytest.raises(AgentExecutionError,match='History budget'):
        run(registry,p,max_history_bytes=1024)
    assert not p.requests

@pytest.mark.parametrize('reason',['length','content_filter'])
def test_incomplete(registry,reason):
    with pytest.raises(AgentExecutionError,match='Incomplete'):
        run(registry,Fake(final(reason=reason)))

def test_empty(registry):
    with pytest.raises(AgentExecutionError,match='Empty'):
        run(registry,Fake(tools(call()),final('')))

def test_provider_failure(registry):
    class Broken:
        def complete(self,request): raise RuntimeError('failure')
    with pytest.raises(RuntimeError,match='failure'):
        run(registry,Broken())

def test_unknown_usage(registry):
    r=LLMResponse(message=LLMMessage(role='assistant',content='East leads.'),finish_reason='stop')
    assert run(registry,Fake(tools(call()),r)).total_tokens is None
