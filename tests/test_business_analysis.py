import json
import pandas as pd
import pytest
from app.schemas.llm import LLMMessage, LLMResponse, ToolCall
from app.services.dataset_session import DatasetSession, SessionError
from app.services.llm_agent import AgentExecutionError
from app.services.business_analysis import analyze_business_session


class Provider:
    def __init__(self, hook=None):
        self.requests = []
        self.hook = hook

    def complete(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            return LLMResponse(message=LLMMessage(role="assistant", tool_calls=(
                ToolCall(id="c1", name="aggregate_groups", arguments_json='{"group_column":"Region","measure_column":"Sales"}'),
            )), finish_reason="tool_calls")
        if self.hook:
            self.hook()
        return LLMResponse(message=LLMMessage(role="assistant", content="See grouped sales evidence."), finish_reason="stop")


OPTIONS = dict(group_column="Region", measure_column="Sales")


def session():
    return DatasetSession(pd.DataFrame({"Region":["West","West","East","East"], "Sales":[40,40,10,10]}))


def test_complete(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("Region,Sales\nWest,40\nWest,40\nEast,10\nEast,10\n", encoding="utf-8")
    original = path.read_bytes()
    s = DatasetSession.from_file(path)
    p = Provider()
    result = analyze_business_session(s, "Sales by region?", p, **OPTIONS,
        allow_external_disclosure=True, include_charts=True)
    assert result.is_current(s)
    assert result.insights.revision == result.analysis.revision == 0
    i = next(i for i in result.insights.insights if i.category == "concentration")
    assert i.evidence[0].value == 80
    rows = json.loads(result.analysis.analysis.evidence[0].content_json)["data"]["rows"]
    assert {r["key"]:r["total"] for r in rows} == {"West":80,"East":20}
    assert any(c.artifact is not None for c in result.analysis.charts)
    assert len(p.requests) == 2
    assert all("figure_json" not in r.model_dump_json() for r in p.requests)
    assert path.read_bytes() == original
    s.close()
    assert not result.is_current(s)


def test_no_disclosure():
    p = Provider()
    with pytest.raises(AgentExecutionError):
        analyze_business_session(session(), "Sales?", p, **OPTIONS)
    assert not p.requests


def test_closed_during_analysis():
    s = session()
    with pytest.raises(SessionError):
        analyze_business_session(s, "Sales?", Provider(s.close), **OPTIONS, allow_external_disclosure=True)


def test_invalid_configuration():
    p = Provider()
    with pytest.raises(ValueError):
        analyze_business_session(session(), "Sales?", p, group_column="Region", allow_external_disclosure=True)
    assert not p.requests
