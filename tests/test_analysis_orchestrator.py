import json
import pandas as pd
import pytest
from app.schemas.llm import LLMMessage, LLMResponse, ToolCall
from app.services.dataset_session import DatasetSession, SessionError
from app.services.llm_agent import AgentExecutionError
from app.services.analysis_orchestrator import analyze_session
from app.schemas.cleaning_policy import CleaningPolicy
from app.schemas.cleaning_workflow import CleaningApproval
from app.services.cleaning_workflow import fingerprint_proposal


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


@pytest.fixture
def session():
    return DatasetSession(pd.DataFrame({"Region": [" West ", "East", "East", " West "], "Sales": [10,20,30,40]}))


def run(session, provider=None, **kwargs):
    return analyze_session(session, "Sales by region?", provider or Provider(), allow_external_disclosure=True, **kwargs)


def clean(session):
    ticket = session.prepare_cleaning(policy=CleaningPolicy(strip_whitespace=True))
    session.apply_cleaning(ticket, approval=CleaningApproval(proposal_fingerprint=fingerprint_proposal(ticket.proposal)))


def test_analysis(session):
    result = run(session)
    assert result.is_current(session) and result.revision == 0 and result.charts == ()
    rows = json.loads(result.analysis.evidence[0].content_json)["data"]["rows"]
    assert sum(row["total"] for row in rows) == 100


def test_charts(session):
    provider = Provider()
    result = run(session, provider, include_charts=True, max_charts=2)
    assert 1 <= len(result.charts) <= 2
    assert any(c.artifact is not None and json.loads(c.artifact.figure_json)["data"] for c in result.charts)
    assert all("figure_json" not in r.model_dump_json() for r in provider.requests)


def test_no_disclosure(session):
    provider = Provider()
    with pytest.raises(AgentExecutionError):
        analyze_session(session, "Sales?", provider)
    assert not provider.requests


def test_stale(session):
    result = run(session)
    clean(session)
    assert not result.is_current(session)
    assert run(session).revision == 1


def test_foreign(session):
    assert not run(session).is_current(DatasetSession(session.snapshot().dataframe))


def test_closed(session):
    result = run(session)
    session.close()
    assert not result.is_current(session)
    with pytest.raises(SessionError):
        run(session)


def test_change_during_analysis(session):
    with pytest.raises(SessionError):
        run(session, Provider(lambda: clean(session)))


@pytest.mark.parametrize("kwargs", [{"include_charts": 1}, {"max_charts": 0}, {"max_charts": True}])
def test_invalid_options(session, kwargs):
    provider = Provider()
    with pytest.raises(ValueError):
        run(session, provider, **kwargs)
    assert not provider.requests
