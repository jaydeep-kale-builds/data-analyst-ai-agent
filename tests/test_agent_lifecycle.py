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


def test_csv_clean_analyze_lifecycle(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text('Region,Sales\n West ,10\nWest,40\nEast,20\nEast,30\n', encoding="utf-8")
    original = path.read_bytes()
    session = DatasetSession.from_file(path)
    before = session.snapshot().dataframe
    ticket = session.prepare_cleaning(policy=CleaningPolicy(strip_whitespace=True))
    assert ticket.proposal.planning.status == "plan_available"
    session.apply_cleaning(ticket, approval=CleaningApproval(proposal_fingerprint=fingerprint_proposal(ticket.proposal)))
    provider = Provider()
    result = analyze_session(session, "Sales by region?", provider, allow_external_disclosure=True, include_charts=True)
    assert result.revision == 1 and result.is_current(session)
    assert result.analysis.provider_calls == 2
    evidence = result.analysis.evidence[0]
    assert evidence.status == "ok"
    rows = json.loads(evidence.content_json)["data"]["rows"]
    assert {r["key"]: r["total"] for r in rows} == {"East": 50, "West": 50}
    assert any(c.artifact is not None and json.loads(c.artifact.figure_json)["data"] for c in result.charts)
    assert all("figure_json" not in r.model_dump_json() for r in provider.requests)
    assert before.iloc[0, 0] == " West "
    assert session.snapshot().dataframe.iloc[0, 0] == "West"
    assert path.read_bytes() == original
    session.close()
    assert not result.is_current(session)
