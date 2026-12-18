from dataclasses import dataclass
from app.services.dataset_session import DatasetSession, SessionError
from app.services.llm_agent import AgentResult, run_analysis
from app.services.tool_registry import ToolRegistry
from app.services.chart_recommendation import generate_recommended_charts
from app.schemas.chart_recommendation import ChartOutcome


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    session_id: str
    revision: int
    analysis: AgentResult
    charts: tuple[ChartOutcome, ...]

    def is_current(self, session: DatasetSession) -> bool:
        return (type(session) is DatasetSession and not session.closed
                and session.session_id == self.session_id
                and session.revision == self.revision)


def analyze_session(session: DatasetSession, question: str, provider, *,
                    allow_external_disclosure: bool = False,
                    include_charts: bool = False, max_charts: int = 6) -> AnalysisResult:
    """Analyze one snapshot; optional charts are generated locally."""
    if type(session) is not DatasetSession:
        raise TypeError("Expected DatasetSession")
    if type(include_charts) is not bool:
        raise ValueError("Invalid chart option")
    if type(max_charts) is not int or not 1 <= max_charts <= 12:
        raise ValueError("Invalid chart limit")
    snapshot = session.snapshot()
    def require_current():
        if session.closed or session.revision != snapshot.revision:
            raise SessionError("Dataset changed during analysis")
    analysis = run_analysis(question, ToolRegistry(snapshot.dataframe), provider,
                            allow_external_disclosure=allow_external_disclosure)
    require_current()
    charts = ()
    if include_charts:
        _, charts = generate_recommended_charts(snapshot.dataframe, max_charts=max_charts)
    require_current()
    return AnalysisResult(snapshot.session_id, snapshot.revision, analysis, charts)
