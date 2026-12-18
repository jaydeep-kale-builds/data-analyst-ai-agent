from dataclasses import dataclass
from app.schemas.business_insight import BusinessInsightReport
from app.services.analysis_orchestrator import AnalysisResult, analyze_session
from app.services.business_insight import generate_business_insights
from app.services.insight_validation import validate_business_insights
from app.services.dataset_session import DatasetSession, SessionError


@dataclass(frozen=True, slots=True)
class BusinessAnalysisResult:
    analysis: AnalysisResult
    insights: BusinessInsightReport

    def is_current(self, session):
        return (self.analysis.is_current(session) and
                self.insights.session_id == session.session_id and
                self.insights.revision == session.revision)


def analyze_business_session(session, question, provider, *, group_column=None,
                             measure_column=None, concentration_threshold=50,
                             disparity_threshold=2, allow_external_disclosure=False,
                             include_charts=False, max_charts=6):
    if type(session) is not DatasetSession:
        raise TypeError("Expected DatasetSession")
    options = dict(group_column=group_column, measure_column=measure_column,
                   concentration_threshold=concentration_threshold,
                   disparity_threshold=disparity_threshold)
    report = generate_business_insights(session, **options)
    report = validate_business_insights(session, report, **options)
    analysis = analyze_session(session, question, provider,
        allow_external_disclosure=allow_external_disclosure,
        include_charts=include_charts, max_charts=max_charts)
    result = BusinessAnalysisResult(analysis, report)
    if not result.is_current(session):
        raise SessionError("Business analysis revision mismatch")
    return result
