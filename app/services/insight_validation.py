from app.schemas.business_insight import BusinessInsightReport
from app.services.business_insight import generate_business_insights
from app.services.dataset_session import DatasetSession, SessionError


def validate_business_insights(session, report, *, group_column=None,
                               measure_column=None, concentration_threshold=50,
                               disparity_threshold=2):
    """Reconcile the complete report against a fresh deterministic computation."""
    if type(session) is not DatasetSession or type(report) is not BusinessInsightReport:
        raise TypeError("Invalid session or report")
    report = BusinessInsightReport.model_validate(report)
    if session.closed or report.session_id != session.session_id or report.revision != session.revision:
        raise SessionError("Report does not belong to the current session revision")
    expected = generate_business_insights(session, group_column=group_column,
        measure_column=measure_column, concentration_threshold=concentration_threshold,
        disparity_threshold=disparity_threshold)
    if report.model_dump_json() != expected.model_dump_json():
        raise ValueError("Business report reconciliation failed")
    if session.closed or session.revision != report.revision:
        raise SessionError("Session changed during reconciliation")
    return expected
