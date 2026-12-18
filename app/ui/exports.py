import json
import streamlit as st


def build_report(session, state):
    if session.closed:
        raise ValueError("Closed session")
    identity = (session.session_id, session.revision)
    report = {"schema_version": "1.0", "session_id": identity[0], "revision": identity[1]}
    if state.get("quality_identity") == identity:
        for key in ("quality_report", "cleaning_comparison"):
            value = state.get(key)
            if value is not None:
                report[key] = value.model_dump(mode="json")
    result = state.get("exploration_result")
    selection = (state.get("eda_group_" + identity[0]), state.get("eda_measure_" + identity[0]))
    if state.get("exploration_identity") == identity and result is not None and result[0] == selection:
        _, eda, charts, insights = result
        if (insights.session_id, insights.revision) == identity:
            report["exploration"] = eda.model_dump(mode="json")
            report["business_insights"] = insights.model_dump(mode="json")
    result = state.get("assistant_result")
    if result is not None and result[0] == identity and result[2].is_current(session):
        _, question, response = result
        report["ai_analysis"] = {"question": question, "answer": response.analysis.answer,
            "evidence": [e.model_dump(mode="json") for e in response.analysis.evidence],
            "limitation": "Model-generated claims are not independently verified."}
    if session.closed or (session.session_id, session.revision) != identity:
        raise ValueError("Session changed")
    return report


def safe_csv(df):
    # Neutralize spreadsheet formula prefixes in text, including headers.
    def safe(value):
        if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))):
            return "'" + value
        return value
    copy = df.copy(deep=True)
    for column in copy.columns:
        copy[column] = copy[column].map(safe)
    copy.columns = [safe(c) for c in copy.columns]
    return copy.to_csv(index=False).encode("utf-8-sig")


def render_exports(session):
    st.subheader("Download reports")
    st.caption("Exports may contain sensitive dataset values. CSV text that resembles spreadsheet formulas is prefixed with an apostrophe.")
    report = build_report(session, st.session_state)
    st.download_button("Download current dataset", safe_csv(session.snapshot().dataframe), "dataset.csv", "text/csv")
    for key, value in report.items():
        if isinstance(value, dict):
            st.download_button("Download " + key.replace("_", " "), json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2), key + ".json", "application/json", key="export_" + key)
    st.download_button("Download consolidated report", json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2), "analysis.json", "application/json")
