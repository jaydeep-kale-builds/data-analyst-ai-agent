import streamlit as st
import plotly.io as pio
from app.schemas.eda import EDAConfig, AggregationRequest
from app.services.chart_recommendation import generate_recommended_charts
from app.services.business_insight import generate_business_insights
from app.services.insight_validation import validate_business_insights


def render_exploration(session, df):
    state = st.session_state
    identity = (session.session_id, session.revision)
    if state.get("exploration_identity") != identity:
        state.pop("exploration_result", None)
        state["exploration_identity"] = identity
    st.subheader("Exploratory analysis and business insights")
    groups = [c for c in df.columns if all(type(v) is str for v in df[c].dropna())]
    measures = [c for c in df.columns if df[c].dtype.kind in "if u".replace(" ", "")]
    group = st.selectbox("Group column", [None, *groups], key="eda_group_" + session.session_id)
    measure = st.selectbox("Measure column", [None, *measures], key="eda_measure_" + session.session_id)
    selection = (group, measure)
    if st.button("Run exploratory analysis"):
        state.pop("exploration_result", None)
        try:
            if (group is None) != (measure is None):
                raise ValueError("Select both columns or neither")
            requests = () if group is None else (AggregationRequest(key=group, measure=measure, frequency="category"),)
            report, charts = generate_recommended_charts(df, config=EDAConfig(aggregations=requests), max_charts=6)
            insights = generate_business_insights(session, group_column=group, measure_column=measure)
            validate_business_insights(session, insights, group_column=group, measure_column=measure)
            if (session.session_id, session.revision) != identity:
                raise ValueError("Dataset changed")
            state["exploration_result"] = (selection, report, charts, insights)
        except Exception:
            st.error("Analysis could not be completed. Check column selection and dataset compatibility.")
    result = state.get("exploration_result")
    if result is None:
        return
    if result[0] != selection:
        st.info("Selection changed. Run analysis again.")
        return
    _, report, charts, insights = result
    st.subheader("Statistical summaries")
    st.json(report.model_dump(mode="json"), expanded=False)
    st.subheader("Recommended charts")
    for index, outcome in enumerate(charts):
        if outcome.artifact is not None:
            st.plotly_chart(pio.from_json(outcome.artifact.figure_json), key=f"eda_chart_{index}")
        else:
            st.caption("A recommended chart was unavailable.")
    st.subheader("Business insights")
    for insight in insights.insights:
        st.write(insight.priority.upper(), insight.finding)
        st.write(insight.implication)
        st.write(insight.recommendation)
        st.json(insight.model_dump(mode="json"), expanded=False)
    if not insights.insights:
        st.info("No findings met the current analytical rules.")
    st.caption("Descriptive findings only; no causal or predictive conclusions.")
