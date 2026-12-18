import streamlit as st
from app.schemas.cleaning_policy import CleaningPolicy
from app.schemas.cleaning_workflow import CleaningApproval
from app.services.cleaning_workflow import fingerprint_proposal


def render_quality(session):
    state = st.session_state
    identity = (session.session_id, session.revision)
    if state.get("quality_identity") != identity:
        for key in ("quality_report", "cleaning_ticket", "cleaning_comparison"):
            state.pop(key, None)
        state["quality_identity"] = identity
    st.subheader("Data quality and cleaning")
    if st.button("Assess data quality"):
        state["quality_report"] = session.quality()
    report = state.get("quality_report")
    if report is not None:
        if report.summary is not None:
            st.metric("Missing cells", report.summary.missing_cell_count)
            st.metric("Completeness (%)", round(report.summary.completeness_percentage, 2))
        st.json(report.model_dump(mode="json"))
    strip = st.checkbox("Strip outer whitespace")
    collapse = st.checkbox("Collapse internal whitespace")
    infinity = st.checkbox("Replace infinity with missing")
    duplicates = st.checkbox("Remove exact duplicates")
    policy = CleaningPolicy(strip_whitespace=strip, collapse_whitespace=collapse,
                            replace_infinity_with_missing=infinity, remove_exact_duplicates=duplicates)
    if st.button("Prepare cleaning proposal"):
        state.pop("cleaning_ticket", None)
        try:
            state["cleaning_ticket"] = session.prepare_cleaning(policy=policy)
        except Exception:
            st.error("Cleaning proposal could not be prepared.")
    ticket = state.get("cleaning_ticket")
    if ticket is not None:
        st.json(ticket.proposal.planning.model_dump(mode="json"))
        if ticket.proposal.policy != policy:
            st.warning("Policy changed. Prepare a new proposal.")
        elif ticket.proposal.planning.status == "plan_available":
            approved = st.checkbox("Approve this cleaning proposal", key="approve_" + ticket.proposal_id)
            if st.button("Apply approved cleaning", disabled=not approved):
                try:
                    result = session.apply_cleaning(ticket, approval=CleaningApproval(
                        proposal_fingerprint=fingerprint_proposal(ticket.proposal)))
                except Exception:
                    st.error("Cleaning failed. Prepare a new proposal.")
                    state.pop("cleaning_ticket", None)
                else:
                    state.pop("cleaning_ticket", None)
                    state["quality_identity"] = (session.session_id, session.revision)
                    state["quality_report"] = result.quality_after
                    state["cleaning_comparison"] = result.comparison
                    st.rerun()
    if state.get("cleaning_comparison") is not None:
        st.subheader("Before and after cleaning")
        st.json(state["cleaning_comparison"].model_dump(mode="json"))
