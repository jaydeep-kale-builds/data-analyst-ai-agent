import json
import os
import streamlit as st
from app.services.analysis_orchestrator import analyze_session
from app.services.llm_config import load_llm_config
from app.services.llm_provider import OpenAIHTTPProvider


def make_provider():
    return OpenAIHTTPProvider(load_llm_config())


def render_assistant(session):
    state = st.session_state
    identity = (session.session_id, session.revision)
    result = state.get("assistant_result")
    if result is not None and result[0] != identity:
        state.pop("assistant_result", None)
    st.subheader("AI analyst")
    cloud_enabled = (
        os.environ.get("PUBLIC_DEMO_MODE", "1") == "0"
        and os.environ.get("ENABLE_CLOUD_AI", "0") == "1"
        and bool(os.environ.get("OPENAI_API_KEY", "").strip())
        and bool(os.environ.get("LLM_MODEL", "").strip())
    )
    if not cloud_enabled:
        state.pop("assistant_result", None)
        st.info(
            "The AI assistant is included in the application. "
            "Live cloud inference is currently disabled. "
            "All local analytical features remain available."
        )
        st.text_area(
            "Ask a dataset question",
            disabled=True,
            key="disabled_ai_question",
        )
        st.button(
            "Ask AI analyst",
            disabled=True,
            key="disabled_ai_submit",
        )
        return
    st.caption("Questions and analytical tool results, including potentially sensitive values, may be sent to OpenAI. Answers may contain errors.")
    with st.form("assistant_" + session.session_id + "_" + str(session.revision), clear_on_submit=True):
        question = st.text_area("Ask a dataset question", max_chars=8000)
        consent = st.checkbox("Allow external disclosure for this request")
        submit = st.form_submit_button("Ask AI analyst")
    if submit:
        state.pop("assistant_result", None)
        if not consent or not question.strip():
            st.warning("Enter a question and explicitly approve external disclosure.")
        else:
            try:
                response = analyze_session(session, question, make_provider(), allow_external_disclosure=True)
                if not response.is_current(session):
                    raise ValueError("Stale result")
                state["assistant_result"] = (identity, question, response)
            except Exception:
                st.error("AI analysis failed. Check local API configuration, connectivity and dataset compatibility.")
    result = state.get("assistant_result")
    if result is not None and result[0] == identity and result[2].is_current(session):
        _, question, response = result
        st.text(question)
        st.text(response.analysis.answer)
        st.caption("Model-generated answer; individual claims are not independently verified.")
        for evidence in response.analysis.evidence:
            st.write(evidence.name, evidence.status)
            st.json(json.loads(evidence.content_json), expanded=False)
