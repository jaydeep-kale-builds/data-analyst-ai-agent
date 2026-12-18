import os
import streamlit as st
from app.ui.exports import render_exports
from app.ui.assistant import render_assistant
from app.ui.quality import render_quality
from app.ui.exploration import render_exploration
from app.services.dataset_session import DatasetSession
from app.ui.dataset import (
    SAMPLE, MAX_UPLOAD, MAX_PUBLIC_UPLOAD,
    load_upload, replace_dataset, clear_dataset,
)


def render_home():
    st.title("Analytixora")
    st.caption("Transforming Raw Data into Actionable Intelligence")
    st.caption("Developed by Jaydeep Kale")
    public_demo = os.environ.get(
        "PUBLIC_DEMO_MODE", "1"
    ) != "0"
    if public_demo:
        st.info(
            "Upload a CSV or Excel dataset, or explore "
            "the included synthetic sales dataset."
        )
        st.warning(
            "Files are processed on the hosted server. "
            "Only upload data you are authorized to share. "
            "Do not upload confidential or sensitive information."
        )
    else:
        st.caption("Local analytics workspace")

    st.sidebar.header("Workspace")
    state = st.session_state

    limit = MAX_PUBLIC_UPLOAD if public_demo else MAX_UPLOAD

    upload = st.sidebar.file_uploader(
        "Upload dataset",
        type=["csv", "xlsx"],
        help=f"Maximum {limit // 1024**2} MiB.",
    )

    oversized = upload is not None and upload.size > limit

    if oversized:
        st.sidebar.error(
            f"File exceeds the {limit // 1024**2} MiB limit."
        )

    load = st.sidebar.button(
        "Load upload",
        disabled=upload is None or oversized,
    )
    sample = st.sidebar.button("Load sample dataset")
    remove = st.sidebar.button("Remove dataset")
    try:
        if load and upload is not None and not oversized:
            replace_dataset(state, load_upload(upload.name, upload.getvalue(), public_demo=public_demo), upload.name)
        elif sample:
            replace_dataset(state, DatasetSession.from_file(SAMPLE), SAMPLE.name)
        elif remove:
            clear_dataset(state)
    except Exception:
        st.error("Dataset could not be loaded. Existing dataset preserved.")
    session = state.get("dataset_session")
    if session is None:
        for key in ("quality_identity", "quality_report", "cleaning_ticket", "cleaning_comparison", "exploration_identity", "exploration_result", "assistant_result"):
            state.pop(key, None)
        st.sidebar.caption("No dataset loaded")
        st.info("Upload a dataset or load the sample to begin.")
        return
    st.sidebar.caption(state["dataset_name"])
    df = session.snapshot().dataframe
    a, b, c = st.columns(3)
    a.metric("Rows", len(df))
    b.metric("Columns", len(df.columns))
    c.metric("Revision", session.revision)
    st.subheader("Dataset preview")
    st.dataframe(df.head(20))
    render_quality(session)
    render_exploration(session, session.snapshot().dataframe)
    render_assistant(session)
    render_exports(session)
