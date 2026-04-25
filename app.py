from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from argus.config import load_settings
from argus.graph import build_graph
from argus.retrieval import build_temp_kb


def _save_uploaded_files(uploaded_files) -> list[str]:
    saved_paths: list[str] = []
    temp_root = tempfile.mkdtemp(prefix="argus_uploads_")
    for file in uploaded_files:
        out_path = Path(temp_root) / file.name
        with open(out_path, "wb") as f:
            f.write(file.getbuffer())
        saved_paths.append(str(out_path))
    return saved_paths


def run():
    st.set_page_config(page_title="Argus - Agentic Research Orchestrator", layout="wide")
    st.title("Argus: Agentic Research Orchestrator")
    st.caption("Planner -> Researcher -> Document Agent -> Summarizer -> Reporter -> Editor Loop")

    query = st.text_input("Research Question", placeholder="Impact of 2026 EV subsidies in India")
    uploaded_files = st.file_uploader(
        "Optional: upload PDFs or text files for grounding",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    run_btn = st.button("Generate Report", type="primary")

    if run_btn:
        if not query.strip():
            st.error("Please enter a research question.")
            return

        with st.spinner("Running agents..."):
            settings = load_settings()
            paths = _save_uploaded_files(uploaded_files) if uploaded_files else []
            vectorstore = build_temp_kb(paths, settings) if paths else None
            app = build_graph(settings, vectorstore=vectorstore)

            final_state = app.invoke(
                {
                    "user_query": query.strip(),
                    "revision_count": 0,
                    "uploaded_paths": paths,
                }
            )

        st.success("Report generated.")
        st.markdown(final_state.get("final_report", "No report produced."))
        with st.expander("Debug state"):
            st.json(final_state)

    st.sidebar.header("Environment")
    st.sidebar.write(f"OPENAI_API_KEY set: {'Yes' if bool(os.getenv('OPENAI_API_KEY')) else 'No'}")
    st.sidebar.write(f"TAVILY_API_KEY set: {'Yes' if bool(os.getenv('TAVILY_API_KEY')) else 'No'}")


if __name__ == "__main__":
    run()

