import os
import sqlite3

import streamlit as st

# ── Langfuse: set env vars from secrets before any @observe() call ────────────
# Tracing is optional — if keys are missing the app works normally.
try:
    os.environ["LANGFUSE_PUBLIC_KEY"] = st.secrets["LANGFUSE_PUBLIC_KEY"]
    os.environ["LANGFUSE_SECRET_KEY"] = st.secrets["LANGFUSE_SECRET_KEY"]
    os.environ["LANGFUSE_HOST"] = st.secrets.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
except (KeyError, FileNotFoundError):
    pass

import config
from core import agent
from core.ingestion import load_file
from core.schema import get_schema

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title=config.APP_TITLE, layout="wide")
st.title(config.APP_TITLE)
st.caption(config.APP_DESCRIPTION)

# ── Session state init ────────────────────────────────────────────────────────
if "conn" not in st.session_state:
    st.session_state.conn = None
if "table_name" not in st.session_state:
    st.session_state.table_name = None
if "schema" not in st.session_state:
    st.session_state.schema = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # -- LLM provider --
    st.header("LLM Provider")
    provider = st.selectbox("Select provider", list(config.PROVIDERS.keys()))
    provider_cfg = config.PROVIDERS[provider]

    # Try to load the key from secrets, fall back to manual input
    try:
        api_key = st.secrets[provider_cfg["secret_key"]]
        st.success("API key loaded from secrets.")
    except (KeyError, FileNotFoundError):
        api_key = st.text_input(
            f"{provider} API Key",
            type="password",
            placeholder="Paste your API key here",
            help=f"Get your key at {provider_cfg['help_url']}",
        )

    st.divider()

    # -- Data upload --
    st.header("Data")
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file and st.button("Load file", type="primary"):
        try:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            table_name = load_file(uploaded_file, conn)
            schema = get_schema(conn)

            st.session_state.conn = conn
            st.session_state.table_name = table_name
            st.session_state.schema = schema
            st.session_state.messages = []  # reset chat on new file

            st.success(f"Loaded: `{table_name}`")
        except Exception as e:
            st.error(f"Failed to load file: {e}")

    if st.session_state.schema:
        st.divider()
        st.subheader("Schema")
        st.code(st.session_state.schema, language=None)

# ── Main area: chat ───────────────────────────────────────────────────────────
if not api_key:
    st.warning("Enter your API key in the sidebar to get started.")
    st.stop()

if st.session_state.conn is None:
    st.info("Upload a CSV or Excel file from the sidebar to get started.")
    st.stop()

# Render chat history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("summary"):
            st.info(msg["summary"])
        if "dataframe" in msg:
            st.dataframe(msg["dataframe"], use_container_width=True)
        if "chart" in msg:
            st.plotly_chart(msg["chart"], use_container_width=True, key=f"chart_{i}")
        if "sql" in msg:
            with st.expander("Generated SQL"):
                st.code(msg["sql"], language="sql")
        if msg.get("healing_log"):
            with st.expander(f"Self-healed"):
                for entry in msg["healing_log"]:
                    st.text(entry)

# Chat input
question = st.chat_input(f"Ask a question about {st.session_state.table_name}...")

if question:
    # Display user message immediately
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Run agent and display result
    with st.chat_message("assistant"):
        with st.spinner(f"Thinking ({provider})..."):
            result = agent.run(
                question=question,
                schema=st.session_state.schema,
                conn=st.session_state.conn,
                provider=provider,
                api_key=api_key,
            )

        if result.success:
            response_text = f"Found {len(result.dataframe)} row(s)."
            st.write(response_text)
            if result.summary:
                st.info(result.summary)
            st.dataframe(result.dataframe, use_container_width=True)
            if result.chart is not None:
                # Key is unique per message to prevent widget identity conflicts
                chart_key = f"chart_{len(st.session_state.messages)}"
                st.plotly_chart(result.chart, use_container_width=True, key=chart_key)
            with st.expander("Generated SQL"):
                st.code(result.sql, language="sql")
            if result.healing_log:
                with st.expander(f"Self-healed after {result.attempts} attempt(s)"):
                    for entry in result.healing_log:
                        st.text(entry)

            msg = {
                "role": "assistant",
                "content": response_text,
                "summary": result.summary,
                "dataframe": result.dataframe,
                "sql": result.sql,
                "healing_log": result.healing_log,
            }
            if result.chart is not None:
                msg["chart"] = result.chart
            st.session_state.messages.append(msg)

        else:
            error_msg = f"Could not generate a valid query: {result.error}"
            st.error(error_msg)
            if result.healing_log:
                with st.expander("Attempts log"):
                    for entry in result.healing_log:
                        st.text(entry)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )
