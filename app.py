"""
app.py
------
Streamlit web chat interface for the Customer Support RAG Q&A AI Agent.
Run with:
  streamlit run app.py
"""

import os
import streamlit as st
from load_data import load_or_download_dataset
from rag_agent import CustomerSupportRAGAgent

st.set_page_config(
    page_title="Customer Support RAG Agent",
    page_icon="🤖",
    layout="centered",
)


@st.cache_resource
def get_dataset():
    return load_or_download_dataset()


def init_agent(api_key: str) -> CustomerSupportRAGAgent:
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key
    df = get_dataset()
    return CustomerSupportRAGAgent(df)


# Sidebar configuration
with st.sidebar:
    st.title("⚙️ Agent Settings")
    api_key_input = st.text_input(
        "Gemini API Key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Leave blank to run in retrieval-only mode.",
    )

    df = get_dataset()
    st.metric("Indexed FAQ Records", len(df))
    st.caption(
        "Dataset: [MakTek/Customer_support_faqs_dataset]"
        "(https://huggingface.co/datasets/MakTek/Customer_support_faqs_dataset)"
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        if "agent" in st.session_state:
            st.session_state.agent.history = []
        st.rerun()

# Initialize or refresh agent when API key changes
if (
    "agent" not in st.session_state
    or st.session_state.get("last_api_key") != api_key_input
):
    st.session_state.agent = init_agent(api_key_input)
    st.session_state.last_api_key = api_key_input

if "messages" not in st.session_state:
    st.session_state.messages = []

# Header
st.title("🤖 Customer Support AI Agent")
mode_label = (
    "Gemini RAG (`gemini-3.5-flash-lite`)"
    if st.session_state.agent.client is not None
    else "Retrieval-Only Fallback"
)
st.caption(f"Active Mode: **{mode_label}**")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("View Retrieved FAQ Sources"):
                for src in msg["sources"]:
                    st.markdown(
                        f"- **[score={src['score']}]** {src['question']}"
                    )

# Chat input
if prompt := st.chat_input("Ask a customer support question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            result = st.session_state.agent.ask(prompt)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("View Retrieved FAQ Sources"):
                for src in result["sources"]:
                    st.markdown(
                        f"- **[score={src['score']}]** {src['question']}"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )