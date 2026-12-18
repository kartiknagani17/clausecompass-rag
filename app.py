"""Streamlit UI:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from clausecompass.assistant import ContractAssistant
from clausecompass.config import Settings

st.set_page_config(page_title="ClauseCompass", page_icon="📑", layout="wide")


@st.cache_resource
def get_assistant() -> ContractAssistant:
    return ContractAssistant(Settings())


st.title("📑 ClauseCompass")
st.caption("Ask questions about your vendor contracts, or compare a term across all of them.")

try:
    bot = get_assistant()
except Exception as exc:  # empty index or missing API key
    st.error(f"{exc}\n\nRun `python -m clausecompass ingest` and set OPENAI_API_KEY in .env.")
    st.stop()

with st.sidebar:
    mode = st.radio("Mode", ["auto", "lookup", "compare"],
                    help="auto routes by the question: one named vendor → lookup; "
                         "'which vendor…', 'compare…', 'longest…' or 2+ vendors → compare.")
    st.markdown(f"**{len(bot.retriever.vendors)} contracts indexed**")
    st.markdown("\n".join(f"- {v}" for v in bot.retriever.vendors))
    st.divider()
    st.markdown("**Try:**")
    examples = [
        "What notice do we need to terminate Bluefin Analytics for convenience?",
        "Within how many hours must Granite Payments report a security incident?",
        "Which vendor keeps our data the longest after termination?",
        "Compare uptime commitments across all vendors.",
        "Is Kestrel CRM's liability cap higher than Mossgate Storage's?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

question = st.chat_input("Ask about the contracts") or st.session_state.pop("q", None)
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Reading contracts…"):
            ans = bot.ask(question, mode=mode)
        st.caption(f"Mode: **{ans.mode}**" + (f" · Vendors: {', '.join(ans.vendors)}" if ans.vendors and ans.mode == "lookup" else ""))
        st.markdown(ans.answer)
        if ans.mode == "lookup" and ans.sources:
            with st.expander(f"Sources ({len(ans.sources)} chunks)"):
                for s in ans.sources:
                    st.markdown(f"**{s['vendor']} · p.{s['page']} · {s['sections']}**")
                    st.text(s["text"])
