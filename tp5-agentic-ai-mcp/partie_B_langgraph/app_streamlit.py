"""B2 - Interface web Streamlit pour le chatbot Agentic RAG.

Lancer :  streamlit run partie_B_langgraph/app_streamlit.py
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # accès à common.py / rag_utils.py

import streamlit as st
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from partie_B_langgraph.agentic_rag_graph import build_graph

st.set_page_config(page_title="Agentic RAG - LangGraph", page_icon="🤖")
st.title("🤖 Chatbot Agentic RAG (LangGraph)")


@st.cache_resource
def get_graph():
    return build_graph(checkpointer=InMemorySaver())


graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []

with st.sidebar:
    st.caption(f"Thread : `{st.session_state.thread_id[:8]}`")
    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

for role, content in st.session_state.history:
    st.chat_message(role).write(content)

if question := st.chat_input("Posez votre question..."):
    st.chat_message("user").write(question)
    st.session_state.history.append(("user", question))

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    answer = ""
    with st.chat_message("assistant"):
        steps = st.status("Raisonnement de l'agent...", expanded=False)
        for chunk in graph.stream(
            {"messages": [("user", question)], "rewrites": 0}, config, stream_mode="updates"
        ):
            for node, update in chunk.items():
                steps.write(f"✅ noeud **{node}**")
                for m in update.get("messages", []):
                    if isinstance(m, AIMessage) and not m.tool_calls and m.content:
                        answer = m.content if isinstance(m.content, str) else str(m.content)
        steps.update(label="Terminé", state="complete")
        st.write(answer)
    st.session_state.history.append(("assistant", answer))
