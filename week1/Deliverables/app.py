import streamlit as st

from rag import GROUNDED_PROMPT, answer, ask_model

GENERAL_PROMPT = """You are a friendly assistant for employees of an IT services company.
Answer in short bullet points. If you are not sure, say so instead of guessing."""

st.set_page_config(page_title="Simform Policy Assistant")
st.title("Simform Policy Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.total_tokens = 0

with st.sidebar:
    st.header("Settings")
    policy_mode = st.toggle("Answer from policy documents (RAG)", value=True)
    st.caption("On: answers only from the policies, with citations. Off: general chat.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("note"):
            st.caption(m["note"])

if question := st.chat_input("Ask about leave, salary, insurance, work from home..."):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if policy_mode:
                result = answer(question, system_prompt=GROUNDED_PROMPT, history=history)
                reply, tokens = result["answer"], result["tokens"]
                sources = ", ".join(f"{title} ({score})" for title, score in result["sources"])
                note = f"Sources searched: {sources} | Tokens: {tokens}"
            else:
                reply, usage = ask_model(GENERAL_PROMPT, history + [{"role": "user", "content": question}])
                tokens = usage.total_tokens if usage else 0
                note = f"General chat | Tokens: {tokens}"
        st.markdown(reply)
        st.caption(note)

    st.session_state.messages.append({"role": "assistant", "content": reply, "note": note})
    st.session_state.total_tokens += tokens

st.sidebar.metric("Tokens used in this chat", st.session_state.total_tokens)