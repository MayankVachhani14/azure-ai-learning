import streamlit as st

from azure_client import client, DEPLOYMENT
from policy_docs import DOCS
from rag_utils import embed, search

st.set_page_config(page_title="Simform Policy Assistant")
st.title("Simform Policy Assistant")
st.caption("Week 1 deliverable - Azure OpenAI chatbot")

SYSTEM = """You are the Simform Policy Assistant. You help employees with questions about
company policies such as leave, work from home, salary and benefits.
Answer in short bullet points. If you are not sure, say so instead of guessing."""

FAQ_SYSTEM = SYSTEM + """
Answer ONLY from the numbered policy context. Cite it like [1].
If the answer is not in the context, reply exactly: I don't know based on the policy."""


@st.cache_resource
def get_doc_vectors():
    return embed(DOCS)


# ---------- Memory that survives reruns ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.total_tokens = 0

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    use_faq = st.toggle("Answer from policy documents (RAG)")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.rerun()

# ---------- Show the conversation so far ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("usage"):
            st.caption(m["usage"])

# ---------- Handle a new question ----------
if question := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    system_prompt = SYSTEM
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    if use_faq:
        results = search(question, get_doc_vectors(), top_k=2)
        context = "\n".join(f"[{n}] {DOCS[i]}" for n, (i, _) in enumerate(results, start=1))
        system_prompt = FAQ_SYSTEM
        history[-1]["content"] = f"Context:\n{context}\n\nQuestion: {question}"

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=[{"role": "system", "content": system_prompt}] + history,
                max_completion_tokens=2000,
            )
        reply = response.choices[0].message.content or "(no answer - try again)"
        u = response.usage
        usage_text = f"Tokens - prompt: {u.prompt_tokens} | completion: {u.completion_tokens}"
        st.markdown(reply)
        st.caption(usage_text)

    st.session_state.messages.append({"role": "assistant", "content": reply, "usage": usage_text})
    st.session_state.total_tokens += u.total_tokens

st.sidebar.metric("Tokens used in this chat", st.session_state.total_tokens)