from functools import lru_cache

import numpy as np
import openai

from config import client, CHAT_DEPLOYMENT, EMBED_DEPLOYMENT
from knowledge_base import POLICIES

GROUNDED_PROMPT = """You are the Simform Policy Assistant. You help employees with questions
about company policies.
Rules:
- Answer using ONLY the numbered policy context.
- Keep the answer to one or two short sentences or bullet points.
- Cite the context number you used, like [1].
- If the answer is not in the context, reply exactly: I don't know based on the policy."""

BLOCKED_MESSAGE = "Sorry, I can't help with that request."

def embed(texts):
    response = client.embeddings.create(model=EMBED_DEPLOYMENT, input=texts)
    return np.array([item.embedding for item in response.data])

@lru_cache(maxsize=1)
def policy_vectors():
    return embed([f"{p['title']}: {p['text']}" for p in POLICIES])

def retrieve(question, top_k=3):
    vectors = policy_vectors()
    q = embed([question])[0]
    scores = vectors @ q / (np.linalg.norm(vectors, axis = 1) * np.linalg.norm(q))
    best = np.argsort(scores) [::-1][:top_k]
    return [(POLICIES[i], float(scores[i])) for i in best]

def build_context(results):
    """Number the retrieved policies so the model can cite them: [1] (Title) text."""
    return "\n".join(
        f"[{n}] ({policy['title']}) {policy['text']}" for n, (policy, _) in enumerate(results, start=1)
    )


def ask_model(system_prompt, messages, max_tokens=800):
    """Call the chat model safely. Returns (text, usage). Guardrail blocks become a polite message."""
    try:
        response = client.chat.completions.create(
            model=CHAT_DEPLOYMENT,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            max_completion_tokens=max_tokens,
        )
    except openai.BadRequestError as e:
        if "content_filter" in str(e) or "jailbreak" in str(e).lower():
            return BLOCKED_MESSAGE, None
        raise

    choice = response.choices[0]
    if choice.finish_reason == "content_filter":
        return BLOCKED_MESSAGE, response.usage
    return choice.message.content or "", response.usage


def answer(question, system_prompt=GROUNDED_PROMPT, top_k=3, history=None):
    results = retrieve(question, top_k)
    context = build_context(results)
    messages = list(history or [])
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    text, usage = ask_model(system_prompt, messages)
    return {
        "answer": text,
        "context": context,
        "sources": [(p["title"], round(s, 3)) for p, s in results],
        "tokens": usage.total_tokens if usage else 0,
    }