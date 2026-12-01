import json

from azure_client import client, DEPLOYMENT
from policy_docs import DOCS
from rag_utils import embed, search

PROMPTS = {
    "A": "You are a helpful assistant.",
    "B": """You are an HR assistant. Answer using ONLY the numbered context.
- Keep the answer to one or two sentences.
- Cite the context number you used, like [1].
- If the answer is not in the context, reply exactly: I don't know based on the policy.""",
}

doc_vectors = embed(DOCS)

with open("eval_data.jsonl", encoding="utf-8") as f:
    dataset = [json.loads(line) for line in f if line.strip()]

for name, system_prompt in PROMPTS.items():
    rows = []
    for item in dataset:
        results = search(item["query"], doc_vectors, top_k=2)
        context = "\n".join(f"[{n}] {DOCS[i]}" for n, (i, _) in enumerate(results, start=1))

        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {item['query']}"},
            ],
            max_completion_tokens=1500,
        )
        rows.append({
            "query": item["query"],
            "context": context,
            "response": response.choices[0].message.content,
            "ground_truth": item["ground_truth"],
            "tokens": response.usage.total_tokens,
        })

    out_file = f"results_{name}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prompt {name}: wrote {len(rows)} answers to {out_file}")