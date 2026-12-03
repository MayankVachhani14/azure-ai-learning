"""Step 1 of the evaluation: run the assistant on the test set with Prompt A and Prompt B."""
import json
import os

from rag import GROUNDED_PROMPT, answer

PROMPTS = {
    "A": "You are a helpful assistant.",  
    "B": GROUNDED_PROMPT,                  
}

os.makedirs("results", exist_ok=True)

with open("eval_set.jsonl", encoding="utf-8-sig") as f:
    dataset = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(dataset)} test questions")
if not dataset:
    raise SystemExit("eval_set.jsonl is empty - save it (Ctrl+S) and run from the Deliverables folder")

for name, prompt in PROMPTS.items():
    path = f"results/answers_{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in dataset:
            result = answer(item["query"], system_prompt=prompt)
            row = {
                "query": item["query"],
                "context": result["context"],
                "response": result["answer"],
                "ground_truth": item["ground_truth"],
                "tokens": result["tokens"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [{name}] {item['query']}")
    print(f"Prompt {name}: saved {len(dataset)} answers to {path}\n")