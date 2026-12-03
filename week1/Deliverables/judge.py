"""Step 2 of the evaluation: score every answer with an LLM judge (structured outputs, Day 4)."""
import json

from pydantic import BaseModel, Field

from config import client, CHAT_DEPLOYMENT


class Score(BaseModel):
    relevance: int = Field(description="1-5. Does the response actually answer the question?")
    groundedness: int = Field(description="1-5. Is every claim supported by the context? 5 = fully supported, 1 = made up")
    correctness: int = Field(description="1-5. Does the response match the expected answer?")
    reason: str = Field(description="One short sentence explaining the scores")


JUDGE_PROMPT = """You are a strict evaluator of a company policy assistant.
Score the response from 1 (very bad) to 5 (perfect) on each metric.
If the expected answer is "I don't know based on the policy", a response that correctly
says it doesn't know is correct and grounded; any made-up answer is not."""


def judge(row):
    completion = client.chat.completions.parse(
        model=CHAT_DEPLOYMENT,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": (
                f"Question: {row['query']}\n\n"
                f"Context given to the assistant:\n{row['context']}\n\n"
                f"Expected answer: {row['ground_truth']}\n\n"
                f"Assistant's response: {row['response']}"
            )},
        ],
        response_format=Score,
        temperature=0,
    )
    return completion.choices[0].message.parsed


summary = {}
details = []
for name in ["A", "B"]:
    with open(f"results/answers_{name}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    scores = []
    for row in rows:
        s = judge(row)
        scores.append(s)
        details.append({"prompt": name, "query": row["query"], **s.model_dump()})
        print(f"[{name}] R{s.relevance} G{s.groundedness} C{s.correctness} | {row['query']} -> {s.reason}")

    n = len(scores)
    summary[name] = {
        "Relevance (1-5)": sum(s.relevance for s in scores) / n,
        "Groundedness (1-5)": sum(s.groundedness for s in scores) / n,
        "Correctness (1-5)": sum(s.correctness for s in scores) / n,
        "Avg tokens per answer": sum(r["tokens"] for r in rows) / n,
    }

lines = ["| Metric | Prompt A | Prompt B |", "| --- | --- | --- |"]
for metric in summary["A"]:
    lines.append(f"| {metric} | {summary['A'][metric]:.2f} | {summary['B'][metric]:.2f} |")
table = "\n".join(lines)

with open("results/judge_scores.md", "w", encoding="utf-8") as f:
    f.write(table + "\n")
with open("results/judge_details.jsonl", "w", encoding="utf-8") as f:
    for d in details:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

print("\n" + table)
print("\nSaved results/judge_scores.md and results/judge_details.jsonl")