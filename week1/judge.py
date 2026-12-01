import json

from pydantic import BaseModel, Field

from azure_client import client, DEPLOYMENT


class Score(BaseModel):
    relevance: int = Field(description="1-5. Does the response actually answer the question?")
    groundedness: int = Field(description="1-5. Is every claim supported by the context? 5 = fully supported, 1 = made up")
    correctness: int = Field(description="1-5. Does the response match the expected answer?")
    reason: str = Field(description="One short sentence explaining the scores")


JUDGE_PROMPT = """You are a strict evaluator of an HR assistant.
Score the response from 1 (very bad) to 5 (perfect) on each metric.
If the expected answer is "I don't know based on the policy", a response that
correctly says it doesn't know is correct and grounded; a made-up answer is not."""


def judge(row):
    completion = client.chat.completions.parse(
        model=DEPLOYMENT,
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
        max_completion_tokens=2000,
    )
    return completion.choices[0].message.parsed


summary = {}
for name in ["A", "B"]:
    with open(f"results_{name}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    scores = [judge(row) for row in rows]
    for row, s in zip(rows, scores):
        print(f"[{name}] R{s.relevance} G{s.groundedness} C{s.correctness} | {row['query']} -> {s.reason}")

    n = len(scores)
    summary[name] = {
        "relevance": sum(s.relevance for s in scores) / n,
        "groundedness": sum(s.groundedness for s in scores) / n,
        "correctness": sum(s.correctness for s in scores) / n,
        "avg_tokens": sum(r["tokens"] for r in rows) / n,
    }

print("\n| Metric | Prompt A | Prompt B |")
print("| --- | --- | --- |")
for metric in ["relevance", "groundedness", "correctness", "avg_tokens"]:
    print(f"| {metric} | {summary['A'][metric]:.2f} | {summary['B'][metric]:.2f} |")