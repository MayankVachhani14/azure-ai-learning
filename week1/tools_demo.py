import json
from azure_client import client, DEPLOYMENT


# 1. The real Python function (our "tool")
def find_available_engineers(skill: str) -> str:
    bench = {
        "python": ["Rahul (5 yrs)", "Neha (3 yrs)"],
        "react": ["Amit (4 yrs)"],
        "azure": [],
    }
    people = bench.get(skill.lower(), [])
    return json.dumps({"skill": skill, "available": people})


# 2. The description the model reads
tools = [
    {
        "type": "function",
        "function": {
            "name": "find_available_engineers",
            "description": "Find engineers currently on the bench (free) who have a given skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "description": "One skill, e.g. python, react, azure"}
                },
                "required": ["skill"],
            },
        },
    }
]

# 3. First call: question + tools
messages = [
    {"role": "system", "content": "You are a presales assistant. Use tools to check real data before answering."},
    {"role": "user", "content": "a function"},
]

response = client.chat.completions.create(
    model=DEPLOYMENT, messages=messages, tools=tools, max_completion_tokens=2000
)
msg = response.choices[0].message

# 4. Did the model ask for a tool?
if msg.tool_calls:
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        print(f"Model asked to call: {call.function.name}({args})")
        result = find_available_engineers(**args)
        print(f"Tool returned: {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # 5. Second call: send the tool result back for the final answer
    final = client.chat.completions.create(
        model=DEPLOYMENT, messages=messages, tools=tools, max_completion_tokens=2000
    )
    print("\nFINAL ANSWER:", final.choices[0].message.content)
else:
    print("No tool needed. ANSWER:", msg.content)