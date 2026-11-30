import json
from azure_client import client, DEPLOYMENT


# ---------- Tools (real Python functions) ----------
def find_available_engineers(skill: str) -> str:
    bench = {"python": ["Rahul (5 yrs)", "Neha (3 yrs)"], "react": ["Amit (4 yrs)"], "azure": []}
    return json.dumps({"skill": skill, "available": bench.get(skill.lower(), [])})


def get_project_budget(client_name: str) -> str:
    budgets = {"acme": "USD 40,000", "globex": "USD 15,000"}
    return json.dumps({"client": client_name, "budget": budgets.get(client_name.lower(), "unknown")})

def get_client_industry(client_name: str) -> str:
    industry = {"acme": "Cosmatic", "globex": "Power & Supply"}
    return json.dumps({"client": client_name, "Industry": industry.get(client_name.lower(), "unknown")})


# Name -> function, so the loop can find the right one
TOOL_FUNCTIONS = {
    "find_available_engineers": find_available_engineers,
    "get_project_budget": get_project_budget,
    "get_client_industry": get_client_industry,
}

# ---------- Tool descriptions for the model ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "find_available_engineers",
            "description": "Find engineers currently on the bench (free) who have a given skill.",
            "parameters": {
                "type": "object",
                "properties": {"skill": {"type": "string"}},
                "required": ["skill"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_budget",
            "description": "Get the approved budget for a client's project.",
            "parameters": {
                "type": "object",
                "properties": {"client_name": {"type": "string"}},
                "required": ["client_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_client_industry",
            "description": "Get the industry (business sector) of a client company.",
            "parameters": {
                "type": "object",
                "properties": {"client_name": {"type": "string"}},
                "required": ["client_name"],
            },
        },
    },
]

# ---------- The agent loop ----------
def run_agent(question: str, max_steps: int = 5) -> str:
    messages = [
        {"role": "system", "content": "You are a presales assistant. Use tools for any facts about people, budgets or client industries. Never guess."},
        {"role": "user", "content": question},
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=DEPLOYMENT, messages=messages, tools=tools, max_completion_tokens=2000
        )
        msg = response.choices[0].message

        if not msg.tool_calls:          # no tools requested = final answer
            return msg.content

        messages.append(msg)
        for call in msg.tool_calls:
            func = TOOL_FUNCTIONS[call.function.name]
            args = json.loads(call.function.arguments)
            print(f"  [step {step + 1}] calling {call.function.name}({args})")
            result = func(**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return "Stopped: too many steps."


# ---------- Try it ----------
question = "Is anyone free for a Python project, and what's the budget and industry for Acme??"
print("Q:", question)
print("A:", run_agent(question))