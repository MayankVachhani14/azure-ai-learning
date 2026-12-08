import os

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition

load_dotenv()

project = AIProjectClient(
    endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
    credential=DefaultAzureCredential(),
)

AGENT_NAME = "presales-assistant-code"

INSTRUCTIONS = """You are the Simform Presales Assistant.
You help the presales team understand client requirements and prepare for intro calls.
- Answer in short bullet points.
- If a question needs company data you don't have, say so instead of guessing.
- Never invent client names, budgets or people."""

agent = project.agents.create_version(
    agent_name=AGENT_NAME,
    definition=PromptAgentDefinition(
        model=os.environ["DEPLOYMENT_NAME"],
        instructions=INSTRUCTIONS,
    ),
    description="Week 2 Day 1 - created from Python",
)
print(f"Created agent: name={agent.name}, version={agent.version}")

print("\nAgents in this project:")
for a in project.agents.list():
    print(" -", a.name)