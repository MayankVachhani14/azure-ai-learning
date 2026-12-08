import os

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

load_dotenv()

project = AIProjectClient(
    endpoint=os.environ["AZURE_AI_PROJECT_ENDPOINT"],
    credential=DefaultAzureCredential(),
)

AGENT_NAME = "presales-assistant"

agent_client = project.get_openai_client(agent_name=AGENT_NAME)
conversation = agent_client.conversations.create()
print(f"Talking to '{AGENT_NAME}'. Conversation: {conversation.id}")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    response = agent_client.responses.create(
        conversation=conversation.id,
        input=question,
    )

    print(f"\nAgent: {response.output_text}")
    if response.usage:
        print(f"[tokens] input: {response.usage.input_tokens} | output: {response.usage.output_tokens}\n")