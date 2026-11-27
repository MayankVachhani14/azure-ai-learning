import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)
DEPLOYMENT = os.environ["DEPLOYMENT_NAME"]

message = [
    {"role": "system", "content": "You are a helpful presales assistant. Keep answers short."}
]

print("Chat started, Type 'Exist' to stop. \n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        print("Bye!")
        break
    if not user_input:
        continue

    message.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=message,
        max_completion_tokens=2000,
    )

    reply = response.choices[0].message.content


    message.append({"role": "assistant", "content": reply})

    u = response.usage
    print(f"\nAssistant: {reply}")
    print(f"[tokens] prompt:{u.prompt_tokens} | completion:{u.completion_tokens} | total:{u.total_tokens}\n")
    print(len(message))

    