import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url = os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key = os.environ["AZURE_OPENAI_API_KEY"],
)

response = client.chat.completions.create(
    model=os.environ["DEPLOYMENT_NAME"],
    messages=[
        {"role": "system", "content": "You are a helpful presales assistant. Keep answers under 80 words. Answer like a strict interviewer"},
         {"role": "user", "content": "What is RAG? Explain Simply."},
              ],

    max_completion_tokens=500,
)

print(response.choices[0].message.content)
print(response.usage)