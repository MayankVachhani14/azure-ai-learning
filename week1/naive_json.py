import json
from azure_client import client, DEPLOYMENT

with open("sample_jd.txt", encoding="utf-8") as f:
    jd_text = f.read()

response = client.chat.completions.create(
    model=DEPLOYMENT,
    messages=[
        {"role": "system", "content": "Extract the role and skills from the JD. Reply in JSON."},
        {"role": "user", "content": jd_text},
    ],
    max_completion_tokens=2000,
)

text = response.choices[0].message.content
print("RAW REPLY:\n", text)

data = json.loads(text)
print("\nParsed keys:", list(data.keys()))