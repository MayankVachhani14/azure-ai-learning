from pydantic import BaseModel, Field
from azure_client import client, DEPLOYMENT


class JDSummary(BaseModel):
    role: str
    years_experience: int = Field(description="Minimum years of experience required; 0 if not stated")
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    location: str
    work_mode: str = Field(description="remote, hybrid or onsite")
    seniority: str = Field(description="junior, mid, senior or lead")


with open("sample_jd.txt", encoding="utf-8") as f:
    jd_text = f.read()

completion = client.chat.completions.parse(
    model=DEPLOYMENT,
    messages=[
        {"role": "system", "content": "You extract job details from job descriptions. Use 'Not specified' if a text detail is missing."},
        {"role": "user", "content": jd_text},
    ],
    response_format=JDSummary,
    max_completion_tokens=2000,
)

jd = completion.choices[0].message.parsed

print(jd.model_dump_json(indent=2))
print("\nRole:", jd.role)
print("Number of must-have skills:", len(jd.must_have_skills))