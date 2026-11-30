from azure_client import client, DEPLOYMENT
from rag_utils import search, embed

docs = [
    "Employees get 18 paid leaves per year.",
    "The office is near Sindhu Bhavan Road, Ahmedabad.",
    "Laptops are replaced every 3 years.",
    "Work from home is allowed 2 days a week with manager approval.",
    "Health insurance covers spouse and children.",
    "Salary is credited on the last working day of the month.",
    "Unused leaves can be carried forward up to 10 days.",
    "The cafeteria serves lunch from 1 pm to 2:30 pm.",
]

doc_vectors = embed(docs)

SYSTEM = """You answer employee questions using ONLY the numbered context.
- Cite the context number you used, like [1].
- If the answer is not in the context, reply exactly: I don't know based on the policy."""

def asnwer(question):
    