from rag_utils import embed, search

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

for question in ["How many holidays do I get?", "Can I work remotely?", "When do I get paid?"]:
    print(f"\nQ: {question}")

    for i, score in search(question, doc_vectors, top_k=2):
        print(f"{score:3f} {docs[i]}")