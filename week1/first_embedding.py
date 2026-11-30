import numpy as np
from azure_client import client, EMBED_DEPLOYMENT


def embed(texts):
    response = client.embeddings.create(model=EMBED_DEPLOYMENT, input=texts)
    return np.array([item.embedding for item in response.data])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


sentences = [
    "How many holidays do I get?",
    "What is the annual leave policy?",
    "How do I fix a flat bike tyre?",
]
vectors = embed(sentences)

print("Number of vectors:", len(vectors))
print("Length of each vector:", len(vectors[0]))
print("First 5 numbers:", vectors[0][:5])
print()
print("holidays vs leave policy:", round(cosine(vectors[0], vectors[1]), 3))
print("holidays vs bike tyre:   ", round(cosine(vectors[0], vectors[2]), 3))