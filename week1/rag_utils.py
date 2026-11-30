import numpy as np
from azure_client import client, EMBED_DEPLOYMENT


def embed(texts, batch_size=100):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(model=EMBED_DEPLOYMENT, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors)


def search(question, chunk_vectors, top_k=3):
    q = embed([question])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in best]