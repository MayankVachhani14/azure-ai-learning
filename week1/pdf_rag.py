import json
import os

import numpy as np
import pdfplumber

from azure_client import client, DEPLOYMENT
from rag_utils import embed, search

PDF_PATH = "policy.pdf"
CACHE = "pdf_cache"


def load_pdf(path):
    pages = []
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            pages.append((page_no, page.extract_text() or ""))
    return pages


def chunk_pages(pages, size=200, overlap=40):
    chunks = []
    step = size - overlap
    for page_no, text in pages:
        words = text.split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + size])
            chunks.append({"page": page_no, "text": piece})
            if start + size >= len(words):
                break
    return chunks


# ---------- Build the index once, then reuse it ----------
if os.path.exists(CACHE + ".npy"):
    vectors = np.load(CACHE + ".npy")
    with open(CACHE + ".json", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks from cache.")
else:
    chunks = chunk_pages(load_pdf(PDF_PATH))
    vectors = embed([c["text"] for c in chunks])
    np.save(CACHE + ".npy", vectors)
    with open(CACHE + ".json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    print(f"Created {len(chunks)} chunks and saved them.")

SYSTEM = """You answer questions using ONLY the context from the document.
- After each fact, cite the page like (p. 3).
- If the answer is not in the context, reply exactly: I couldn't find that in the document."""

# ---------- Ask questions ----------
while True:
    question = input("\nAsk a question (or 'exit'): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    results = search(question, vectors, top_k=3)
    context = "\n\n".join(f"(p. {chunks[i]['page']}) {chunks[i]['text']}" for i, _ in results)

    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        max_completion_tokens=2000,
    )
    print("\nSources used:", [f"p.{chunks[i]['page']} ({score:.2f})" for i, score in results])
    print("Answer:", response.choices[0].message.content)