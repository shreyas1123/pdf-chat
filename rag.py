"""Chat with a PDF using Retrieval-Augmented Generation (RAG).

Steps: read PDF -> split into chunks -> embed chunks -> find the chunks
closest to the question -> ask the LLM to answer using only those chunks.
"""
import hashlib
import os
import sys

import numpy as np
from google import genai
from google.genai import errors
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
CHUNK_WORDS = 150   # words in one chunk
OVERLAP = 30        # words shared by neighbouring chunks
TOP_K = 3           # chunks given to the LLM
BATCH = 50          # chunks embedded in one API call


def read_pdf(path):
    """Return a list of (page_number, text)."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((number, text))
    return pages


def make_chunks(pages):
    """Split each page into overlapping chunks. Keep the page number."""
    chunks = []
    step = CHUNK_WORDS - OVERLAP
    for number, text in pages:
        words = text.split()
        start = 0
        while start < len(words):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            chunks.append({"page": number, "text": piece})
            if start + CHUNK_WORDS >= len(words):
                break
            start += step
    return chunks


def embed(client, texts, task):
    """Turn texts into vectors of length 1, one row per text."""
    rows = []
    for i in range(0, len(texts), BATCH):
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + BATCH],
            config={"task_type": task},
        )
        for item in result.embeddings:
            rows.append(item.values)
    vectors = np.array(rows, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def load_or_embed(client, path, chunks):
    """Embed the chunks once, then reuse the saved vectors next time."""
    settings = f"{EMBED_MODEL}-{CHUNK_WORDS}-{OVERLAP}".encode()
    with open(path, "rb") as f:
        key = hashlib.sha256(f.read() + settings).hexdigest()[:16]
    cache_file = os.path.join("cache", key + ".npy")
    if os.path.exists(cache_file):
        print("Using saved embeddings.")
        return np.load(cache_file)
    print(f"Embedding {len(chunks)} chunks...")
    vectors = embed(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    os.makedirs("cache", exist_ok=True)
    np.save(cache_file, vectors)
    return vectors


def search(question_vector, chunk_vectors, k=TOP_K):
    """Return the positions of the k most similar chunks, best first."""
    # The vectors have length 1, so the dot product is cosine similarity.
    scores = chunk_vectors @ question_vector
    return np.argsort(scores)[::-1][:k]


def build_prompt(question, found):
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in found)
    return (
        "Answer the question using only the context below. "
        "Give the page number you used. If the answer is not in the "
        "context, say: I could not find that in the document.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


def answer(client, question, chunks, chunk_vectors):
    question_vector = embed(client, [question], "RETRIEVAL_QUERY")[0]
    found = [chunks[i] for i in search(question_vector, chunk_vectors)]
    reply = client.models.generate_content(
        model=CHAT_MODEL, contents=build_prompt(question, found)
    )
    return reply.text, [c["page"] for c in found]


def main():
    if len(sys.argv) != 2:
        print("Usage: python rag.py yourfile.pdf")
        return
    path = sys.argv[1]
    if not os.path.isfile(path):
        print("File not found:", path)
        return
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("Set GEMINI_API_KEY first. See README.md.")
        return
    chunks = make_chunks(read_pdf(path))
    if not chunks:
        print("No text found. The PDF may be a scan.")
        return
    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    vectors = load_or_embed(client, path, chunks)
    print("Ready. Type a question, or bye to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "bye":
            break
        if not question:
            continue
        try:
            text, pages = answer(client, question, chunks, vectors)
        except errors.APIError as error:
            print("Gemini error:", error)
            continue
        print("Bot:", text)
        print("Pages searched:", sorted(set(pages)))


if __name__ == "__main__":
    main()
