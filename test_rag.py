"""Tests that run without an API key, using a fake client."""
from types import SimpleNamespace as NS

import numpy as np

import rag

WORDS = ["laptop", "hours", "monday", "python"]


class FakeModels:
    """Makes a vector by counting known words, and echoes the prompt."""

    def embed_content(self, model, contents, config):
        rows = [[t.lower().count(w) + 0.01 for w in WORDS] for t in contents]
        return NS(embeddings=[NS(values=r) for r in rows])

    def generate_content(self, model, contents):
        return NS(text=contents)


client = NS(models=FakeModels())


def test_chunks_overlap_and_keep_page():
    text = " ".join(str(i) for i in range(300))
    chunks = rag.make_chunks([(4, text)])
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-rag.OVERLAP:] == second[:rag.OVERLAP]
    assert all(c["page"] == 4 for c in chunks)
    assert chunks[-1]["text"].split()[-1] == "299"


def test_search_puts_best_match_first():
    vectors = np.array([[1, 0], [0, 1], [0.7, 0.7]])
    assert list(rag.search(np.array([0, 1]), vectors, k=2)) == [1, 2]


def test_answer_uses_the_right_page():
    chunks = [{"page": 1, "text": "You need a laptop"},
              {"page": 2, "text": "Hours are Monday to Saturday"}]
    vectors = rag.embed(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    text, pages = rag.answer(client, "What hours on Monday?", chunks, vectors)
    assert pages[0] == 2
    assert "[Page 2] Hours are Monday" in text


def test_embed_handles_more_than_one_batch():
    assert rag.embed(client, ["python"] * 120, "RETRIEVAL_DOCUMENT").shape == (120, 4)


def test_embeddings_are_saved_and_reused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.pdf").write_bytes(b"demo")
    chunks = [{"page": 1, "text": "python"}]
    first = rag.load_or_embed(client, "a.pdf", chunks)
    second = rag.load_or_embed(None, "a.pdf", chunks)  # no client needed
    assert np.array_equal(first, second)
