# PDF Chat (RAG)

Ask questions about a PDF from the command line. Answers come from the document and give page numbers.

## How it works

1. `read_pdf` reads the text page by page.
2. `make_chunks` splits it into 150-word chunks with a 30-word overlap.
3. `embed` turns each chunk into a vector with Gemini embeddings.
4. `load_or_embed` saves the vectors in `cache/`, so the same PDF is embedded only once.
5. `search` finds the 3 chunks closest to the question by cosine similarity.
6. `answer` sends those chunks to a Gemini model, which is told to use only that text.

## Run it

```
pip install -r requirements.txt
set GEMINI_API_KEY=your_key        (Windows cmd)
$env:GEMINI_API_KEY="your_key"     (PowerShell)
python rag.py yourfile.pdf
```

Run the tests, no API key needed: `python -m pytest`

## Limits

- Scanned PDFs do not work, because there is no OCR.
- One PDF at a time.
