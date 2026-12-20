# Chat with Documents

Ask questions about your own PDF and TXT files, in Arabic or English, and get answers that cite the file and page they came from.

### [Live demo](https://ask-docs-2hgz.onrender.com/)

The demo runs on a free server that sleeps when idle, so the first load can take a minute or so.

[![Chat with Documents home screen](docs/home.png)](https://ask-docs-2hgz.onrender.com/)

## Features

- **Bilingual search:** one question searches Arabic and English files together, and the answer comes back in the language of the question.
- **Cited answers:** each answer lists the files and page numbers it used.
- **Follow-up questions:** the chat history is used to understand what you mean.
- **Private sessions:** each visitor's files are kept separate, held in memory only, and removed when the page is refreshed or closed.
- **File management:** view uploaded files with their page count and size, or delete them.
- **Light and dark mode.**

## How it works

1. **Ingest:** text is extracted page by page, normalized for Arabic, split into chunks, and embedded into ChromaDB.
2. **Understand the question:** it is rewritten as a standalone question in the language of the files, then split if it asks several things.
3. **Retrieve:** several phrasings of each question run through hybrid search, which combines vector similarity with BM25 keyword matching.
4. **Rank:** Reciprocal Rank Fusion merges the results and keeps the best chunks.
5. **Answer:** GPT-4o answers from those chunks only. Cited sources are checked against the retrieved chunks before they are shown.

## Tech stack

| Part | Tools |
|---|---|
| Backend | Python, FastAPI |
| RAG | LangChain, ChromaDB, BM25, PyMuPDF |
| Models | OpenAI `gpt-4o`, `text-embedding-3-small` |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Render |

## Run it locally

Requires Python 3.11 or newer and an OpenAI API key.

```bash
git clone https://github.com/LamaAlarfaj/chat-with-documents-with-RAG-.git
cd chat-with-documents-with-RAG-
python -m venv venv
```

On Windows:

```bash
venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
venv\Scripts\python -m uvicorn app.main:app --port 8000
```

On macOS or Linux:

```bash
venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
venv/bin/python -m uvicorn app.main:app --port 8000
```

Add your key to `.env` as `OPENAI_API_KEY=...` before running the last command, then open http://localhost:8000.

To deploy, use the included `Dockerfile` and set `OPENAI_API_KEY` as an environment variable. Run a single instance, because sessions live in memory.

## Limits

- Up to 10 files per session, 20 MB and 500 pages each by default.
- Scanned PDFs need OCR before uploading.
- The number of questions per hour and per day is capped to control API costs.

## Project structure

```
app/rag.py    Retrieval and answer pipeline
app/main.py   API, sessions, and usage limits
static/       Web interface
```

## Credits

The retrieval pipeline builds on techniques from the `rag-for-beginners` repository.

Built by [Lama Alarfaj](https://github.com/LamaAlarfaj).
