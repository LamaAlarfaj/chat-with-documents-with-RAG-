# Chat with Documents using RAG (Retrieval-Augmented Generation)

A bilingual RAG (Retrieval-Augmented Generation) chatbot that answers questions from your own PDF and TXT files in Arabic or English, including large documents of up to 500 pages each, and cites the source file and page number for each answer.

It combines vector search, BM25 keyword matching, multi-query retrieval, and Reciprocal Rank Fusion to find relevant passages even when the question is worded differently from the document.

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

## How the RAG pipeline works

```mermaid
flowchart TD
    subgraph Indexing
        A[PDF or TXT file] --> B[Extract text page by page]
        B --> C[Normalize Arabic letter forms]
        C --> D[Split into chunks]
        D --> E[(ChromaDB vectors)]
        D --> F[(BM25 keyword index)]
    end
    subgraph Answering
        Q[User question] --> R[Rewrite as a standalone question]
        R --> S[Split into sub-questions]
        S --> V[Generate 3 variations of each]
        V --> H[Hybrid search]
        H --> X[Reciprocal Rank Fusion]
        X --> G[GPT-4o writes the answer]
        G --> Z[Answer with file and page sources]
    end
    E --> H
    F --> H
```

### Indexing

**1. Ingestion.** PyMuPDF reads PDFs one page at a time, so every piece of text keeps its page number for citations. Unicode NFKC normalization then converts Arabic presentation forms, which many PDFs use, into standard letters that can be searched.

**2. Chunking.** Each page is split on line breaks into chunks of about 1,000 characters with up to 200 characters of overlap. The overlap keeps a sentence near a boundary from losing its context. Splitting happens within pages, so a chunk always belongs to exactly one page.

**3. Embedding.** Chunks are embedded with `text-embedding-3-small` and stored in ChromaDB using cosine similarity. Arabic and English files are indexed and searched separately.

### Answering

**4. History-aware rewriting.** A follow-up such as "what about part-time staff?" means nothing to a search engine on its own. The model uses the chat history to rewrite it as a standalone question, in the language of the files being searched.

**5. Question decomposition.** A question that covers several topics is split into up to four sub-questions, so each topic gets its own search.

**6. Multi-query retrieval.** The model writes three alternative phrasings of each sub-question. Together with the original, that makes four searches, which helps when the document uses different wording from the user.

**7. Hybrid search.** Every phrasing runs through two retrievers:

| Retriever | Good at | Weight | Results |
|---|---|---|---|
| Vector similarity | Meaning and paraphrases | 0.7 | Top 5 with a score of at least 0.2 |
| BM25 | Exact terms, names, and numbers | 0.3 | Top 5 |

Before BM25 matching, Arabic text is normalized by removing diacritics, unifying letter variants (`أ إ آ` to `ا`, `ة` to `ه`, `ى` to `ي`), and dropping the prefix `ال`. This lets `الإجازة` match `اجازه`.

**8. Reciprocal Rank Fusion.** The ranked lists from all phrasings are merged. Each chunk scores the sum of `1 / (60 + rank)` over the lists it appears in, so chunks that rank well repeatedly rise to the top. The best five are kept for each sub-question in each language.

**9. Grounded answer.** GPT-4o, at temperature 0, receives the chunks labeled with their file and page. It is told to use only that information, to answer in the language of the question, and to say so when the answer is not in the documents.

**10. Source check.** The model lists the sources it used, and the app shows only those that match chunks it actually retrieved. A made-up file or page is never displayed.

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


