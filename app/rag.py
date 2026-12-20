"""RAG pipeline: ingestion, chunking, hybrid search, multi-query, RRF, and cited answers.

Each session has its own in-memory Chroma collection. Nothing is persisted to disk.
"""
import os
import re
import secrets
import tempfile
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from typing import Iterator, List

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from pydantic import BaseModel

load_dotenv()
# strip: tolerate a stray space after "=" in the .env file
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "").strip()

# ---------------------------------------------------------------- Settings
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
SCORE_THRESHOLD = 0.2
BM25_K = 5
HYBRID_WEIGHTS = [0.7, 0.3]  # [vector, bm25]
NUM_QUERIES = 3
RRF_K = 60
FINAL_TOP_N = 5
HISTORY_MESSAGES = 12  # Last 6 questions and their answers

MAX_PAGES = int(os.getenv("MAX_PAGES", "500"))
MAX_SUB_QUESTIONS = 4
MAX_TXT_CHARS = 1_500_000
LANGUAGES = ("Arabic", "English")
SOURCES_MARK = "@@SOURCES"

_pdf_lock = threading.Lock()  # PyMuPDF is not thread-safe


class UserError(Exception):
    """An error whose message is safe to show to the user."""


class QueryVariations(BaseModel):
    queries: List[str]


class SubQuestions(BaseModel):
    questions: List[str]


# ---------------------------------------------------------------- 1. Ingestion
def load_file(data: bytes, name: str) -> List[Document]:
    if name.lower().endswith(".pdf"):
        fd, path = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            with _pdf_lock:
                docs = PyMuPDFLoader(path).load()
        except Exception as e:
            raise UserError("This PDF can't be opened. It may be damaged or password-protected.") from e
        finally:
            os.unlink(path)
        if len(docs) > MAX_PAGES:
            raise UserError(f"This PDF has {len(docs)} pages. The limit is {MAX_PAGES}.")
    else:
        for encoding in ("utf-8-sig", "cp1256"):  # cp1256: older Arabic Windows files
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UserError("This text file can't be read. Save it as UTF-8 and try again.")
        if len(text) > MAX_TXT_CHARS:
            raise UserError("This text file is too long. Split it into smaller files.")
        docs = [Document(page_content=text, metadata={})]

    for d in docs:
        # NFKC: convert Arabic presentation forms to standard letters
        d.page_content = unicodedata.normalize("NFKC", d.page_content)
    return docs


# ---------------------------------------------------------------- 2. Chunking
def split_documents(documents: List[Document]) -> List[Document]:
    chunks = CharacterTextSplitter(
        separator="\n", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(documents)
    # Text without line breaks produces oversized chunks, so split those further
    fallback = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    result = []
    for c in chunks:
        result += fallback.split_documents([c]) if len(c.page_content) > 2 * CHUNK_SIZE else [c]
    return result


def normalize_tokens(text: str) -> List[str]:
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)  # Remove diacritics and tatweel
    text = re.sub("[إأآ]", "ا", text).replace("ة", "ه").replace("ى", "ي")
    tokens = re.findall(r"\w+", text.lower())
    return [t[2:] if t.startswith("ال") and len(t) > 4 else t for t in tokens]


def source_label(doc: Document) -> str:
    name, page = doc.metadata["file_name"], doc.metadata.get("page")
    if page is None:
        return name
    word = "صفحة" if doc.metadata["language"] == "Arabic" else "page"
    return f"{name} - {word} {page + 1}"


# ---------------------------------------------------------------- 6. RRF
def reciprocal_rank_fusion(chunk_lists, k=RRF_K):
    scores, unique = defaultdict(float), {}
    for chunks in chunk_lists:
        for rank, chunk in enumerate(chunks, 1):
            unique[chunk.page_content] = chunk
            scores[chunk.page_content] += 1 / (k + rank)
    return [(unique[c], s) for c, s in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))


class Engine:
    """Models and clients shared by all sessions."""

    def __init__(self, llm=None, embeddings=None):
        # Chunks are well under the model limit, so the length check is skipped.
        # chunk_size: texts per request, to stay under the OpenAI limit on large files
        self.embeddings = embeddings or OpenAIEmbeddings(
            model=EMBED_MODEL, chunk_size=200, check_embedding_ctx_length=False)
        self.llm = llm or ChatOpenAI(model=LLM_MODEL, temperature=0, timeout=90)
        self.client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self.pool = ThreadPoolExecutor(max_workers=16)

    def structured(self, schema, prompt):
        return self.llm.with_structured_output(schema).invoke(prompt)


class Session:
    def __init__(self, engine: Engine):
        self.id = secrets.token_urlsafe(24)
        self.engine = engine
        self.files = {}
        self.history = []
        self.last_used = time.time()
        self.closed = False
        self.lock = threading.RLock()
        self.retrievers = {}
        self.collection = f"s-{secrets.token_hex(12)}"
        self.db = Chroma(
            client=engine.client,
            collection_name=self.collection,
            embedding_function=engine.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------ Files
    def add_file(self, data: bytes, name: str, language: str) -> dict:
        docs = load_file(data, name)
        pages = len(docs) if name.lower().endswith(".pdf") else None
        docs = [d for d in docs if d.page_content.strip()]
        if not docs:
            raise UserError("No readable text found. Scanned PDFs need OCR first.")

        file_id = secrets.token_hex(8)
        for d in docs:
            meta = {"file_id": file_id, "file_name": name, "language": language}
            if pages is not None:
                meta["page"] = int(d.metadata["page"])
            d.metadata = meta
        chunks = split_documents(docs)
        # Embed outside the lock so other requests in the session are not blocked
        vectors = []
        texts = [c.page_content for c in chunks]
        for i in range(0, len(texts), 1000):
            vectors += self.engine.embeddings.embed_documents(texts[i : i + 1000])

        info = {"id": file_id, "name": name, "language": language, "pages": pages, "size": len(data)}
        with self.lock:
            if self.closed:
                raise UserError("This session has ended. Refresh the page.")
            # Uploading the same file again replaces the old one
            for old in [f for f in self.files.values() if f["name"] == name and f["language"] == language]:
                self.remove_file(old["id"])
            for i in range(0, len(chunks), 1000):
                part = chunks[i : i + 1000]
                self.db._collection.add(
                    ids=[f"{file_id}-{i + n}" for n in range(len(part))],
                    documents=[c.page_content for c in part],
                    metadatas=[c.metadata for c in part],
                    embeddings=vectors[i : i + 1000],
                )
            self.files[file_id] = info
            self._build_retriever(language)
        return info

    def remove_file(self, file_id: str) -> bool:
        with self.lock:
            info = self.files.pop(file_id, None)
            if not info:
                return False
            self.db._collection.delete(where={"file_id": file_id})
            self._build_retriever(info["language"])
            return True

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.files, self.history, self.retrievers = {}, [], {}
            self.engine.client.delete_collection(self.collection)

    # ------------------------------------------------------------ 3 + 4. Hybrid Search
    def _build_retriever(self, language: str):
        """Build the vector + BM25 retriever for one language."""
        self.retrievers.pop(language, None)
        stored = self.db.get(where={"language": language}, include=["documents", "metadatas"])
        if not stored["documents"]:
            return
        chunks = [Document(page_content=t, metadata=m) for t, m in zip(stored["documents"], stored["metadatas"])]
        vector = self.db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": TOP_K, "score_threshold": SCORE_THRESHOLD, "filter": {"language": language}},
        )
        bm25 = BM25Retriever.from_documents(chunks, preprocess_func=normalize_tokens)
        bm25.k = BM25_K
        self.retrievers[language] = EnsembleRetriever(retrievers=[vector, bm25], weights=HYBRID_WEIGHTS)

    # ------------------------------------------------------------ 8. History-aware rewriting
    def _rewrite(self, question: str, language: str, history) -> str:
        same_lang = is_arabic(question) == (language == "Arabic")
        if not history and same_lang:
            return question
        messages = [SystemMessage(content=(
            f"Rewrite the user's new question as a standalone, searchable question in {language}, "
            "using the chat history if needed. Return only the rewritten question."))]
        messages += history + [HumanMessage(content=f"New question: {question}")]
        return self.engine.llm.invoke(messages).content.strip()

    def _decompose(self, query: str, language: str) -> List[str]:
        prompt = f"""Split the following query into separate, self-contained questions, each about one topic only.
If it contains only one question, return it unchanged.
Write the questions in {language}.

Query: {query}"""
        return self.engine.structured(SubQuestions, prompt).questions[:MAX_SUB_QUESTIONS] or [query]

    # ------------------------------------------------------------ 5. Multi-Query
    def _variations(self, query: str, language: str) -> List[str]:
        prompt = f"""Generate {NUM_QUERIES} different variations of this query that would help retrieve relevant documents:

Original query: {query}

Return {NUM_QUERIES} alternative queries that rephrase or approach the same question from different angles.
Each variation must ask about one thing only.
Write all queries in {language}."""
        return self.engine.structured(QueryVariations, prompt).queries[:NUM_QUERIES]

    def _retrieve_language(self, question: str, language: str, retriever, history) -> List[Document]:
        def for_sub(sub):
            queries = [sub] + self._variations(sub, language)
            return reciprocal_rank_fusion([retriever.invoke(q) for q in queries])[:FINAL_TOP_N]

        subs = self._decompose(self._rewrite(question, language, history), language)
        docs, seen = [], set()
        # Separate threads, so the shared pool never waits on itself
        with ThreadPoolExecutor(max_workers=len(subs)) as pool:
            for fused in pool.map(for_sub, subs):
                for d, _ in fused:
                    if d.page_content not in seen:
                        seen.add(d.page_content)
                        docs.append(d)
        return docs

    def retrieve(self, question: str, history) -> List[Document]:
        """Search each uploaded language in parallel, then interleave the results."""
        with self.lock:
            retrievers = dict(self.retrievers)
        jobs = [self.engine.pool.submit(self._retrieve_language, question, lang, r, history)
                for lang, r in retrievers.items()]
        results = [j.result() for j in jobs]
        return [d for group in zip_longest(*results) for d in group if d is not None]

    # ------------------------------------------------------------ 7. Answer and sources
    def ask(self, question: str) -> Iterator[dict]:
        with self.lock:
            history = self.history[-HISTORY_MESSAGES:]
        yield {"type": "status", "text": "Searching your documents"}
        docs = self.retrieve(question, history)
        yield {"type": "status", "text": "Writing the answer"}

        labels = {source_label(d): d for d in docs}
        context = "\n\n".join(f"[{source_label(d)}]\n{d.page_content}" for d in docs)
        prompt = f"""Based on the following documents, please answer this question: {question}

Documents:
{context}

Please provide a clear, helpful answer using only the information from these documents, in the same language as the question. If you can't find the answer in the documents, say so in the same language as the question.
Do not mention the bracketed labels inside the answer. After the answer, write a line containing only {SOURCES_MARK}, then list the bracketed labels of the documents you actually used, one per line, copied exactly. If you used none, list nothing after it.
"""
        messages = [SystemMessage(content=(
            "You are a helpful assistant that answers questions based on provided documents and conversation history."))]
        messages += history + [HumanMessage(content=prompt)]

        full, sent = "", 0
        for part in self.engine.llm.stream(messages):
            full += part.content
            cut = full.find(SOURCES_MARK)
            # Hold back the last characters so a partial marker is never shown
            end = cut if cut >= 0 else max(sent, len(full) - len(SOURCES_MARK))
            if end > sent:
                yield {"type": "token", "text": full[sent:end]}
                sent = end
        answer, _, tail = full.partition(SOURCES_MARK)
        if len(answer) > sent:
            yield {"type": "token", "text": answer[sent:]}

        # Show only sources that match chunks actually retrieved
        sources = [{"name": d.metadata["file_name"], "page": d.metadata["page"] + 1 if "page" in d.metadata else None}
                   for label, d in labels.items() if f"[{label}]" in tail or label in map(str.strip, tail.splitlines())]
        with self.lock:
            if not self.closed:
                self.history += [HumanMessage(content=question), AIMessage(content=answer.strip())]
                self.history = self.history[-HISTORY_MESSAGES:]
        yield {"type": "done", "sources": sources}
