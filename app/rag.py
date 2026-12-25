import json, logging, os, random, re, threading, time
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
DATA_DIR = os.getenv("DOCMIND_DATA_DIR", "data/multi")
log = logging.getLogger("docmind.rag")
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.8-flash"]
MAX_DISTANCE = 0.8
NOT_FOUND = "I couldn't find this in the document."


def is_answerable(retrieved: list[dict]) -> bool:
    return bool(retrieved) and retrieved[0]["distance"] <= MAX_DISTANCE

EMBED_DIM = 3072
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
_write_lock = threading.Lock()

if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
else:  # first run: start empty, uploads create the index
    index = faiss.IndexFlatL2(EMBED_DIM)
    chunks = []


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+(?:\.[0-9]+)?", text.lower())


bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None


def search(query: str, k: int = 3) -> list[dict]:
    if index.ntotal == 0:
        return []
    emb = embed_batch([query], retries=3)
    vec = np.array([emb.embeddings[0].values]).astype("float32")
    distances, indices = index.search(vec, k)
    return [{"chunk": chunks[i], "distance": float(d)} for i, d in zip(indices[0], distances[0]) if i >= 0]


def bm25_search(query: str, k: int = 20) -> list[dict]:
    if bm25 is None:
        return []
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [{"chunk": chunks[i], "score": float(scores[i])} for i in top if scores[i] > 0]


def rrf_merge(result_lists: list[list[dict]], k: int = 3, rrf_k: int = 60) -> list[dict]:
    fused = {}
    for results in result_lists:
        for rank, r in enumerate(results, start=1):
            cid = r["chunk"]["chunk_id"]
            entry = fused.setdefault(cid, {"chunk": r["chunk"], "score": 0.0})
            entry["score"] += 1.0 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:k]


def retrieve(query: str, k: int = 3, pool: int = 20) -> dict:
    dense = search(query, k=pool)
    answerable = bool(dense) and dense[0]["distance"] <= MAX_DISTANCE
    return {"chunks": rrf_merge([dense, bm25_search(query, k=pool)], k=k), "answerable": answerable}


def source_label(chunk: dict) -> str:
    doc = chunk.get("doc")
    return f"{doc}, Page {chunk['page_number']}" if doc else f"Page {chunk['page_number']}"


def unique_sources(retrieved: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in retrieved:
        c = r["chunk"]
        key = (c.get("doc"), c["page_number"])
        if key not in seen:
            seen.add(key)
            out.append({"doc": c.get("doc"), "page": c["page_number"]})
    return sorted(out, key=lambda x: (x["doc"] or "", x["page"]))


def build_prompt(query: str, retrieved: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[{source_label(r['chunk'])}]\n{r['chunk']['text']}" for r in retrieved
    )
    return f"""You are a helpful assistant answering questions about a document.
Use ONLY the excerpts below to answer the question. Each excerpt is labeled with its page number.
If the answer is not contained in these excerpts, say "I couldn't find this in the document" - do not use outside knowledge.
When you answer, cite the source label(s) your answer comes from, exactly as written in the excerpt headers, like (Page 4) or (bert, Page 4).

Excerpts:
{context}

Question: {query}

Answer:"""


def generate(prompt: str, retries_per_model: int = 3) -> str:
    last_err = None
    for model in MODELS:
        for attempt in range(retries_per_model):
            try:
                return client.models.generate_content(model=model, contents=prompt).text
            except errors.APIError as e:
                last_err = e
                if e.code not in (429, 500, 503):
                    raise
                time.sleep(2 ** attempt * 2 + random.random())
    raise last_err


def condense_question(query: str, history: list[dict]) -> str:
    if not history:
        return query
    convo = "\n".join(f"{m['role'].title()}: {m['content']}" for m in history[-6:])
    prompt = f"""Given the conversation and a follow-up question, rewrite the follow-up
as a single standalone question that makes sense without the conversation.
Return ONLY the rewritten question.

Conversation:
{convo}

Follow-up: {query}

Standalone question:"""
    return generate(prompt).strip()


def is_refusal(answer: str) -> bool:
    text = answer.strip().lower().replace("\u2019", "'")
    return text.startswith("i couldn't find this in the document")


def ask(query: str, history: list[dict], k: int = 3) -> dict:
    standalone = condense_question(query, history)
    result = retrieve(standalone, k=k)
    if not result["answerable"]:
        return {"answer": NOT_FOUND, "standalone_question": standalone, "pages": [], "sources": []}
    retrieved = result["chunks"]
    answer = generate(build_prompt(standalone, retrieved))
    refused = is_refusal(answer)
    pages = [] if refused else sorted({r["chunk"]["page_number"] for r in retrieved})
    sources = [] if refused else unique_sources(retrieved)
    return {
        "answer": answer,
        "standalone_question": standalone,
        "pages": pages,
        "sources": sources,
    }


def extract_text_by_page(pdf_path: str) -> list[dict]:
    """Returns a list of {page_number, text} dicts. Raises ValueError on unreadable PDFs."""
    try:
        reader = PdfReader(pdf_path)
    except PdfReadError as e:
        raise ValueError(f"Could not read PDF (corrupted or invalid format): {e}")

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("This PDF is password-protected and cannot be processed.")

    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page_number": i, "text": text.strip()})

    if not any(p["text"] for p in pages):
        raise ValueError("No extractable text found — this may be a scanned/image-only PDF.")

    return pages


def chunk_pages(pages: list[dict], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    result = []
    for page in pages:
        for i, text in enumerate(splitter.split_text(page["text"])):
            result.append({"chunk_id": f"page{page['page_number']}_chunk{i}", "page_number": page["page_number"], "text": text})
    return result


def embed_batch(batch: list[str], retries: int = 6):
    """Embed a batch, waiting out rate limits (the free tier allows ~100 texts a minute)."""
    for attempt in range(retries):
        try:
            return client.models.embed_content(model="gemini-embedding-001", contents=batch)
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == retries - 1:
                raise
            wait = 25 if e.code == 429 else 2 ** attempt * 2
            log.warning("embedding retry %d/%d in %ds (HTTP %s)", attempt + 1, retries - 1, wait, e.code)
            time.sleep(wait)


def embed_chunks(new_chunks: list[dict], batch_size: int = 20) -> list[dict]:
    texts = [c["text"] for c in new_chunks]
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = embed_batch(batch)
        for j, emb in enumerate(result.embeddings):
            new_chunks[i + j]["embedding"] = emb.values
    return new_chunks


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_")


class DuplicateDocumentError(ValueError):
    pass


def doc_counts() -> dict:
    counts: dict = {}
    for c in chunks:
        key = c.get("doc") or "(unnamed)"
        counts[key] = counts.get(key, 0) + 1
    return counts


def add_document(pdf_path: str, doc_name: str) -> int:
    """Embed a PDF and ADD it to the index. Returns the number of chunks added."""
    global index, chunks, bm25
    with _write_lock:
        if doc_name in {c.get("doc") for c in chunks}:
            raise DuplicateDocumentError(f"A document named '{doc_name}' is already indexed.")

        pages = extract_text_by_page(pdf_path)
        new_chunks = embed_chunks(chunk_pages(pages))
        for c in new_chunks:
            c["old_id"] = c["chunk_id"]
            c["chunk_id"] = f"{doc_name}::{c['chunk_id']}"
            c["doc"] = doc_name

        vectors = np.array([c.pop("embedding") for c in new_chunks]).astype("float32")
        new_index = faiss.clone_index(index)
        new_index.add(vectors)
        merged = chunks + new_chunks

        os.makedirs(DATA_DIR, exist_ok=True)
        faiss.write_index(new_index, INDEX_PATH + ".tmp")
        with open(CHUNKS_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False)
        os.replace(INDEX_PATH + ".tmp", INDEX_PATH)
        os.replace(CHUNKS_PATH + ".tmp", CHUNKS_PATH)

        index, chunks = new_index, merged
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        log.info("indexed %d chunks from %s", len(new_chunks), doc_name)
        return len(new_chunks)
