# DocMind AI

![tests](https://github.com/kartik8net/docmind-ai/actions/workflows/tests.yml/badge.svg)

**Ask questions about your PDFs and get answers that show where they came from.**

DocMind AI is a small web service for question answering over documents. You upload PDFs, ask questions in plain language, and it replies with an answer plus the paper and page number it used. If the documents don't contain the answer, it says so instead of making something up.

It is built on retrieval-augmented generation (RAG): find the relevant passages first, then have a language model answer using only those passages.

## Example

Question: *"How many attention heads does the base model use?"*

```text
Based on the provided document, the model employs h = 8 parallel
attention layers, or heads (Page 5).
```

Question: *"What is the architecture of GPT-3?"* (not in the indexed papers)

```text
I couldn't find this in the document.
```

## How it works

1. **Upload.** The text of each PDF is extracted page by page, split into overlapping chunks of about 1,000 characters, turned into vectors with Google's Gemini embedding model, and stored in a FAISS index together with the document name and page number.
2. **Ask.** A follow-up such as "how many of them?" is first rewritten into a standalone question using the conversation history.
3. **Search in two ways.** Vector search finds passages with similar meaning, and BM25 keyword search finds passages with matching words. The two rankings are merged with reciprocal rank fusion.
4. **Check.** If even the closest passage is far from the question, the service replies "not found" without asking the language model to answer.
5. **Answer.** The top three passages, labelled with paper and page, go to a Gemini model with the instruction to answer only from them and to cite them.
6. **Reply.** The response has the answer and the list of source papers and pages. It can also be streamed as it is written.

## Features

- Upload any text-based PDF. Each upload is added to the index, and answers name the source paper.
- Multi-turn conversations stored in SQLite.
- Streaming answers over server-sent events.
- Hybrid retrieval (meaning and keywords), with measured results (see below).
- Refuses unanswerable questions.
- Clear errors for corrupted, password-protected and scanned PDFs, duplicate document names, and an unreachable model.
- Optional API key and per-IP rate limit to protect the model quota.
- Request logging that never records API keys or question text.
- 46 automated tests that run offline, plus CI on every push.

## Quick start

You need Python 3.12 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/kartik8net/docmind-ai.git
cd docmind-ai
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a file named `.env` containing:

```text
GOOGLE_API_KEY=your-key-here
```

Start the server:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation. The server starts with an empty index, and your first upload creates it.

## Using the API

```bash
# 1. Add a PDF (the name appears in answers)
curl -X POST "http://127.0.0.1:8000/documents/upload?name=mypaper" -F "file=@mypaper.pdf"

# 2. Start a conversation
curl -X POST http://127.0.0.1:8000/conversations
# -> {"id": 1}

# 3. Ask a question
curl -X POST http://127.0.0.1:8000/conversations/1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main contribution of this paper?"}'
```

On Windows PowerShell, use `curl.exe`. If you set `DOCMIND_API_KEY`, add `-H "X-API-Key: your-key"` to every request except `/health`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and number of indexed chunks |
| `GET /documents` | Indexed documents and their chunk counts |
| `POST /documents/upload` | Add a PDF (`?name=` sets its name) |
| `POST /conversations` | Start a conversation |
| `POST /conversations/{id}/chat` | Ask a question, get the full answer |
| `POST /conversations/{id}/chat/stream` | Ask a question, answer streamed as events |

The answer response contains `answer`, `sources` (for example `[{"doc": "bert", "page": 4}]`), `pages` and the rewritten `standalone_question`.

## Configuration

All settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | required | Gemini API key |
| `DOCMIND_DATA_DIR` | `data/multi` | Where the index (`index.faiss`, `chunks.json`) is stored |
| `DOCMIND_DB_PATH` | `docmind.db` | SQLite file for conversations |
| `DOCMIND_API_KEY` | unset | If set, requests must send it as an `X-API-Key` header |
| `DOCMIND_RATE_LIMIT` | unset | If set, maximum requests per minute per IP address |

## Tests

```bash
python -m pytest -q
```

The 46 tests use a fake API key and a mocked Gemini client, so they run offline and use no quota. They cover the retrieval helpers, the conversation repository, the chat, upload and streaming endpoints, authentication, rate limiting and logging. I also checked that they catch a regression by deliberately breaking the distance threshold and confirming they failed.

## How well does retrieval work?

The test set has 12 answerable questions about one paper (*Attention Is All You Need*). They are searched in an index of four papers (that paper, BERT, the Bahdanau attention paper and ConvS2S), 272 chunks in total, so the other three papers act as distractors. A hit means the correct chunk is among the top results.

| Method | Correct chunk ranked 1st | In top 3 | MRR |
|---|---|---|---|
| Meaning only (dense) | 7/12 | 10/12 | 0.725 |
| Keywords only (BM25) | 8/12 | 11/12 | 0.764 |
| Both, merged (hybrid) | 8/12 | 12/12 | 0.819 |

Dense search missed one question that BM25 found, and BM25 missed another that dense search found. The merged ranking found all twelve in its top three.

**Treat this as indicative, not conclusive.** Twelve questions is small, and one question moves a score by about 8 points. All questions are about one paper, so the test measures resistance to distractor papers, not coverage of the other three.

<!-- REPLACE THIS COMMENT with one honest sentence about how the 12 questions and their answer labels were made, then delete the comment markers. -->

Reproduce it:

```bash
# put the four PDFs in data/sample_docs/ with exactly these names:
#   1706.03762v7.pdf   (Attention Is All You Need)
#   bert.pdf
#   bahdanau.pdf
#   convs2s.pdf
python -m scripts.build_index

# Linux / macOS
DOCMIND_DATA_DIR=data/rebuilt python -m scripts.eval_retrieval
# Windows PowerShell
$env:DOCMIND_DATA_DIR = "data/rebuilt"; python -m scripts.eval_retrieval
```

The PDFs are not included in this repository. The question and answer-label files are in `data/eval/`.

## Known limitations

- **Sources are the retrieved passages, not only the ones the answer cites.** The `sources` list can include a passage the answer didn't use.
- **Questions that fit several papers are answered from one of them without saying so.** "What dropout rate does the base model use?" is true of both the Transformer and BERT.
- **The distance cutoff only catches unrelated questions.** Related-but-unanswered questions (for example about GPT-3 when none of the papers cover it) pass the cutoff, and in my checks the model's instructions made it refuse them. I tried three such questions, so this is a spot check and not a guarantee.
- **Text-based PDFs only.** Scanned PDFs are rejected because there is no OCR step.
- **One process.** The index and the rate limiter live in memory, so it isn't built to run as several workers.
- **No duplicate detection by content.** The same PDF uploaded under two names is indexed twice, and there is no way to delete a document yet.
- **The free Gemini tier is rate limited.** Large uploads can take a few minutes, because the service waits out the limit and retries.
- **No public demo.** It runs locally. A public URL would let strangers use the model quota.

## Project layout

```text
app/
  main.py            chat, upload, health and list endpoints, request logging
  streaming.py       the streaming chat endpoint
  rag.py             chunking, embeddings, hybrid search, prompting, uploads
  security.py        API key check and rate limiting
  models.py db.py repositories.py   conversation storage (SQLite)
scripts/
  build_index.py     rebuild the index from PDFs
  eval_retrieval.py  reproducible retrieval evaluation
tests/               46 offline tests
data/eval/           evaluation questions and answer labels
01_pdf_extraction.ipynb   the notebook where the pipeline was first prototyped
Dockerfile, docker-compose.yml
```

## Docker

A `Dockerfile` and `docker-compose.yml` are included. **They have not been built or run yet.** I wrote them without Docker installed, so they may need small fixes. The compose file stores data in a volume and refuses to start unless `GOOGLE_API_KEY` and `DOCMIND_API_KEY` are set.

```bash
GOOGLE_API_KEY=... DOCMIND_API_KEY=... docker compose up --build
```

## Acknowledgements

Built with FastAPI, FAISS, rank_bm25, pypdf, SQLAlchemy and the Google Gemini API. The project started from studying the architecture of the open-source [pdf-chatgpt](https://github.com/OlehDatsyk/pdf-chatgpt) project, and this one adds hybrid retrieval, multiple documents, authentication, tests and an evaluation.

<!-- OPTIONAL: if you want to credit AI help, replace this comment with one plain sentence, for example: I used an AI assistant for guidance and debugging, and I ran and tested everything myself. -->

Built by Kartik Yadav.