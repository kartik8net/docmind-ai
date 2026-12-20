# DocMind AI

![tests](https://github.com/kartik8net/docmind-ai/actions/workflows/tests.yml/badge.svg)

A RAG chatbot over PDFs. Upload papers, ask questions, get answers that cite the paper and page they came from. Built with FastAPI, FAISS, BM25 and the Gemini API.

## What it does

- **Hybrid retrieval:** dense embeddings (FAISS) and keyword search (BM25), merged with reciprocal rank fusion.
- **Multi-document index:** each upload is added to the index, and answers name the source paper.
- **Conversation memory:** follow-up questions like "how many of them?" are rewritten into standalone questions before searching. History is stored in SQLite.
- **Streaming answers** over server-sent events.
- **Refuses what it can't answer:** a distance cutoff skips the model for unrelated questions, and the prompt tells the model to say when the answer isn't in the excerpts.
- **Resilience:** model fallback and retries on rate limits and overload, and a clean 503 when the model is unreachable.

## API

| Endpoint | Purpose |
|---|---|
| `POST /conversations` | Start a conversation |
| `POST /conversations/{id}/chat` | Ask a question |
| `POST /conversations/{id}/chat/stream` | Ask a question, streamed as events |
| `POST /documents/upload` | Add a PDF (`?name=` sets the document name) |
| `GET /documents` | List indexed documents and chunk counts |

## Run it

```bash
python -m venv venv
pip install -r requirements.txt
```

Create a `.env` file with `GOOGLE_API_KEY=your-key`, then:

```bash
uvicorn app.main:app --reload
```

The server reads its index from `data/multi` by default (set `DOCMIND_DATA_DIR` to change it). With no index it starts empty, and uploads create one. To rebuild the 4-paper index used in the evaluation, put the PDFs in `data/sample_docs` and run `python -m scripts.build_index`. The PDFs are not included in this repo.

## Tests

```bash
python -m pytest -q
```

29 offline tests. They use a fake API key and a mocked Gemini client, so they need no network and spend no quota.

## Retrieval evaluation

12 answerable questions about one paper (Attention Is All You Need), searched in a 272-chunk index of four papers (Attention, BERT, Bahdanau, ConvS2S). Correct chunk found, chunk level:

| Method | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Dense | 7/12 | 10/12 | 0.725 |
| BM25 | 8/12 | 11/12 | 0.764 |
| Hybrid (RRF) | 8/12 | 12/12 | 0.819 |

Reproduce with `python -m scripts.eval_retrieval`.

**Caveats:** with 12 questions, one question moves a score by 8 points, so treat these as indicative and not as proof. All questions concern one paper, so the eval measures resistance to distractor papers, not coverage of the other three.

## Known limitations

- `sources` lists the chunks that were retrieved, not only the ones the answer cites.
- A question that fits several papers (for example "dropout rate of the base model" fits both Attention and BERT) is answered from one of them without saying it's ambiguous.
- The distance cutoff catches only unrelated questions. Near-topic questions (GPT-3, ResNet) pass it, and refusing them depends on the model.
- No authentication or rate limiting yet, and one process holds the index in memory.
- Uploading the same PDF under a different name indexes it twice.