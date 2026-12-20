from app import rag


def chunk(doc, page, cid=None, text="x"):
    c = {"chunk_id": cid or f"{doc}::page{page}_chunk0", "page_number": page, "text": text}
    if doc:
        c["doc"] = doc
    return c


def hit(c, distance=0.5):
    return {"chunk": c, "distance": distance}


def test_tokenize_keeps_decimal_numbers():
    tokens = rag.tokenize("A dropout rate of P_drop = 0.1 and 28.4 BLEU")
    assert "0.1" in tokens
    assert "28.4" in tokens
    assert "p_drop" in tokens
    assert "bleu" in tokens


def test_rrf_prefers_chunks_found_by_both_retrievers():
    a = [{"chunk": chunk("d", 1, "x")}, {"chunk": chunk("d", 2, "y")}]
    b = [{"chunk": chunk("d", 2, "y")}, {"chunk": chunk("d", 3, "z")}]
    merged = rag.rrf_merge([a, b], k=3)
    assert [m["chunk"]["chunk_id"] for m in merged] == ["y", "x", "z"]


def test_rrf_respects_k():
    a = [{"chunk": chunk("d", 1, "x")}, {"chunk": chunk("d", 2, "y")}]
    b = [{"chunk": chunk("d", 2, "y")}]
    merged = rag.rrf_merge([a, b], k=1)
    assert [m["chunk"]["chunk_id"] for m in merged] == ["y"]


def test_is_refusal_variants():
    assert rag.is_refusal("I couldn't find this in the document")
    assert rag.is_refusal("  I couldn't find this in the document.")
    assert rag.is_refusal("I couldn\u2019t find this in the document.")  # curly apostrophe
    assert not rag.is_refusal("Based on the document, BERT uses two tasks (bert, Page 4).")


def test_is_answerable_threshold():
    c = chunk("d", 1)
    assert rag.is_answerable([hit(c, 0.5)])
    assert rag.is_answerable([hit(c, rag.MAX_DISTANCE)])  # the boundary counts as answerable
    assert not rag.is_answerable([hit(c, rag.MAX_DISTANCE + 0.01)])
    assert not rag.is_answerable([])


def test_unique_sources_dedupes_and_sorts():
    retrieved = [
        hit(chunk("bert", 4)),
        hit(chunk("attention", 8)),
        hit(chunk("bert", 4, "bert::page4_chunk1")),
    ]
    assert rag.unique_sources(retrieved) == [
        {"doc": "attention", "page": 8},
        {"doc": "bert", "page": 4},
    ]


def test_source_label_with_and_without_doc():
    assert rag.source_label(chunk("bert", 4)) == "bert, Page 4"
    assert rag.source_label(chunk(None, 4, "page4_chunk0")) == "Page 4"


def test_slugify():
    assert rag.slugify("My Paper (v2)") == "my_paper_v2"
    assert rag.slugify("BERT") == "bert"
    assert rag.slugify("!!!") == ""


def test_chunk_pages_respects_size_and_keeps_page_numbers():
    pages = [
        {"page_number": 1, "text": "Attention is all you need. " * 100},
        {"page_number": 2, "text": ""},
    ]
    chunks = rag.chunk_pages(pages)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 1000 for c in chunks)
    assert all(c["page_number"] == 1 for c in chunks)  # the empty page produced nothing
    assert chunks[0]["chunk_id"] == "page1_chunk0"
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_build_prompt_labels_each_excerpt_with_its_source():
    prompt = rag.build_prompt("What is NSP?", [hit(chunk("bert", 4, text="MLM and NSP"))])
    assert "[bert, Page 4]" in prompt
    assert "MLM and NSP" in prompt
    assert "What is NSP?" in prompt


def test_retrieval_on_an_empty_index_needs_no_network():
    assert rag.index.ntotal == 0
    assert rag.search("anything") == []
    assert rag.bm25_search("anything") == []
    result = rag.retrieve("anything")
    assert result["answerable"] is False
    assert result["chunks"] == []