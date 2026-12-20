"""Rebuild a multi-document index from PDFs.

Usage: python -m scripts.build_index [pdf_dir] [out_dir]
"""
import os
import sys
import time

pdf_dir = sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/rebuilt"
os.environ["DOCMIND_DATA_DIR"] = out_dir  # must be set before app.rag is imported

from app import rag  # noqa: E402

NAMES = {"1706.03762v7": "attention"}
ORDER = ["1706.03762v7", "bert", "bahdanau", "convs2s"]

if rag.chunks:
    sys.exit(f"{out_dir} already contains an index; delete it first to rebuild.")

pdfs = {
    os.path.splitext(f)[0]: os.path.join(pdf_dir, f)
    for f in os.listdir(pdf_dir)
    if f.lower().endswith(".pdf")
}
stems = [s for s in ORDER if s in pdfs] + sorted(s for s in pdfs if s not in ORDER)

for stem in stems:
    name = NAMES.get(stem, rag.slugify(stem))
    start = time.time()
    count = rag.add_document(pdfs[stem], name)
    print(f"{name:<10} {count:>4} chunks  ({time.time() - start:.0f}s)")
print("total:", len(rag.chunks))