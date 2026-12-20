import json

from app import rag

K = 5
questions = json.load(open("data/eval/questions.json", encoding="utf-8"))
raw_gold = json.load(open("data/eval/gold_chunks_v2.json", encoding="utf-8"))
gold = {int(qid): {f"attention::{c}" for c in ids} for qid, ids in raw_gold.items()}

scored = [q for q in questions if q["answer_pages"] and q["id"] in gold]
rows = {"Dense": [], "BM25": [], "Hybrid (RRF)": []}


def rank_of(results, qid):
    for i, r in enumerate(results, start=1):
        if r["chunk"]["chunk_id"] in gold[qid]:
            return i
    return None


for q in scored:
    dense20 = rag.search(q["question"], k=20)
    bm25_20 = rag.bm25_search(q["question"], k=20)
    hybrid = rag.rrf_merge([dense20, bm25_20], k=K)
    rows["Dense"].append(rank_of(dense20[:K], q["id"]))
    rows["BM25"].append(rank_of(bm25_20[:K], q["id"]))
    rows["Hybrid (RRF)"].append(rank_of(hybrid, q["id"]))

n = len(scored)
print(f"{n} answerable questions, chunk-level, top {K}, index: {rag.DATA_DIR} ({len(rag.chunks)} chunks)\n")
print(f"{'Method':<14}{'Hit@1':>7}{'Hit@3':>7}{'MRR':>8}")
for name, ranks in rows.items():
    h1 = sum(1 for r in ranks if r == 1)
    h3 = sum(1 for r in ranks if r and r <= 3)
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"{name:<14}{h1:>4}/{n}{h3:>4}/{n}{mrr:>8.3f}")

print("\nRank of the correct chunk per question (None = not in top 5):")
print(f"{'Method':<14}" + "".join(f"#{q['id']:<4}" for q in scored))
for name, ranks in rows.items():
    print(f"{name:<14}" + "".join(f"{str(r):<5}" for r in ranks))