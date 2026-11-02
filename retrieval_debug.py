from chunker import chunk_text
from rag_utils import build_index, embed, cosine

EVIDENCE = "loss on equity securities of $8.7 billion"
QUERIES = [
    "Why did Alphabet's net income decline compared to Q3 2025?",  # original
    "What decreased Alphabet's net income in Q3 2026?",            # document's wording
    "effect of the loss on equity securities on net income",       # cause-focused
]

with open("docs/earnings.txt", encoding="utf-8") as f:
    chunks = chunk_text(f.read())
index = build_index(chunks)

evidence_ids = [cid for cid, text in chunks.items() if EVIDENCE in text]
print(f"Evidence is in: {evidence_ids}")

for q in QUERIES:
    q_vec = embed(q)
    ranking = sorted([(cosine(q_vec, vec), cid) for cid, vec in index.items()], reverse=True)
    print(f"\nQ: {q}")
    for rank, (score, cid) in enumerate(ranking, start=1):
        if rank <= 5 or cid in evidence_ids:
            mark = "  <-- evidence" if cid in evidence_ids else ""
            print(f"  #{rank:<2} {score:.3f}  {cid}: {chunks[cid][:60]}{mark}")