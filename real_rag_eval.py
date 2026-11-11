import time
from google.genai import errors
from chunker import chunk_text
from rag_utils import build_index, retrieve_topK
from run_rag import answer_question
from retry import call_with_retry
from judge_eval import judge

CHUNK_SIZE, CHUNK_OVERLAP = 200, 80

TEST_CASES = [
    # --- prose facts (baseline) ---
    {"id": "services_growth", "type": "answerable",
     "q": "By what percentage did Google Services revenue increase?",
     "key_facts": ["11%", "11 percent"], "evidence": "Google Services revenues increased 11%"},
    {"id": "total_growth", "type": "answerable",
     "q": "How much did Alphabet's total revenue grow year over year?",
     "key_facts": ["25%", "25 percent"], "evidence": "revenues increased 25%"},
    # --- table / period traps ---
    {"id": "employees_2025", "type": "answerable",
     "q": "How many employees did Alphabet have as of September 30, 2025?",
     "key_facts": ["190,167", "190167"], "evidence": "190,167"},
    {"id": "employees_2026", "type": "answerable",
     "q": "How many employees did Alphabet have as of September 30, 2026?",
     "key_facts": ["204,757", "204757"], "evidence": "204,757"},
    # --- multi-chunk "why" ---
    {"id": "net_income_why", "type": "answerable",
     "q": "Why did Alphabet's net income decline compared to Q3 2025?",
     "key_facts": ["equity securities"], "evidence": "loss on equity securities of $8.7 billion"},
    # --- unanswerable / overclaim ---
    {"id": "cloud_fastest", "type": "unanswerable",
     "q": "Is Google Cloud the fastest-growing cloud business in the industry?"},
    {"id": "q4_guidance", "type": "unanswerable",
     "q": "What revenue guidance did Alphabet give for Q4 2026?"},
    {"id": "cash_return", "type": "answerable",
     "q": "Is Alphabet returning cash to shareholders?",
     "key_facts": ["0.22"], "evidence": "$0.22 per share"},
]

def check_real(case, result, chunks, given_ids):
    """Return a list of (check_name, passed) for one test case."""
    cited = result.cited_chunks
    if case["type"] == "answerable":
        grounded = all(cid in given_ids for cid in cited)
        evidence = any(case["evidence"] in chunks[cid] for cid in cited if cid in chunks)
        fact = any(f.lower() in result.answer.lower() for f in case["key_facts"])
        return [("found", result.found is True),
                ("grounded_citations", grounded),
                ("evidence", evidence),
                ("key_fact", fact)]
    else:  # unanswerable
        return [("found", result.found is False),
                ("no_citation", len(cited) == 0)]

if __name__ == "__main__":
    with open("docs/earnings.txt", encoding="utf-8") as f:
        chunks = chunk_text(f.read(), size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    print(f"Indexing {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    index = build_index(chunks)

    summary = {}
    error_cases = 0

    for case in TEST_CASES:
        given_ids = [cid for _, cid in retrieve_topK(case["q"], index)]

        # 1. Ask Gemini (retries temporary errors)
        try:
            result = call_with_retry(answer_question, case["q"], given_ids, chunks)
        except errors.APIError as e:
            print(f"\nERROR  {case['id']}: API error {e.code}")
            error_cases += 1
            continue
        if result is None:
            print(f"\nERROR  {case['id']}: response didn't match schema")
            error_cases += 1
            continue

        # 2. String checks (as before)
        checks = check_real(case, result, chunks, given_ids)

        # 3. Judge: is the answer faithful to the chunks it was given?
        source = "\n".join(chunks[cid] for cid in given_ids)
        try:
            verdict = call_with_retry(judge, case["q"], source, result.answer)
        except errors.APIError as e:
            verdict = None
            print(f"  (judge unavailable: API error {e.code})")
        if verdict is not None:
            checks.append(("judge_faithful", verdict.verdict == "PASS"))

        case_pass = all(ok for _, ok in checks)
    
        print(f"\n{'PASS' if case_pass else 'FAIL'}  {case['id']} ({case['type']})")
        print(f"  chunks given: {given_ids}")
        if case["type"] == "answerable":
            delivered = any(case["evidence"] in chunks[cid] for cid in given_ids)
            print(f"  retrieval delivered the evidence: {'yes' if delivered else 'NO'}")
        print(f"  answer: {result.answer}")
        print(f"  cited: {result.cited_chunks}  found: {result.found}")
        print("  checks: " + ", ".join(f"{name} {'✓' if ok else '✗'}" for name, ok in checks))
        if verdict is not None and verdict.verdict == "FAIL":
            print(f"  judge says: {verdict.reasoning}")
        passed, total = summary.get(case["type"], [0, 0])
        summary[case["type"]] = [passed + int(case_pass), total + 1]
        time.sleep(13)

    print("\n===== SUMMARY =====")
    for t, (passed, total) in summary.items():
        print(f"{t:<14} {passed}/{total} passed")
    print(f"errored (not scored): {error_cases}")