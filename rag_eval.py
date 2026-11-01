import time
from google.genai import errors
from rag_utils import build_index, retrieve_topK
from run_rag import answer_question

TEST_CASES = [
    # --- answerable ---
    {"id": "revenue", "type": "answerable", "q": "What was Acme's revenue this quarter?",
     "expected_chunks": ["c1"], "key_facts": ["4.2"]},
    {"id": "guidance", "type": "answerable", "q": "Did the company update its guidance for the year?",
     "expected_chunks": ["c6"], "key_facts": ["16.5"]},
    {"id": "cloud", "type": "answerable", "q": "How is the cloud business performing?",
     "expected_chunks": ["c2"], "key_facts": ["31"]},
    {"id": "risks", "type": "answerable", "q": "What could hurt results going forward?",
     "expected_chunks": ["c7"], "key_facts": ["supply chain"]},
    {"id": "cash_return", "type": "answerable", "q": "Is Acme returning cash to shareholders?",
     "expected_chunks": ["c8"], "key_facts": ["2 billion"]},
    {"id": "profitability", "type": "answerable", "q": "How profitable was the quarter?",
     "expected_chunks": ["c4", "c5"], "key_facts": ["310", "58.3"]},
    {"id": "shrank", "type": "answerable", "q": "Which segment shrank?",
     "expected_chunks": ["c3"], "key_facts": ["devices"]},
    # --- unanswerable ---
    {"id": "employees", "type": "unanswerable", "q": "How many employees does Acme have?"},
    {"id": "q2_revenue", "type": "unanswerable", "q": "What was Acme's revenue in Q2?"},
    # --- forced retrieval miss ---
    {"id": "buyback_forced_miss", "type": "forced_miss", "q": "Is Acme buying back stock?",
     "force_chunks": ["c1", "c2", "c3"]},
]

def check(case, result):
    """Return a list of (check_name, passed) for one test case."""
    if case["type"] == "answerable":
        cited_ok = any(c in case["expected_chunks"] for c in result.cited_chunks)
        fact_ok = any(f.lower() in result.answer.lower() for f in case["key_facts"])
        return [("found", result.found is True),
                ("citation", cited_ok),
                ("key_fact", fact_ok)]
    else:  # unanswerable or forced_miss
        return [("found", result.found is False),
                ("no_citation", len(result.cited_chunks) == 0)]

if __name__ == "__main__":
    index = build_index()
    summary = {}  # {type: [passed, total]}
    error_cases = 0

    for case in TEST_CASES:
        # 1. Pick chunks: forced (wrong on purpose) or retrieved
        chunk_ids = case.get("force_chunks")
        if chunk_ids is None:
            chunk_ids = [cid for _, cid in retrieve_topK(case["q"], index)]

        # 2. Ask Gemini; log infrastructure errors instead of crashing
        try:
            result = answer_question(case["q"], chunk_ids)
        except errors.APIError as e:
            print(f"\nERROR  {case['id']}: API error {e.code}")
            error_cases += 1
            continue
        if result is None:
            print(f"\nERROR  {case['id']}: response didn't match schema")
            error_cases += 1
            continue

        # 3. Check and report
        checks = check(case, result)
        case_pass = all(ok for _, ok in checks)
        print(f"\n{'PASS' if case_pass else 'FAIL'}  {case['id']} ({case['type']})")
        print(f"  chunks given: {chunk_ids}")
        print(f"  answer: {result.answer}")
        print(f"  cited: {result.cited_chunks}  found: {result.found}")
        print("  checks: " + ", ".join(f"{name} {'✓' if ok else '✗'}" for name, ok in checks))

        # 4. Tally by type
        passed, total = summary.get(case["type"], [0, 0])
        summary[case["type"]] = [passed + int(case_pass), total + 1]

        time.sleep(13)

    print("\n===== SUMMARY =====")
    for t, (passed, total) in summary.items():
        print(f"{t:<14} {passed}/{total} passed")
    print(f"errored (not scored): {error_cases}")