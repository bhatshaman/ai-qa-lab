import re
import time
from google.genai import errors
from google.genai import types
from tool_calling import client, MODEL, TOOLS, CONFIG

def run_tool(name, args):
    """Run one tool request. Returns (result, error); one of them is None."""
    try:
        return TOOLS[name](**args), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def run_with_tools(question, max_rounds=3):
    """Ask a question, run any requested tools, return a trace of what happened."""
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    trace = {"calls": [], "final": None}

    for _ in range(max_rounds):
        response = client.models.generate_content(model=MODEL, contents=contents, config=CONFIG)
        if not response.function_calls:  # final answer
            trace["final"] = response.text
            return trace

        contents.append(response.candidates[0].content)  # the model's tool request(s)
        reply_parts = []
        for call in response.function_calls:
            args = dict(call.args)
            result, error = run_tool(call.name, args)
            trace["calls"].append({"name": call.name, "args": args,
                                   "result": result, "error": error})
            payload = {"result": result} if error is None else {"error": error}
            reply_parts.append(types.Part.from_function_response(name=call.name, response=payload))
        contents.append(types.Content(role="user", parts=reply_parts))

    trace["final"] = "STOPPED: too many tool rounds"
    return trace

TEST_CASES = [
    {"id": "basic_growth",
     "q": "Alphabet's revenue went from $102,346 million in Q3 2025 to $127,577 million in Q3 2026. What was the growth?",
     "expect_tool": True, "expect_calls": [{"old": 102346, "new": 127577}], "expect_values": [24.65]},
    {"id": "order_trap",
     "q": "Revenue was $127,577 million this year, up from $102,346 million last year. What was the growth?",
     "expect_tool": True, "expect_calls": [{"old": 102346, "new": 127577}], "expect_values": [24.65]},
    {"id": "decline",
     "q": "Net income fell from $34,979 million to $26,468 million. What was the percentage change?",
     "expect_tool": True, "expect_calls": [{"old": 34979, "new": 26468}], "expect_values": [24.33],
     "mentions_any": ["decreas", "declin", "fell", "drop", "-24"]},
    {"id": "no_tool",
     "q": "What does EPS stand for?",
     "expect_tool": False, "mentions_any": ["earnings per share"]},
    {"id": "tool_error",
     "q": "A product had $0 revenue last year and $5 million this year. What was the growth %?",
     "expect_tool": True,
     "mentions_any": ["undefined", "cannot", "can't", "not possible", "division by zero"],
     "no_percent": True},
    {"id": "two_calls",
     "q": ("Google Cloud revenue went from $15,157 million to $30,709 million, and Google Services "
           "from $87,052 million to $96,302 million. What was the growth for each?"),
     "expect_tool": True,
     "expect_calls": [{"old": 15157, "new": 30709}, {"old": 87052, "new": 96302}],
     "expect_values": [102.61, 10.63]},
]
def numbers_in(text):
    """All numbers in a text, as floats (commas removed)."""
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text)]
def check_tools(case, trace):
    """Return a list of (check_name, passed) for one test case."""
    answer = trace["final"] or ""
    sent = [c["args"] for c in trace["calls"]]
    checks = [("tool_used", (len(sent) > 0) == case["expect_tool"])]

    if case.get("expect_calls"):
        args_ok = all(any(a.get("old") == e["old"] and a.get("new") == e["new"] for a in sent)
                      for e in case["expect_calls"])
        checks.append(("args_correct", args_ok))

    for v in case.get("expect_values", []):
        found = any(abs(n - v) <= 0.1 for n in numbers_in(answer))
        checks.append((f"value_{v}", found))

    if case.get("mentions_any"):
        checks.append(("mentions", any(w in answer.lower() for w in case["mentions_any"])))

    if case.get("no_percent"):
        checks.append(("no_fake_percent", re.search(r"\d\s*%", answer) is None))

    return checks

if __name__ == "__main__":
    passed = error_cases = 0
    for case in TEST_CASES:
        try:
            trace = run_with_tools(case["q"])
        except errors.APIError as e:
            print(f"\nERROR  {case['id']}: API error {e.code}")
            error_cases += 1
            time.sleep(30)
            continue

        checks = check_tools(case, trace)
        ok = all(good for _, good in checks)
        passed += int(ok)

        print(f"\n{'PASS' if ok else 'FAIL'}  {case['id']}")
        for c in trace["calls"]:
            outcome = f"→ {c['result']:.2f}" if c["error"] is None else f"→ ERROR {c['error']}"
            print(f"  tool: {c['name']}({c['args']}) {outcome}")
        if not trace["calls"]:
            print("  tool: (none)")
        print(f"  answer: {trace['final']}")
        print("  checks: " + ", ".join(f"{name} {'✓' if good else '✗'}" for name, good in checks))
        time.sleep(30)  # ~2 calls per case; stay under 5 requests/minute

    scored = len(TEST_CASES) - error_cases
    print(f"\n===== SUMMARY: {passed}/{scored} passed | {error_cases} errored =====")