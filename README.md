# AI QA Lab: Evaluating LLM, RAG and Agent Systems on a Real Earnings Release

![Tests](https://github.com/bhatshaman/ai-qa-lab/actions/workflows/tests.yml/badge.svg)

A hands-on evaluation lab for LLM applications. I built a retrieval-augmented generation (RAG) pipeline and a tool-calling agent over **Alphabet's Q3 2026 earnings release**, then designed the test sets, checks, LLM judges and CI needed to measure whether they give **correct, grounded answers and admit when they can't**.

The focus is the **evaluation engineering**, not the app: test design, oracle design, judge validation against human labels, failure diagnosis by component, and running evals automatically in CI.

---

## Key results

| Area | Result |
|---|---|
| RAG eval on the real earnings release | Answerable **5/6**, unanswerable **2/2** (correct refusals, no hallucinated answers) |
| Faithfulness judge (LLM-as-judge) vs. my human labels | **11/11** agreement (5 GOOD / 6 BAD answers) |
| Completeness judge vs. my human labels | **6/8 → 7/8** after one rubric revision |
| DeepEval `FaithfulnessMetric` vs. my human labels | **3/4** with defaults → **4/4** after tuning to a strict policy |
| Tool-calling agent eval | **6/6** (argument-order trap, negative growth, tool error, multi-call) |
| Chunking change (150/30 → 200/80 words) | Fixed 1 failing case, **0 regressions** |
| CI (GitHub Actions) | Unit tests + LLM judge regression test on every push, with verified failure detection |

---

## System under test

### RAG pipeline

```mermaid
flowchart LR
    A[Earnings release<br/>3,724 words] --> B[Chunker<br/>200 words, 80 overlap<br/>31 chunks]
    B --> C[Embeddings<br/>gemini-embedding-2]
    Q[Question] --> D[Embed question]
    C --> E[Cosine similarity<br/>top-3 chunks]
    D --> E
    E --> F[Gemini Flash<br/>grounded answer as JSON:<br/>answer, cited_chunks, found]
```

- The generator is instructed to answer **only** from the retrieved chunks, cite chunk IDs, and return `found: false` when the answer isn't there.
- Output is **schema-enforced JSON** (Pydantic), so it can be checked automatically.

### Tool-calling agent

- A manual agent loop (`run_with_tools`) around a `growth_pct(old, new)` calculator tool.
- The model **requests** tool calls; my code runs them, catches tool errors (e.g., division by zero) and sends results back. Safety limit: max 3 rounds.
- Every run produces a **trace** (tool calls, arguments, results or errors, final answer) that the eval inspects.

---

## Eval design

### Test types

| RAG | Agent |
|---|---|
| **Answerable:** the document contains the answer | **Needs tool** vs. **no tool needed** |
| **Unanswerable:** it doesn't (e.g., "Q4 guidance") → must refuse | **Argument-order trap:** numbers mentioned in reverse order |
| **Forced retrieval miss:** wrong chunks on purpose → must refuse, not guess | **Decline:** the negative sign must survive into the answer |
| **Traps:** period confusion (2025 vs. 2026), look-alike metrics, overclaims, multi-chunk "why" questions | **Tool error:** ÷0 must be explained, not replaced by a made-up % |
| | **Multi-call:** two growth rates in one question |

### Three layers of checks

1. **Code checks** (exact, cheap, deterministic)
   - `found`, `grounded_citations` (cited only chunks it was given), `evidence` (a cited chunk contains the proof text), `key_fact`
   - Agent: `tool_used`, `args_correct`, numeric values within ±0.1
2. **LLM judges** (meaning, binary PASS/FAIL, one judge per failure mode)
   - **Faithfulness:** is every claim supported by the given chunks?
   - **Completeness:** does the answer omit source information that would change the reader's conclusion?
3. **Diagnostics** (printed, not scored)
   - "Did retrieval deliver the evidence?" separates **retrieval failures** from **generation failures**.

### Design decisions

- **Evidence text, not chunk IDs, as the oracle.** Chunk IDs change whenever chunking changes; evidence text survives. This paid off: the chunking change caused zero false failures.
- **ERROR ≠ FAIL.** Provider errors (429/503) are retried and reported separately; they never count as model failures.
- **"Not stated" ≠ `False`.** Schemas allow `None`, so the model can say "unknown" instead of being forced to guess.
- **Binary thresholds for faithfulness.** Fractional scores vary with how an LLM splits an answer into claims; PASS/FAIL at threshold 1.0 stayed stable.
- **Same judge model when comparing judging methods**, so only one variable changes at a time.

---

## Judge validation (meta-evaluation)

An LLM judge is only useful if it agrees with a human expert, so every judge was validated against labeled examples before being trusted.

- **Faithfulness judge:** 11 hand-labeled answers covering paraphrases, correct refusals, wrong direction, wrong period (read from a scrambled table), invented causes and partially wrong answers → **11/11**.
- **Completeness judge:** 8 labeled answers → **6/8**. Both misses were *too lenient* (the dangerous direction in finance). The judge's reasoning showed it **saw** the contrary information but applied a looser standard of "material", a **policy gap, not a reading error**. One rubric revision → **7/8**.
- **DeepEval comparison:** DeepEval's faithfulness metric treats unverifiable ("borderline") claims as faithful by default, so it passed an unsupported industry ranking. With `penalize_ambiguous_claims=True` and `threshold=1.0` it matched my labels **4/4**.

---

## Selected findings

1. **Embeddings measure topic, not truth.** "Revenue rose 12%" vs. "Revenue fell 12%" scored **0.923**, higher than true paraphrases. Embedding similarity is useful for retrieval but unusable as a correctness metric.
2. **"Why" questions defeat embedding retrieval.** For "Why did net income decline?", the explanatory chunk ranked **#12 of 31**. Rephrased with the cause's own words, it ranked **#1**: a vocabulary gap between the question (the effect) and the answer (the cause).
3. **Verify the root cause before fixing.** My first explanation for a failing case ("the sentence was split by chunking") was wrong. A 10-second check showed the full sentence existed in another chunk; retrieval was picking a **partial near-duplicate created by overlap**. The fix worked, but for a different reason than first assumed.
4. **Faithful ≠ complete.** An answer quoting only the preferred-stock dividend was fully supported (faithfulness PASS) but misleading: it omitted the common dividend, zero buybacks and new share issuance. This led to a separate completeness judge.
5. **Judges fail on policy, not just reading.** The completeness judge noticed the negative quarterly free cash flow but judged it immaterial. Judges need an explicit, written policy, validated against labels.
6. **Framework defaults are policy decisions.** DeepEval's default threshold (0.5) would pass an answer that is half unfaithful; its default treatment of unverifiable claims is lenient. Both had to be set explicitly.
7. **Temperature 0 isn't deterministic, and the model can change underneath you.** 10 runs at temperature 0 gave 10 different outputs. Requests for `gemini-3.5-flash` were served by `gemini-3.6-flash`, so every run should log `model_version`.
8. **Schema-enforced JSON is essential.** Prompt-only JSON failed to parse (markdown fences), invented its own keys, and returned numbers as text with units. Schema-enforced output: 5/5 fields correct.
9. **Ingestion bugs corrupt data silently.** A Mac Roman → UTF-8 conversion turned en dashes into Cyrillic "Р" with no error. In financial text, a dash can be a minus sign.
10. **Perfect scores mean the eval is too easy.** An ablation produced 60/60 for both variants, so the eval couldn't tell them apart. Harder, real-document cases were needed.
11. **Flaky CI is a real risk.** A provider 503 made CI fail with no code change. Reruns are restricted to provider errors (`--only-rerun "503|429|UNAVAILABLE"`) so real regressions still fail immediately.

---

## Continuous integration

`.github/workflows/tests.yml` runs on every push to `main` and on demand:

1. Check out code → set up Python 3.11 → install `requirements.txt`
2. **Unit tests** (`test_tools.py`): deterministic tests of the agent's calculator tool, including its error path. No API calls.
3. **LLM judge regression test** (`test_judge_regression.py`): checks the judge still agrees with a human label, catching **judge drift** (silent model swaps, framework updates).

- **Fail-fast order:** cheap tests first, so a broken build never spends API quota.
- **Secrets:** the API key lives in GitHub Secrets and is never in code.
- **Verified detection:** a deliberately wrong expected value turned CI red at the unit-test step, the LLM step was skipped, and reverting turned it green.

---

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key_here" > .env

pytest test_tools.py -v               # free, no API calls
pytest test_judge_regression.py -v    # LLM judge regression (uses API)
python real_rag_eval.py               # full RAG eval on the earnings release
python tool_eval.py                   # tool-calling agent eval
python judge_eval.py                  # faithfulness judge vs. human labels
python completeness_eval.py           # completeness judge vs. human labels
python deepeval_faith.py              # DeepEval faithfulness vs. human labels
```

Runs on the Gemini API free tier. Scripts include rate-limit pauses and a shared retry helper (`retry.py`).

### Key files

| File | Purpose |
|---|---|
| `rag_utils.py` | Embedding, indexing, cosine retrieval |
| `chunker.py` | Fixed-size chunking with overlap |
| `run_rag.py` | Prompt construction + grounded answer generation |
| `real_rag_eval.py` | RAG eval: code checks, faithfulness judge, retrieval diagnostic |
| `retrieval_debug.py` | Ranks every chunk to diagnose retrieval misses |
| `tool_calling.py` / `tool_eval.py` | Agent loop and its eval |
| `judge_eval.py` / `completeness_eval.py` | LLM judges + agreement with human labels |
| `deepeval_faith.py` | DeepEval comparison |
| `retry.py` | Retry helper for temporary provider errors (with a mock test) |
| `test_tools.py` / `test_judge_regression.py` | pytest suites run in CI |
| `docs/earnings.txt` | Source document (Alphabet Q3 2026 earnings press release, public) |
| `experiments/` | Early learning scripts: API basics, temperature, system prompts, JSON output, embeddings, retrieval |

---

## Limitations

- **Small datasets:** 8 RAG cases, 11 + 8 labeled judge examples. With 0 errors in 11 cases, the true judge error rate could still be up to ~27% (rule of three).
- **One document**, copied by hand from a PDF; tables are scrambled in the text.
- **The completeness rubric was tuned on its labeled set** with no held-out set yet, so 7/8 may be optimistic.
- **Mostly single runs** because of free-tier quotas; generation varies between runs.
- **Open failure:** `net_income_why` (retrieval vocabulary gap) is diagnosed but not yet fixed.

## Next steps

- Reranking or query rewriting for "why" questions, measured on the full eval
- Held-out labeled set for the completeness judge
- Pull-request checks with branch protection
- Model comparison (Gemini vs. Claude) with promptfoo
- A larger golden set from a full 10-Q, with text extracted programmatically
