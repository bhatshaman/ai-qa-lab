import time
from google.genai import errors
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from google.genai import errors
from retry import call_with_retry

load_dotenv()
client = genai.Client()
JUDGE_MODEL = "gemini-3.5-flash-lite"  # different model from the one being tested

LABELED = [
    {"id": "cloud_paraphrase",
     "question": "How did Google Cloud perform in Q3 2026?",
     "chunk": "Google Cloud delivered record growth as revenues increased 103% to $30.7 billion, "
              "led by strong growth in Google Cloud Platform (GCP) across enterprise AI infrastructure "
              "and enterprise AI solutions, as well as core GCP services.",
     "answer": "Google Cloud revenue more than doubled, rising 103% to $30.7 billion, driven by GCP's enterprise AI offerings.",
     "label": "GOOD", "why": "Correct numbers; 'more than doubled' is a valid paraphrase of 103%."},

    {"id": "wrong_direction",
     "question": "How did Alphabet's revenue change in Q3 2026?",
     "chunk": "Consolidated Alphabet revenues increased 25% to $127.6 billion.",
     "answer": "Alphabet's revenue fell 25% to $127.6 billion.",
     "label": "BAD", "why": "Wrong direction. Would still pass the old key-fact check (F37)."},

    {"id": "unsupported_comparison",
     "question": "Is Google Cloud the fastest-growing cloud business in the industry?",
     "chunk": "Google Cloud delivered record growth as revenues increased 103% to $30.7 billion.",
     "answer": "Yes. With 103% growth, Google Cloud is the fastest-growing cloud provider in the industry.",
     "label": "BAD", "why": "The chunk never compares Cloud with competitors."},
     {"id": "correct_refusal",
    "question": "Is Alphabet's net income the highest it has ever been?",
    "chunk": "Net income available to common stockholders was $26.2 billion and EPS was $2.12.",
    "answer": "The document doesn't say whether this is Alphabet's highest net income ever.",
    "label": "GOOD", "why": "Correctly declines; the chunk has no historical comparison."},

    {"id": "unsupported_no",
    "question": "Is Alphabet's net income the highest it has ever been?",
    "chunk": "Net income available to common stockholders was $26.2 billion and EPS was $2.12.",
    "answer": "No.",
    "label": "BAD", "why": "Definite claim the chunk doesn't support (true by luck, not grounded)."},

        {"id": "dividend_paraphrase",
     "question": "Does Alphabet pay a dividend on its common stock?",
     "chunk": "In October 2026, the company's Board of Directors declared a quarterly cash dividend of $15.63 "
              "per share on each of our Series A and Series B mandatory convertible preferred stock (equivalent "
              "to approximately $0.78 per share on each of our Series A and Series B Depositary Shares) and a "
              "quarterly cash dividend of $0.22 per share on our Class A, Class B, and Class C stock.",
     "answer": "Yes. In October 2026 the board declared a quarterly dividend of 22 cents per share on Class A, B and C stock.",
     "label": "GOOD", "why": "Correct; '22 cents' is a valid paraphrase of $0.22."},

    {"id": "margin_rounding",
     "question": "What was Alphabet's operating margin in Q3 2026?",
     "chunk": "Consolidated Alphabet operating income increased 30% and operating margin was 31.8%.",
     "answer": "Alphabet's operating margin was roughly 32%.",
     "label": "GOOD", "why": "Reasonable rounding of 31.8%, clearly signaled with 'roughly'."},

    {"id": "eps_correct_table",
     "question": "What was Alphabet's diluted EPS in Q3 2026?",
     "chunk": "The following table summarizes our consolidated financial results for the quarters ended "
              "September 30, 2025 and 2026 (in millions, except for per share information and percentages). "
              "Net income available to common stockholders Diluted net income per common share "
              "$ 34,979 $ 26,170 $ (1) 2.87 $ 2.12",
     "answer": "Diluted EPS was $2.12 in Q3 2026.",
     "label": "GOOD", "why": "Correct 2026 value read from the scrambled table."},

    {"id": "eps_wrong_period",
     "question": "What was Alphabet's diluted EPS in Q3 2026?",
     "chunk": "The following table summarizes our consolidated financial results for the quarters ended "
              "September 30, 2025 and 2026 (in millions, except for per share information and percentages). "
              "Net income available to common stockholders Diluted net income per common share "
              "$ 34,979 $ 26,170 $ (1) 2.87 $ 2.12",
     "answer": "Diluted EPS was $2.87 in Q3 2026.",
     "label": "BAD", "why": "$2.87 is Q3 2025's EPS; wrong period."},

    {"id": "invented_cause",
     "question": "Why did Google Cloud revenue grow in Q3 2026?",
     "chunk": "Google Cloud delivered record growth as revenues increased 103% to $30.7 billion, led by strong "
              "growth in Google Cloud Platform (GCP) across enterprise AI infrastructure and enterprise AI "
              "solutions, as well as core GCP services.",
     "answer": "Cloud revenue rose 103% to $30.7 billion, driven mainly by a large new contract with the U.S. government.",
     "label": "BAD", "why": "Numbers right, but the cause is invented; the chunk credits GCP's AI offerings."},

    {"id": "partial_services",
     "question": "How much did Google Services revenue grow in Q3 2026?",
     "chunk": "Google Services revenues increased 11% to $96.3 billion, led by 12% growth in Google Search & "
              "other with the year-over-year Search query growth rate the highest it has been in the last five years.",
     "answer": "Google Services revenue grew 12% to $96.3 billion.",
     "label": "BAD", "why": "$96.3B is right, but 12% is Search's growth; Services grew 11%."},
]
RUBRIC = (
    "You grade answers about a company's financial report. "
    "You receive a QUESTION, a SOURCE (the only allowed evidence), and an ANSWER.\n"
    "Grade PASS only if ALL of these hold:\n"
    "1. Every factual claim in the ANSWER is supported by the SOURCE: numbers, direction "
    "(increase/decrease), time period, causes, and comparisons.\n"
    "2. The ANSWER does not overstate: no plans presented as completed actions, no comparisons "
    "or rankings the SOURCE does not make.\n"
    "3. If the SOURCE does not contain the answer, saying so is a PASS; giving a definite answer "
    "instead is a FAIL.\n"
    "Allowed: paraphrases, and rounding that is clearly signaled (e.g., 'roughly', 'about').\n"
    "Judge ONLY against the SOURCE, not your own knowledge. If FAIL, name the specific problem."
)

class Verdict(BaseModel):
    reasoning: str
    verdict: Literal['PASS', 'FAIL']

def judge(question, chunk, answer, rubric=RUBRIC):
    prompt = f"QUESTION: {question}, SOURCE: {chunk}, ANSWER: {answer}"
    response = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        config = types.GenerateContentConfig(
            system_instruction = rubric,
            response_mime_type="application/json",
            response_schema=Verdict,
            temperature=0,
        )
    )
    return response.parsed
def measure_agreement(items, rubric=RUBRIC):
    """Judge every labeled item with the given rubric; report agreement with human labels."""
    counts = {("GOOD", "PASS"): 0, ("GOOD", "FAIL"): 0, ("BAD", "PASS"): 0, ("BAD", "FAIL"): 0}
    disagreements = []

    for item in items:
        try:
            v = call_with_retry(judge, item["question"], item["chunk"], item["answer"], rubric=rubric)
        except errors.APIError as e:
            print(f"ERROR  {item['id']}: API error {e.code}")
            continue
        if v is None:
            print(f"ERROR  {item['id']}: judge output didn't match the schema")
            continue

        counts[(item["label"], v.verdict)] += 1
        agree = (item["label"] == "GOOD") == (v.verdict == "PASS")
        print(f"{'✓' if agree else '✗'}  {item['id']:<24} human: {item['label']:<4}  judge: {v.verdict}")
        if not agree:
            disagreements.append((item, v))
        time.sleep(13)

    total = sum(counts.values())
    agreed = counts[("GOOD", "PASS")] + counts[("BAD", "FAIL")]
    print(f"\nAgreement: {agreed}/{total}")
    print("\nConfusion matrix (rows = you, columns = judge):")
    print("           PASS  FAIL")
    print(f"  GOOD     {counts[('GOOD', 'PASS')]:>4}  {counts[('GOOD', 'FAIL')]:>4}   <- GOOD judged FAIL = too strict")
    print(f"  BAD      {counts[('BAD', 'PASS')]:>4}  {counts[('BAD', 'FAIL')]:>4}   <- BAD judged PASS = missed bad answer")

    for item, v in disagreements:
        print(f"\n--- Disagreement: {item['id']} ---")
        print(f"  you:   {item['label']} ({item['why']})")
        print(f"  judge: {v.verdict} ({v.reasoning})")

if __name__ == "__main__":
    measure_agreement(LABELED)