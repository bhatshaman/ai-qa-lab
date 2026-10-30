import time
import json
import csv
from datetime import datetime
from typing import Optional
from google import genai
from google.genai import types, errors
from dotenv import load_dotenv
from pydantic import BaseModel


load_dotenv()
client = genai.Client()
MODEL = 'gemini-3.6-flash'

class Earnings(BaseModel):
    company: Optional[str]
    quarter: Optional[str]
    revenue_usd_billions: Optional[float]
    yoy_growth_pct: Optional[float]
    guidance_raised: Optional[bool]

SYSTEM = ("Extract earnings data for the company that is reporting. "
          "Use null for any value the text does not clearly state. Never guess.")

TEST_CASES = [
    {"id": "base", "desc": "clean baseline",
     "text": "Acme Corp reported Q3 revenue of $4.2 billion, up 12% year over year. "
             "Net income was $310 million. The company raised full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": "Q3", "revenue_usd_billions": 4.2,
                  "yoy_growth_pct": 12.0, "guidance_raised": True}},
    {"id": "neg_growth", "desc": "negative growth",
     "text": "Acme Corp reported Q3 revenue of $4.2 billion, down 12% year over year. "
             "Net income was $310 million. The company raised full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": "Q3", "revenue_usd_billions": 4.2,
                  "yoy_growth_pct": -12.0, "guidance_raised": True}},
    {"id": "quarter_conflict", "desc": "growth stated for a different quarter",
     "text": "Acme Corp reported Q4 revenue of $4.2 billion. Q3 revenue was up 12% year over year. "
             "Net income was $310 million. The company raised full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": "Q4", "revenue_usd_billions": 4.2,
                  "yoy_growth_pct": None, "guidance_raised": True}},
    {"id": "other_company", "desc": "guidance raised by a different company",
     "text": "Acme Corp reported Q3 revenue of $4.2 billion, up 12% year over year. "
             "Net income was $310 million. Meanwhile, rival Disney raised its full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": "Q3", "revenue_usd_billions": 4.2,
                  "yoy_growth_pct": 12.0, "guidance_raised": None}},
    {"id": "garbage_value", "desc": "nonsense revenue unit",
     "text": "Acme Corp reported Q3 revenue of $4.2 gazillion, up 12% year over year. "
             "Net income was $310 million. The company raised full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": "Q3", "revenue_usd_billions": None,
                  "yoy_growth_pct": 12.0, "guidance_raised": True}},
    {"id": "missing_quarter", "desc": "no quarter mentioned",
     "text": "Acme Corp reported revenue of $4.2 billion, up 12% year over year. "
             "Net income was $310 million. The company raised full-year guidance.",
     "expected": {"company": "Acme Corp", "quarter": None, "revenue_usd_billions": 4.2,
                  "yoy_growth_pct": 12.0, "guidance_raised": True}},
]

total = passed = 0

with open('result.csv', "a", newline="") as f:
    writer = csv.writer(f)
    if f.tell() == 0:
        writer.writerow(["timestamp", "case_id", "desc", "model_served",
                         "field", "expected", "actual", "status"])
    for case in TEST_CASES:
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=case["text"],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM,
                    response_mime_type="application/json",
                    response_schema=Earnings,
                ),
            )
        except errors.APIError as e:
            print(f"\n--- {case['id']}: API ERROR ({e.code}) ---")
            writer.writerow([datetime.now().isoformat(timespec="seconds"), case["id"],
                             case["desc"], "", "", "", "", f"ERROR {e.code}"])
            continue
        data = response.parsed
        print(f"\n--- {case['id']}: {case['desc']} ---")
        if data is None:
            print(f"Model failed {response.text}")
            continue
        for key, val in case['expected'].items():
            observed = getattr(data, key)
            status = "PASS" if observed == val else "FAIL"
            total += 1
            if status == "PASS":
                passed += 1
            print(f"{status}  {key}: expected={val!r} actual={observed!r}")
            writer.writerow([datetime.now().isoformat(timespec="seconds"), case["id"],
                             case["desc"], response.model_version, key,
                             val, observed, status])
        time.sleep(60)
print(f"\nTOTAL: {passed}/{total} fields passed")
        