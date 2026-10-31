import time
import json
from google import genai
from dotenv import load_dotenv
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client()
MODEL = 'gemini-3.6-flash'

TEXT = ("Acme Corp reported Q3 revenue of $4.2 billion, up 12% year over year. "
        "Net income was $310 million. The company raised full-year guidance.")

class Earnings(BaseModel):
    company: str
    quarter: str
    revenue_usd_billions: float
    yoy_growth_pct: float
    guidance_raised: bool

EXPECTED = {
    "company": "Acme Corp",
    "quarter": "Q3",
    "revenue_usd_billions": 4.2,
    "yoy_growth_pct": 12.0,
    "guidance_raised": True
}

# MODE A
prompt_a = (f"Extract the company name, the quarter, the revenue the growth in percentage and if guidance was raised or not in a JSON format from {TEXT}")
response = client.models.generate_content(
    contents = prompt_a,
    model = MODEL
)
print("\n MODE A")
print(response.text)
try:
    json.loads(response.text)
    print("Mode A: valid JSON ✅")
except json.JSONDecodeError:
    print("Mode A: NOT valid JSON ❌")

time.sleep(60)

response = client.models.generate_content(
    contents=(f"Extract earnings data from {TEXT}"),
    model=MODEL,
    config=types.GenerateContentConfig(
        response_mime_type='application/json',
        response_schema=Earnings
    )
)
print(f"\nMODE B")
print(response.text)

data = response.parsed
for key, val in EXPECTED.items():
    observed = getattr(data, key)
    if observed == val:
        status = "PASS"
    else:
        status = 'FAIL'
    print(f"Field {key}: Status: {status}, Observed: {observed}, Expected: {val}")