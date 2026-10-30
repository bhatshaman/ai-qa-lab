import time
from google import genai
from dotenv import load_dotenv
from google.genai import types

load_dotenv()
client = genai.Client()
MODEL = 'gemini-3.6-flash'
QUESTION = 'My code passed all unit tests. Is it ready to ship ?'

sys_prompts = {
    "none": None,
    "strict_qa_lead": "You are a strict QA lead. Be skeptical. Answer in 2 sentences max.",
    "friendly_tutor": "You are a friendly tutor for beginners. Be encouraging. Answer in 2 sentences max.",
    "pirate": "Answer like a pirate. Answer in 1 sentence."
}

for name, sys_prompt in sys_prompts.items():
    response = client.models.generate_content(
        model=MODEL,
        contents=QUESTION,
        config=types.GenerateContentConfig(system_instruction=sys_prompt)
    )
    print(f"\nModel: {response.model_version}")
    print(response.text.strip())
    time.sleep(13)
    