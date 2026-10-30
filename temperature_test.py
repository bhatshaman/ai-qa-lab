import time
from google import genai
from dotenv import load_dotenv
from google.genai import types

load_dotenv()
client = genai.Client()
MODEL = "gemini-3.5-flash"
PROMPT = "Suggest a name for a coffee shop. Reply with the name only."

for temp in [0.0, 1.5]:
    print(f"\n--TEMPERATURE {temp} --")
    for i in range(5):
        response = client.models.generate_content(
            model = MODEL,
            contents=PROMPT,
            config=types.GenerateContentConfig(temperature=temp)
        )
        print(f"run {i+1}: [{response.model_version}]: {response.text.strip()}")
        time.sleep(13)
