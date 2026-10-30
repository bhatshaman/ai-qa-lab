from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
MODEL = "gemini-3.5-flash"

response = client.models.generate_content(
    model = MODEL,
    contents = "Explain what a regression test is in one sentence"
)
print(response.text)