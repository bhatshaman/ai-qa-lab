from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

for m in client.models.list():
    if "embed" in m.name:
        print(m.name)
