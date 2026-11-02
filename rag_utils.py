import time
import math
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
EMBED_MODEL = 'gemini-embedding-2'

CHUNKS = {
    "c1": "Acme Corp reported third-quarter revenue of $4.2 billion, up 12% from $3.75 billion in the same quarter last year.",
    "c2": "The Cloud segment grew 31% year over year to $1.6 billion, driven by new enterprise contracts.",
    "c3": "The Devices segment declined 4% to $2.1 billion as consumer demand for laptops remained weak.",
    "c4": "Gross margin expanded to 58.3%, up from 55.1% a year ago, reflecting a higher mix of cloud revenue.",
    "c5": "Net income was $310 million, or $1.24 per diluted share.",
    "c6": "Management raised its full-year revenue forecast to a range of $16.5 to $16.8 billion.",
    "c7": "The company cited supply chain constraints and foreign exchange headwinds as key risks for the coming quarters.",
    "c8": "The board authorized a new $2 billion share repurchase program."
}

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot/ (norm_a * norm_b)

def embed(text):
    result = client.models.embed_content(contents=text, model=EMBED_MODEL)
    time.sleep(1)
    return result.embeddings[0].values

def build_index(chunks=CHUNKS):
    return {cid: embed(text) for cid, text in chunks.items()}

def retrieve_topK(question, index, k=3):
    """Return the top-k (score, chunk_id) pairs for a question."""
    q_vec = embed(question)
    scores = sorted(
        [(cosine(q_vec, vec), cid) for cid, vec in index.items()],
        reverse=True,
    )
    return scores[:k]

if __name__ == "__main__":
    index = build_index()
    for score, cid in retrieve_topK("Which segment shrank?", index):
        print(f"{score:.3f}  {cid}")