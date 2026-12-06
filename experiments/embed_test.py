import math
import time
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
EMBED_MODEL = 'gemini-embedding-2'

pairs = [
    ("Brew & Bloom", "Bloom & Brew"),                          # near-duplicate
    ("The Velvet Bean", "Velvet & Bean"),                      # near-duplicate
    ("Ember & Bean", "Solace Coffee Co."),                     # different names
    ("Revenue rose 12%", "Sales grew by twelve percent"),      # same meaning, different words
    ("Revenue rose 12%", "Revenue fell 12%"),                  # TRAP: similar words, opposite meaning
    ("Revenue rose 12%", "My cat likes to sleep in the sun"),  # unrelated
]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot / (norm_a * norm_b)

texts = [t for pair in pairs for t in pair]
vectors = []
for t in texts:
    result = client.models.embed_content(model=EMBED_MODEL, contents=t)
    time.sleep(5)
    vectors.append(result.embeddings[0].values)

print(f"This vector has {len(vectors[0])} numbers \n")
assert len(vectors) == len(texts), f"expected {len(texts)} vectors, got {len(vectors)}"

for idx, (p1, p2) in enumerate(pairs):
    score = cosine(vectors[2*idx], vectors[2*idx+1])
    print(f"{score:.3f}  '{p1}'  vs  '{p2}'")
