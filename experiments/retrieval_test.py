import time
import math
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
EMBED_MODEL = 'gemini-embedding-2'
topK = 3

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

# Golden retrieval set: each question + the chunk(s) that contain its answer
QUESTIONS = [
    {"q": "What was Acme's revenue this quarter?",           "expected": ["c1"]},
    {"q": "Did the company update its guidance for the year?", "expected": ["c6"]},
    {"q": "How is the cloud business performing?",          "expected": ["c2"]},
    {"q": "What could hurt results going forward?",         "expected": ["c7"]},
    {"q": "Is Acme returning cash to shareholders?",        "expected": ["c8"]},
    {"q": "How profitable was the quarter?",                "expected": ["c4", "c5"]},
    {"q": "Which segment shrank?",                          "expected": ["c3"]},
]

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot/ (norm_a * norm_b)

def embed(text):
    result = client.models.embed_content(contents=text, model=EMBED_MODEL)
    time.sleep(5)
    return result.embeddings[0].values

chunk_vectors = {cid: (embed(text)) for cid, text in CHUNKS.items()}

hits_top1 = 0
hits_topk = 0
for item in QUESTIONS:
    q_vec = embed(item['q'])
    scores = sorted([(cosine(q_vec, chunk_vector), cid) for cid, chunk_vector in chunk_vectors.items()],
                      reverse=True)
    top_ids = [cid for _, cid in scores[:topK]]
    if top_ids[0] in item['expected']:
        hits_top1 += 1
    if any(cid in item['expected'] for cid in top_ids):
        hits_topk += 1
    print(f"\nQ: {item['q']}  (expected {item['expected']})")
    for score, cid in scores[:topK]:
        mark = "✅" if cid in item["expected"] else "  "
        print(f"  {mark} {score:.3f}  {cid}: {CHUNKS[cid][:60]}...")
        
n = len(QUESTIONS)
print(f"\nHit@1: {hits_top1}/{n}   Hit@{topK}: {hits_topk}/{n}")