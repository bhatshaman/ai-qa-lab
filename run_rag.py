import time
import math
from rag_utils import embed, build_index, cosine, CHUNKS, retrieve_topK
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
client = genai.Client()
MODEL = 'gemini-3.6-flash'

SYSTEM_PROMPT = (
    "You answer questions about a company's earnings report. "
    "Use ONLY the chunks provided. Do not use outside knowledge. "
    "Cite the IDs of the chunks you used. "
    "If the chunks do not contain the answer, set found to false, "
    "answer 'Not found in the provided documents', and cite nothing.")

class RagSchema(BaseModel):
    answer: str
    cited_chunks: list[str]
    found:bool

def build_prompt(question, chunk_ids, chunks=CHUNKS):
    chunk_text = "\n".join(f"[{cid}] {chunks[cid]}" for cid in chunk_ids)
    return f"Chunks:\n{chunk_text}\n\nQuestion: {question}"

def answer_question(question, chunk_ids, chunks=CHUNKS):
    response = client.models.generate_content(
        contents = build_prompt(question, chunk_ids, chunks),
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RagSchema
        )
    )
    return response.parsed

if __name__ == '__main__':
    index = build_index()
    question = 'Is Acme returning cash to shareholders?'
    top = retrieve_topK(question, index)
    chunk_ids = [cid for _, cid in top]
    print("Retrieved:", chunk_ids)
    print("\nPrompt sent:\n" + build_prompt(question, chunk_ids))
    print("\nAnswer:", answer_question(question, chunk_ids))

