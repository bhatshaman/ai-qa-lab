import time
import math
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
MODEL = 'gemini-3.6-flash'

QUESTION = ("Alphabet's Q3 2025 revenue was $102,346 million and Q3 2026 revenue "
            "was $127,577 million. What was the revenue growth?")

def growth_pct(old:float, new:float) -> float:
    """Calculate the percentage growth from an old value to a new value.

    Args:
        old: The earlier value (e.g., last year's revenue).
        new: The later value (e.g., this year's revenue).
    """
    return (new - old) / old * 100

TOOLS = {"growth_pct": growth_pct}
CONFIG = types.GenerateContentConfig(
    tools=[growth_pct],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)
if __name__ == '__main__':
    # --- Call 1: question + tools ---
    contents = [types.Content(role="user", parts=[types.Part(text=QUESTION)])]
    response = client.models.generate_content(model=MODEL, contents=contents, config=CONFIG)

    if not response.function_calls:
        print("Model answered directly:", response.text)
    else:
        call = response.function_calls[0]
        print(f"1) Model asks: {call.name}({call.args})")

        # --- Run the tool on YOUR machine ---
        result = TOOLS[call.name](**call.args)
        print(f"2) Your code ran it → {result:.2f}")

        # --- Call 2: whole conversation + tool result ---
        contents.append(response.candidates[0].content)  # the model's tool request
        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=call.name, response={"result": result})],
        ))
        final = client.models.generate_content(model=MODEL, contents=contents, config=CONFIG)
        print(f"3) Final answer: {final.text}")