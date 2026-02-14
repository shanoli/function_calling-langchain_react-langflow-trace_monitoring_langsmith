import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def multiply(a: float, b: float) -> float:
    """Multiply two numbers.
    
    Args:
        a: First number.
        b: Second number.
    """
    return a * b

try:
    # Grounding tool
    search_tool = types.Tool(google_search=types.GoogleSearch())

    response = client.models.generate_content(
        model="gemini-2.0-flash-lite",
        contents="What is 123 * 456 and what is the weather in London?",
        config=types.GenerateContentConfig(
            tools=[multiply, search_tool]
        )
    )
    print("Success!")
    print(f"Text Answer: {response.text}")
    print(f"Parts: {response.candidates[0].content.parts}")
except Exception as e:
    print(f"Error: {e}")
