import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

try:
    calc_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="multiply",
                description="Multiply two numbers",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "a": types.Schema(type="NUMBER"),
                        "b": types.Schema(type="NUMBER")
                    },
                    required=["a", "b"]
                )
            )
        ]
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents="What is 123 * 456?",
        config=types.GenerateContentConfig(
            tools=[calc_tool]
        )
    )
    print("Success!")
    print(response.candidates[0].content.parts[0].function_call)
except Exception as e:
    print(f"Error: {e}")
