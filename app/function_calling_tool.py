import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from .tools import calculator

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

def run_function_calling_agent(user_input):
    start_time = time.time()
    
    # Tools definition
    calc_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="calculator",
                description="Evaluate a mathematical expression",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={
                        "expression": types.Schema(
                            type="STRING",
                            description="Mathematical expression like 25*18"
                        )
                    },
                    required=["expression"]
                )
            )
        ]
    )
    
    search_tool = types.Tool(google_search=types.GoogleSearch())

    trace = []
    total_tokens = 0
    
    # STEP 1: Grounding for weather
    grounding_prompt = f"What is the current temperature in the city mentioned in this query: '{user_input}'? Provide a clear answer with the city name and temperature."
    grounding_response = client.models.generate_content(
        model="gemini-2.0-flash-lite",
        contents=grounding_prompt,
        config=types.GenerateContentConfig(
            tools=[search_tool],
        )
    )
    
    if grounding_response.usage_metadata:
        total_tokens += grounding_response.usage_metadata.total_token_count
    
    weather_info = grounding_response.text if grounding_response.text else "Weather information not found."
    trace.append({"step": "grounding_result", "info": weather_info})

    # STEP 2: Use weather info + user input for math
    prompt = (
        f"Context: {weather_info}\n"
        f"User Query: {user_input}\n\n"
        "Instruction: Use the context above to answer the query. If the query asks for a calculation "
        "based on the weather data (like multiplying the temperature), use the 'calculator' tool. "
        "Just say the final answer clearly."
    )
    
    final_messages = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    while True:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=final_messages,
            config=types.GenerateContentConfig(
                tools=[calc_tool],
            )
        )
        
        if response.usage_metadata:
            total_tokens += response.usage_metadata.total_token_count

        candidate = response.candidates[0]
        content = candidate.content
        trace.append({"role": "assistant", "content": str(content)})

        tool_calls = [p.function_call for p in content.parts if p.function_call]
        
        if tool_calls:
            final_messages.append(content)
            tool_responses = []
            
            for call in tool_calls:
                function_name = call.name
                args = call.args
                trace.append({"event": "tool_call", "name": function_name, "args": args})

                if function_name == "calculator":
                    result = calculator(args["expression"])
                else:
                    result = f"Unknown: {function_name}"
                
                trace.append({"event": "tool_result", "result": result})
                tool_responses.append(types.Part.from_function_response(
                    name=function_name,
                    response={"result": result}
                ))
            
            final_messages.append(types.Content(role="tool", parts=tool_responses))
        else:
            execution_time = (time.time() - start_time) * 1000
            
            return {
                "answer": content.parts[0].text if content.parts else "See trace",
                "execution_time_ms": execution_time,
                "token_count": total_tokens,
                "cost_usd": (total_tokens / 1_000_000 * 0.2),
                "trace": trace,
                "agent_details": "Gemini 2-Step Agent (Grounding -> Math)"
            }

if __name__ == "__main__":
    question = "What is the weather in Tokyo and multiply temperature by 2?"
    result = run_function_calling_agent(question)
    print(f"Final Answer: {result['answer']}")
