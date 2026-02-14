import os
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.agents import initialize_agent, AgentType
from .tools import calculator_tool
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

def run_langchain_agent(user_input):
    start_time = time.time()
    total_tokens = 0
    
    # STEP 1: Grounding for weather
    search_tool = types.Tool(google_search=types.GoogleSearch())
    grounding_prompt = f"Find the current temperature for the location in this query: '{user_input}'. Just state the temperature and city."
    grounding_response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=grounding_prompt,
        config=types.GenerateContentConfig(tools=[search_tool])
    )
    
    if grounding_response.usage_metadata:
        total_tokens += grounding_response.usage_metadata.total_token_count
        
    weather_context = grounding_response.text if grounding_response.text else "No weather info."

    # STEP 2: LangChain reasoning
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
    tools = [calculator_tool]
    
    agent_executor = initialize_agent(
        tools=tools, 
        llm=llm, 
        agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION, 
        verbose=True, 
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )
    
    enriched_input = f"User Query: {user_input}\nContext: {weather_context}\nUse your tools to answer the user query based on the context."
    response = agent_executor.invoke({"input": enriched_input})
    
    # Try to extract LC tokens (often in response metadata)
    # In some versions it might not be there easily, but we'll try
    
    execution_time = (time.time() - start_time) * 1000
    
    return {
        "answer": response["output"],
        "execution_time_ms": execution_time,
        "token_count": total_tokens, # We'll at least report the grounding tokens
        "cost_usd": (total_tokens / 1_000_000 * 0.2),
        "trace": [{"event": "langchain_execution", "steps": [str(s) for s in response.get("intermediate_steps", [])]}],
        "agent_details": "LangChain 2-Step Agent (Grounding -> Structured LC)"
    }

if __name__ == "__main__":
    question = "What is 25 * 18 and what is the weather in London?"
    result = run_langchain_agent(question)
    print(result)
