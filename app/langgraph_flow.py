import os
import time
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from .tools import calculator_tool
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
sdk_client = genai.Client(api_key=GEMINI_API_KEY)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], "The list of messages"]
    weather_context: str
    total_tokens: int

def run_langgraph_agent(user_input):
    start_time = time.time()
    
    # STEP 1: Preliminary Grounding (Stage 1)
    search_tool = types.Tool(google_search=types.GoogleSearch())
    grounding_prompt = f"Current temperature for the city in: '{user_input}'"
    grounding_response = sdk_client.models.generate_content(
        model="gemini-2.0-flash-lite",
        contents=grounding_prompt,
        config=types.GenerateContentConfig(tools=[search_tool])
    )
    
    g_tokens = grounding_response.usage_metadata.total_token_count if grounding_response.usage_metadata else 0
    weather_context = grounding_response.text if grounding_response.text else "No weather info."

    # STEP 2: Graph Setup (Stage 2)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
    tools = [calculator_tool]
    llm_with_tools = llm.bind_tools(tools)
    
    def chatbot(state: AgentState):
        prompt = f"Context from Search: {state['weather_context']}\nUser Input: {state['messages'][-1].content}"
        # Update last message with context or add a system message
        messages = state["messages"][:-1] + [HumanMessage(content=prompt)]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response], "total_tokens": state["total_tokens"] + (response.usage_metadata.get("total_tokens", 0) if hasattr(response, "usage_metadata") else 0)}

    tool_node = ToolNode(tools)

    def should_continue(state: AgentState):
        messages = state['messages']
        last_message = messages[-1]
        if last_message.tool_calls:
            return "tools"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", chatbot)
    workflow.add_node("tools", tool_node)
    
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")
    
    app = workflow.compile()
    
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "weather_context": weather_context,
        "total_tokens": g_tokens
    }
    
    trace = []
    final_output = ""
    total_tokens = g_tokens
    
    for event in app.stream(initial_state):
        for value in event.values():
            trace.append({"node": list(event.keys())[0], "output": str(value)})
            if "messages" in value:
                last_msg = value["messages"][-1]
                if isinstance(last_msg, AIMessage):
                    if not last_msg.tool_calls:
                        final_output = last_msg.content
                    if "total_tokens" in value:
                        total_tokens = value["total_tokens"]

    execution_time = (time.time() - start_time) * 1000
    
    return {
        "answer": final_output,
        "execution_time_ms": execution_time,
        "token_count": total_tokens,
        "cost_usd": (total_tokens / 1_000_000 * 0.2),
        "trace": trace,
        "agent_details": "LangGraph 2-Step Flow (Grounding -> Graph)"
    }

if __name__ == "__main__":
    print(run_langgraph_agent("What's the weather in London and multiply temperature by 3?"))
