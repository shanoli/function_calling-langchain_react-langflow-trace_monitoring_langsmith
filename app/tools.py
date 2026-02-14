import os
import json
import requests
from typing import Annotated
from dotenv import load_dotenv

load_dotenv()

SERPER_API_KEY = os.getenv("SERPER_API_KEY")

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid python expression like '25 * 18'."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# List of tools for LangChain/LangGraph
from langchain_core.tools import tool

@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid python expression like '25 * 18'."""
    return calculator(expression)
