import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from app.function_calling_tool import run_function_calling_agent
from app.langchain_flow import run_langchain_agent
from app.langgraph_flow import run_langgraph_agent

app = FastAPI(title="Smart Weather + Math Assistant")

# Serve static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

class QueryRequest(BaseModel):
    query: str

@app.get("/")
async def read_index():
    return FileResponse("static/index.html")

@app.post("/api/flow/function_calling")
async def function_calling_flow(request: QueryRequest):
    try:
        return run_function_calling_agent(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/flow/langchain")
async def langchain_flow(request: QueryRequest):
    try:
        return run_langchain_agent(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/flow/langgraph")
async def langgraph_flow(request: QueryRequest):
    try:
        return run_langgraph_agent(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
