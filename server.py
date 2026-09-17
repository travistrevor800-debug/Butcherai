from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Butcher AI API")

class ChatRequest(BaseModel):
    prompt: str

@app.get("/health")
def health():
    return {"status": "ok", "service": "Butcher AI"}

@app.post("/chat")
def chat(request: ChatRequest):
    return {
        "success": False,
        "message": "Model inference will be enabled after the first trained checkpoint is validated.",
        "prompt": request.prompt,
    }
