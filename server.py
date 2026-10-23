from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Butcher AI API")


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok", "service": "Butcher AI"}


@app.post("/chat")
def chat(request: ChatRequest):
    # Imported lazily so the server starts even before the first training run.
    from model.generate import generate

    try:
        reply = generate(request.prompt)
    except RuntimeError as exc:  # no checkpoint yet
        raise HTTPException(status_code=503, detail=str(exc))
    return {"success": True, "reply": reply}

# Run locally only (not exposed to your network):
#   uvicorn server:app --host 127.0.0.1 --port 8000
# Prompts are not logged or stored by this server.
