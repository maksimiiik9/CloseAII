
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

app = FastAPI(title="CloseAI")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[dict] = Field(default_factory=list)

@app.get("/health")
async def health():
    return {
        "status": "online",
        "app": "CloseAI"
    }

@app.get("/")
async def home():
    return FileResponse("static/index.html")

@app.post("/chat")
async def chat(data: ChatRequest):

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="API key is not configured"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Ты CloseAI — умный и дружелюбный "
                "искусственный интеллект. "
                "Отвечай на языке пользователя."
            )
        }
    ]

    for item in data.history[-16:]:
        if item.get("role") in ("user", "assistant"):
            messages.append({
                "role": item["role"],
                "content": str(item.get("content", ""))[:12000]
            })

    messages.append({
        "role": "user",
        "content": data.message
    })

    try:
        client = AsyncOpenAI(api_key=api_key)

        response = await client.responses.create(
            model=os.getenv(
                "OPENAI_MODEL",
                "gpt-4.1-mini"
            ),
            input=messages
        )

        return {
            "answer": response.output_text
        }

    except Exception as error:
        print("OpenAI error:", error)

        raise HTTPException(
            status_code=502,
            detail="Ошибка подключения к OpenAI"
        )
