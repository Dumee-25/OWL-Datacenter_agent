from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Optional

from api.gemini_chatbot import GeminiChatbot
from api.limiter import limiter

router = APIRouter()

_chatbot: Optional[GeminiChatbot] = None


def init(chatbot: GeminiChatbot):
    global _chatbot
    _chatbot = chatbot


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    sources: list = []


from fastapi.responses import StreamingResponse
import json

@router.post("/", response_model=ChatResponse)
@limiter.limit("10/minute")
async def chat(request: Request, chat_req: ChatRequest):
    """Send a message to the Gemini + RAG chatbot and get a response."""
    if _chatbot is None:
        return ChatResponse(
            response="Chatbot not initialized. Check GEMINI_API_KEY.",
            sources=[],
        )

    result = await _chatbot.chat(chat_req.message)
    return ChatResponse(**result)


@router.post("/stream")
@limiter.limit("10/minute")
async def chat_stream(request: Request, chat_req: ChatRequest):
    """Send a message to the Gemini + RAG chatbot and stream the response."""
    if _chatbot is None:
        async def err_generator():
            yield f"data: {json.dumps({'token': 'Chatbot not initialized. Check GEMINI_API_KEY.', 'done': True, 'sources': []})}\n\n"
        return StreamingResponse(err_generator(), media_type="text/event-stream")

    async def event_generator():
        try:
            async for chunk in _chatbot.chat_stream(chat_req.message):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'token': f'Error streaming: {str(e)}', 'done': True, 'sources': []})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/clear")
async def clear_chat():
    """Clear conversational memory."""
    if _chatbot is not None:
        _chatbot.clear_history()
    return {"status": "success"}
