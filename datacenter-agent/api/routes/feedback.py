"""
Feedback API routes — handle operators thumbs up/down ratings for chatbot responses.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from typing import List

router = APIRouter()

# Set by main.py at startup
_event_store = None


def init(event_store):
    global _event_store
    _event_store = event_store


class FeedbackRequest(BaseModel):
    message: str
    response: str
    sources: List[str] = []
    rating: int  # 1 or -1


@router.post("/")
async def store_user_feedback(request: FeedbackRequest):
    if _event_store is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Event store not initialized"
        )

    if request.rating not in [1, -1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Rating must be 1 (thumbs up) or -1 (thumbs down)"
        )

    success = await _event_store.store_feedback(
        message=request.message,
        response=request.response,
        sources=request.sources,
        rating=request.rating
    )

    if not success:
        return {"success": False, "detail": "Database write error"}

    return {"success": True}
