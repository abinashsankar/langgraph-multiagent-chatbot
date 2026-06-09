"""
Pydantic models for API request/response validation.
FastAPI uses these to auto-generate OpenAPI docs and validate payloads.
"""
from pydantic import BaseModel


class ChatRequest(BaseModel):
    """Incoming chat message from the user."""
    message: str
    # thread_id tracks conversation state across messages (LangGraph checkpointer)
    # If None, a new conversation thread is created
    thread_id: str | None = None


class ChatResponse(BaseModel):
    """Response sent back to the user."""
    response: str
    thread_id: str
    # Shows which agent handled the request (for UI badge display)
    agent_name: str
