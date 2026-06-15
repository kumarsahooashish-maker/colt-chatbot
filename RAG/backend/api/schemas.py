from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str
    query: str = Field(..., min_length=1, max_length=4000)


class SessionCreate(BaseModel):
    title: str = "New Chat"


class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    role: str   # "human" | "ai"
    content: str


class IngestRequest(BaseModel):
    source_path: str = Field(..., description="Absolute path to a file or directory")


class IngestResponse(BaseModel):
    chunks_added: int
    message: str


class SessionRename(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class HealthResponse(BaseModel):
    status: str
    docs_indexed: int
    memory_turns: int
