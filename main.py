"""
main.py
FastAPI service exposing:
  GET  /health  – readiness probe
  POST /chat    – stateless conversational SHL recommender

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Pydantic Models ────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)

    @field_validator("messages")
    @classmethod
    def validate_turn_cap(cls, v):
        # Evaluator cap: 8 turns total (user + assistant)
        if len(v) > 8:
            raise ValueError("Conversation exceeds maximum 8 turns")
        # Must start with a user message
        if v[0].role != "user":
            raise ValueError("First message must be from 'user'")
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# ── Lifespan: warm up the catalog index on startup ────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the FAISS index and model at startup to avoid cold-start on first request."""
    logger.info("Warming up catalog index…")
    try:
        from catalog import get_catalog
        cat = get_catalog()
        logger.info(f"Catalog ready: {len(cat.all_items())} items indexed")
    except Exception as e:
        logger.error(f"Catalog warm-up failed: {e}")
        # Don't crash — first request will trigger lazy init
    yield
    logger.info("Shutting down")


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for SHL Individual Test Solutions",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Readiness probe. Returns 200 OK when the service is ready."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Stateless chat endpoint.
    Accepts the full conversation history and returns the next agent reply
    plus an optional structured shortlist of SHL assessments.
    """
    from agent import chat

    # Convert Pydantic models to plain dicts for the agent
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    logger.info(f"POST /chat | turns={len(messages)} | last_user={messages[-1]['content'][:60]!r}")

    try:
        result = chat(messages)
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal agent error. Please try again.")

    # Ensure schema compliance
    response = ChatResponse(
        reply=result.get("reply", ""),
        recommendations=[
            Recommendation(
                name=r["name"],
                url=r["url"],
                test_type=r.get("test_type", "?"),
            )
            for r in result.get("recommendations", [])
        ],
        end_of_conversation=result.get("end_of_conversation", False),
    )

    logger.info(
        f"Response | recs={len(response.recommendations)} | eoc={response.end_of_conversation}"
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred."},
    )
