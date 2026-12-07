"""Request/response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    description: str = Field(
        ...,
        min_length=20,
        max_length=5_000,
        description="A book description or plot summary to analyse.",
        examples=[
            "A young woman discovers an ancient magical world beneath her city and must "
            "choose between the family she knows and the magic she was born into."
        ],
    )
    limit: int = Field(5, ge=1, le=10)


class HealthResponse(BaseModel):
    status: str
    books: int
    encoder_loaded: bool
