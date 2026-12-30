from typing import Literal
from pydantic import BaseModel, Field


class VerifyOutput(BaseModel):
    success: bool
    confidence: Literal["high", "medium", "low"]
    assessment: str = Field(description="One-sentence summary of what was/wasn't achieved")
    failure_reason: str = Field(
        default="",
        description="If failed: root cause and what different approach to try",
    )
