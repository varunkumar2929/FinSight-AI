from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator

class AskRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question: str = Field(min_length=1, max_length=1500)
    @field_validator('question')
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError('Question cannot be blank')
        return value.strip()

class Citation(BaseModel):
    source: str
    page: int
    quote: str
    publication_date: str | None = None
    document_status: str | None = None
    withdrawal_marker_seen: bool | None = None

class Answer(BaseModel):
    status: Literal['answered', 'abstained']
    answer: str
    citations: dict[str, Citation] = Field(default_factory=dict)

class Claim(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    claim: str = Field(min_length=1, max_length=1500)
    source_id: str = Field(pattern=r'^S[1-9][0-9]*$')
    quote: str = Field(min_length=1, max_length=1500)

class Generated(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    status: Literal['answered', 'insufficient_evidence']
    claims: list[Claim] = Field(max_length=6)
