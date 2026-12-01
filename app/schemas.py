from pydantic import BaseModel, Field
from typing import Literal


PolicyStatus = Literal[
    "supported",
    "partial",
    "abstained",
    "conflict_detected",
    "escalated"
]


class EvidenceItem(BaseModel):
    claim: str
    doc_id: str
    version: str = ""
    published_date: str = ""
    page: int = 1
    quote: str


class PolicySchema(BaseModel):
    answer: str
    status: PolicyStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    escalation_reason: str = ""