
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal


PolicyStatus = Literal[
    "supported",
    "partial",
    "abstained",
    "conflict_detected",
    "escalated"
]


class SamplePolicyResponse(BaseModel):
    answer: str
    status: Literal["supported", "abstained"]
    cited_doc_ids: list[str]


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    doc_id: str
    version: str = ""
    published_date: str = ""
    page: int = Field(default=1, ge=1)
    quote: str


class PolicySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    status: PolicyStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    escalation_reason: str = ""
