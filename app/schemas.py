from pydantic import BaseModel, Field, ConfigDict, model_validator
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

    claim: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)

    # At least one of version or publication date is required.
    version: str = ""
    published_date: str = ""

    # A real PDF page number must be provided.
    page: int = Field(ge=1)

    # Supporting quotation cannot be empty.
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_document_reference(self):
        if not self.version.strip() and not self.published_date.strip():
            raise ValueError(
                "Evidence must include a document version "
                "or publication date."
            )

        return self


class PolicySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    status: PolicyStatus

    evidence: list[EvidenceItem] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    requires_human_review: bool = False
    escalation_reason: str = ""

    @model_validator(mode="after")
    def check_response_consistency(self):

        # Supported and partial answers need evidence.
        if self.status in ("supported", "partial") and not self.evidence:
            raise ValueError(
                "Supported and partial answers must include evidence."
            )

        # Conflicts and escalations require human review.
        if self.status in ("conflict_detected", "escalated"):
            self.requires_human_review = True

        # Human review must always have a reason.
        if self.requires_human_review and not self.escalation_reason.strip():
            raise ValueError(
                "An escalation reason is required when "
                "human review is requested."
            )

        return self
