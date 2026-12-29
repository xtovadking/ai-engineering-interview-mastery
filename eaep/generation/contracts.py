from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    tenant_id: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt_version: str
    instructions: str
    input_text: str
    evidence_ids: list[str]
    max_output_tokens: int = Field(gt=0)


class ProviderResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["completed", "refused", "incomplete"]
    text: str = ""
    provider: str | None = None
    model: str | None = None
    response_id: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class SupportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    status: Literal["draft", "needs_review"]
    summary: str = Field(min_length=1, max_length=300)
    reply: str = Field(max_length=1200)
    evidence_ids: list[str] = Field(max_length=10)
    review_reason: str = Field(max_length=300)

    @model_validator(mode="after")
    def check_disposition(self):
        if self.status == "draft":
            if not self.reply or not self.evidence_ids or self.review_reason:
                raise ValueError("Draft requires reply and evidence, with no review reason")
        elif self.reply or not self.review_reason:
            raise ValueError("Needs_review requires a reason and an empty reply")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("Duplicate evidence IDs")
        return self
