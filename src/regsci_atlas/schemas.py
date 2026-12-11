"""Pydantic v2 models for every record type that crosses a module boundary.

Raw-source models (``RegGovComment``, ``FederalRegisterDocument``,
``OpenAlexWork``) validate the subset of the upstream API payloads the
pipeline consumes; ``extra="allow"`` keeps the rest.  Processed models
(``DocketCommentRecord``, ``ExcerptRecord``, ``WorkshopLagRecord``,
``ConformalPredictionResult``) are the analysis-ready contracts.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

StanceLabel = Literal["Support", "Conditional_Revision", "Concern_Opposition"]
STANCES: tuple[str, ...] = ("Support", "Conditional_Revision", "Concern_Opposition")

# Spec sectors plus the categories real Regulations.gov submitters require.
SectorType = Literal["Industry_Trade", "Academia", "NGO_Patient", "CRO_Vendor", "Government",
                     "Health_System", "Professional_Society", "Individual", "Other"]
SECTORS: tuple[str, ...] = ("Industry_Trade", "Academia", "NGO_Patient", "CRO_Vendor", "Government",
                            "Health_System", "Professional_Society", "Individual", "Other")

BarrierType = Literal["COU_Credibility", "Lifecycle_Model_Drift", "Data_Governance",
                      "NAMs_IVIVE_Validation", "Cross_Agency_Harmonization", "Transparency_Explainability",
                      "Resource_Burden"]
BARRIERS: tuple[str, ...] = ("COU_Credibility", "Lifecycle_Model_Drift", "Data_Governance",
                             "NAMs_IVIVE_Validation", "Cross_Agency_Harmonization",
                             "Transparency_Explainability", "Resource_Burden")

TrackType = Literal["AI_ML", "NAMs"]
DOCKET_PATTERN = r"^FDA-\d{4}-[A-Z]-\d{4}$"


# ------------------------------ raw sources -------------------------------- #
class RegGovCommentAttributes(BaseModel):
    model_config = ConfigDict(extra="allow")
    docketId: str = Field(pattern=DOCKET_PATTERN)
    postedDate: str
    comment: str | None = None
    organization: str | None = None
    category: str | None = None
    title: str | None = None


class RegGovComment(BaseModel):
    """``GET /v4/comments/{id}`` -> ``data`` object."""
    model_config = ConfigDict(extra="allow")
    id: str
    type: Literal["comments"]
    attributes: RegGovCommentAttributes


class FederalRegisterDocument(BaseModel):
    model_config = ConfigDict(extra="allow")
    document_number: str
    title: str
    publication_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    type: str
    abstract: str | None = None
    docket_ids: list[str] = Field(default_factory=list)
    html_url: str | None = None


class OpenAlexAuthorship(BaseModel):
    model_config = ConfigDict(extra="allow")
    institutions: list[dict] = Field(default_factory=list)


class OpenAlexWork(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(pattern=r"^https://openalex\.org/W\d+$")
    title: str | None = None
    publication_year: int = Field(ge=1900, le=2100)
    authorships: list[OpenAlexAuthorship] = Field(default_factory=list)


# ------------------------------ processed ---------------------------------- #
class DocketCommentRecord(BaseModel):
    """One stance-annotated docket excerpt (gold or silver)."""
    model_config = ConfigDict(extra="allow")
    comment_id: str
    docket_id: str = Field(pattern=DOCKET_PATTERN)
    sector: SectorType
    organization: str
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}")
    excerpt: str = Field(min_length=10)
    gold_stance: StanceLabel | None = None
    barriers: list[str] = Field(default_factory=list)

    @field_validator("barriers")
    @classmethod
    def _known_barriers(cls, v: list[str]) -> list[str]:
        bad = [b for b in v if b not in BARRIERS]
        if bad:
            raise ValueError(f"unknown barrier codes: {bad}")
        return v


class ExcerptRecord(DocketCommentRecord):
    excerpt_id: str
    silver_stance: StanceLabel | None = None
    in_annotation_sample: bool = False
    synthetic: bool = False


class WorkshopLagRecord(BaseModel):
    workshop_doc: str
    workshop_date: str
    track: TrackType
    title: str
    guidance_doc: str | None = None
    guidance_date: str | None = None
    duration_months: float = Field(ge=0)
    event: bool


class ConformalPredictionResult(BaseModel):
    comment_id: str
    alpha: float = Field(gt=0, lt=1)
    prediction_set: list[StanceLabel]
    covered: bool | None = None
