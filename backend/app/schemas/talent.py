"""Candidate and Job Pydantic v2 schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

from backend.app.schemas.common import reject_explicit_nulls

Certification = Annotated[str, Field(max_length=300)]


class ExperienceIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    company: str = Field(default="", max_length=200)
    start_date: str | None = Field(default=None, max_length=32)
    end_date: str | None = Field(default=None, max_length=32)
    duration_months: int = Field(default=0, ge=0, le=600)
    description: str = Field(default="", max_length=4000)


class ExperienceOut(ExperienceIn):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID


class EducationIn(BaseModel):
    institution: str = Field(..., min_length=1, max_length=200)
    degree: str = Field(..., min_length=1, max_length=120)
    field_of_study: str = Field(default="", max_length=160)
    graduation_year: int | None = Field(default=None, ge=1950, le=2040)


class EducationOut(EducationIn):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID


class CandidateSkillIn(BaseModel):
    raw_name: str = Field(..., min_length=1, max_length=2000)
    proficiency: str = Field(default="intermediate", pattern="^(beginner|intermediate|advanced|expert)$")
    years_experience: float = Field(default=1.0, ge=0.0, le=50.0)


class CandidateSkillOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    raw_name: str
    normalized_name: str
    taxonomy_id: str | None
    proficiency: str
    years_experience: float


class CandidateCreate(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=200)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=160)
    headline: str | None = Field(default=None, max_length=250)
    current_role: str | None = Field(default=None, max_length=160)
    years_experience: float = Field(default=0.0, ge=0.0, le=60.0)
    summary: str = Field(default="", max_length=6000)
    certifications: list[Certification] = Field(default_factory=list, max_length=30)
    skills: list[CandidateSkillIn] = Field(default_factory=list, max_length=100)
    experiences: list[ExperienceIn] = Field(default_factory=list, max_length=30)
    education: list[EducationIn] = Field(default_factory=list, max_length=10)
    data_origin: str = Field(default="user", pattern="^(user|synthetic|imported)$")


class CandidateUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=200)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=160)
    headline: str | None = Field(default=None, max_length=250)
    current_role: str | None = Field(default=None, max_length=160)
    years_experience: float | None = Field(default=None, ge=0.0, le=60.0)
    summary: str | None = Field(default=None, max_length=6000)
    certifications: list[Certification] | None = Field(default=None, max_length=30)
    skills: list[CandidateSkillIn] | None = Field(default=None, max_length=100)
    expected_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _no_nulls(cls, data: Any) -> Any:
        return reject_explicit_nulls(data, ("full_name", "years_experience", "summary"))


class CandidateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    full_name: str
    email: str | None
    phone: str | None
    location: str | None
    headline: str | None
    current_role: str | None
    years_experience: float
    summary: str
    certifications_json: list[str]
    resume_filename: str | None
    parsed_metadata_json: dict[str, Any]
    data_origin: str
    version: int
    is_anonymized: bool
    skills: list[CandidateSkillOut]
    experiences: list[ExperienceOut]
    education: list[EducationOut]
    created_at: datetime
    updated_at: datetime


class ResumeUploadResponse(BaseModel):
    candidate_id: uuid.UUID
    filename: str
    extracted_skills_count: int
    estimated_years_experience: float
    detected_education: str
    security_warnings: list[str]
    status: str


class JobRequirementIn(BaseModel):
    raw_skill: str = Field(..., min_length=1, max_length=2000)
    requirement_type: str = Field(default="required", pattern="^(required|preferred)$")
    weight: float = Field(default=1.0, gt=0.0, le=5.0)
    min_years: float = Field(default=0.0, ge=0.0, le=30.0)


class JobRequirementOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    raw_skill: str
    normalized_skill: str
    taxonomy_id: str | None
    requirement_type: str
    weight: float
    min_years: float


class JobCreate(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    department: str | None = Field(default=None, max_length=120)
    location: str | None = Field(default=None, max_length=160)
    employment_type: str = Field(default="full_time", max_length=40)
    seniority_level: str = Field(default="mid", max_length=40)
    min_experience_years: float = Field(default=0.0, ge=0.0, le=40.0)
    max_experience_years: float | None = Field(default=None, ge=0.0, le=50.0)
    education_requirement: str = Field(default="bachelors", max_length=160)
    description: str = Field(default="", max_length=8000)
    responsibilities: str = Field(default="", max_length=6000)
    status: str = Field(default="open", pattern="^(draft|open|paused|closed)$")
    requirements: list[JobRequirementIn] = Field(default_factory=list, max_length=100)
    data_origin: str = Field(default="user", pattern="^(user|synthetic|imported)$")


class JobUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=2, max_length=200)
    department: str | None = Field(default=None, max_length=120)
    location: str | None = Field(default=None, max_length=160)
    employment_type: str | None = Field(default=None, max_length=40)
    seniority_level: str | None = Field(default=None, max_length=40)
    min_experience_years: float | None = Field(default=None, ge=0.0, le=40.0)
    max_experience_years: float | None = Field(default=None, ge=0.0, le=50.0)
    education_requirement: str | None = Field(default=None, max_length=160)
    description: str | None = Field(default=None, max_length=8000)
    responsibilities: str | None = Field(default=None, max_length=6000)
    status: str | None = Field(default=None, pattern="^(draft|open|paused|closed)$")
    requirements: list[JobRequirementIn] | None = Field(default=None, max_length=100)
    expected_version: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _no_nulls(cls, data: Any) -> Any:
        return reject_explicit_nulls(
            data,
            (
                "title",
                "employment_type",
                "seniority_level",
                "min_experience_years",
                "education_requirement",
                "description",
                "responsibilities",
                "status",
            ),
        )


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    title: str
    department: str | None
    location: str | None
    employment_type: str
    seniority_level: str
    min_experience_years: float
    max_experience_years: float | None
    education_requirement: str
    description: str
    responsibilities: str
    status: str
    data_origin: str
    version: int
    requirements: list[JobRequirementOut]
    created_at: datetime
    updated_at: datetime
