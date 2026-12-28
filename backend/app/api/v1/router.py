"""Aggregated API v1 router."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import (
    auth,
    candidates,
    jobs,
    matching,
    ml_ops,
    organizations,
    ranking,
    recommendations,
)

api_v1_router = APIRouter()
api_v1_router.include_router(auth.router)
api_v1_router.include_router(organizations.router)
api_v1_router.include_router(candidates.router)
api_v1_router.include_router(jobs.router)
api_v1_router.include_router(matching.router)
api_v1_router.include_router(ranking.router)
api_v1_router.include_router(recommendations.router)
api_v1_router.include_router(ml_ops.router)
