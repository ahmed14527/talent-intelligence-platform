"""Shared fixtures for ML tests."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

# Reuse the tiny models the backend suite trains (once per session)
from backend.tests.conftest import trained_registry_dir  # noqa: F401
from ml.inference.engine import InferenceEngine


@pytest.fixture(scope="module")
def shared_engine(trained_registry_dir: Path) -> Generator[InferenceEngine, None, None]:  # noqa: F811
    engine = InferenceEngine(registry_dir=trained_registry_dir, device="cpu", max_batch_size=8)
    engine.load_all_available()
    yield engine
    engine.shutdown()
