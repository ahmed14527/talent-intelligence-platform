"""Typed inference failures, so callers can tell retryable outages from permanent errors.

All subclass RuntimeError/TimeoutError to stay compatible with existing handlers.
"""

from __future__ import annotations


class ModelVersionNotFoundError(RuntimeError):
    """An explicitly requested model version is not registered (caller error, never retry)."""


class InferenceUnavailableError(RuntimeError):
    """The inference service is unreachable or overloaded (safe to retry)."""
