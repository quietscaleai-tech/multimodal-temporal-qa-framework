"""Multimodal Temporal QA Framework package.

Provides lazy top-level exports so `python -m src.temporal_qa_validator` and
`python -m src.risk_stratified_sampler` execute cleanly without RuntimeWarning.
"""

from typing import Any

__all__ = [
    "BatchValidationSummary",
    "ClipValidationReport",
    "RiskStratifiedSampler",
    "SamplingConfig",
    "SamplingManifest",
    "TemporalQAValidator",
    "ValidationConfig",
    "ValidationViolation",
]


def __getattr__(name: str) -> Any:
    if name in {
        "BatchValidationSummary",
        "ClipValidationReport",
        "TemporalQAValidator",
        "ValidationConfig",
        "ValidationViolation",
    }:
        from src import temporal_qa_validator

        return getattr(temporal_qa_validator, name)
    if name in {
        "RiskStratifiedSampler",
        "SamplingConfig",
        "SamplingManifest",
    }:
        from src import risk_stratified_sampler

        return getattr(risk_stratified_sampler, name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
