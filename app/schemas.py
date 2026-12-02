"""Pydantic request and response schemas for the fraud prediction API."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TransactionRequest(BaseModel):
    """Input transaction payload for E7 fraud risk scoring.

    Core fields (``TransactionDT`` and ``TransactionAmt``) are required; other raw
    IEEE-CIS transaction and identity fields are optional and default to missing.
    """

    model_config = ConfigDict(extra="allow")

    TransactionID: int | str | None = None
    TransactionDT: int = Field(..., ge=0, description="Relative timestamp offset in seconds (>= 0).")
    TransactionAmt: float = Field(
        ..., ge=0.0, allow_inf_nan=False, description="Transaction amount (>= 0)."
    )
    ProductCD: str | None = None
    card1: int | float | None = None
    card2: float | None = None
    card3: float | None = None
    card4: str | None = None
    card5: float | None = None
    card6: str | None = None
    addr1: float | None = None
    addr2: float | None = None
    dist1: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None

    @model_validator(mode="after")
    def _reject_non_finite_numbers(self) -> "TransactionRequest":
        for field_name, val in self.model_dump().items():
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Field '{field_name}' must be a finite number.")
        return self


class PredictionResponse(BaseModel):
    """Fraud prediction output returned by ``POST /predict``."""

    transaction_id: int | str | None = None
    fraud_risk_score: float = Field(..., ge=0.0, le=1.0)
    predicted_class: int = Field(..., ge=0, le=1)
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_name: str = "lightgbm_e7"
    probability_note: str


class HealthResponse(BaseModel):
    """Service readiness payload returned by ``GET /health``."""

    status: str
    model_loaded: bool
    model_name: str = "lightgbm_e7"
    threshold: float | None = None
    detail: str | None = None
