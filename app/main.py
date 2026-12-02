"""FastAPI application exposing health and fraud-scoring endpoints for E7."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.models.predict import (
    DEFAULT_E7_MODEL_PATH,
    PROBABILITY_NOTE,
    load_prediction_bundle,
    predict_transaction,
)


def _resolve_model_path(model_path: Path | str | None) -> Path:
    if model_path is not None:
        return Path(model_path)
    env_path = os.environ.get("FRAUD_MODEL_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_E7_MODEL_PATH


def create_app(model_path: Path | str | None = None) -> FastAPI:
    """Create a FastAPI app that loads the persisted E7 model bundle at startup."""
    resolved_path = _resolve_model_path(model_path)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.bundle = None
        fastapi_app.state.load_error = None
        try:
            fastapi_app.state.bundle = load_prediction_bundle(resolved_path)
        except Exception as exc:
            fastapi_app.state.load_error = str(exc)
        yield

    fastapi_app = FastAPI(
        title="Credit Card Fraud Detection API (E7)",
        version="1.0.0",
        description=(
            "Real-time fraud risk scoring powered by the Stage 6.3 LightGBM E7 "
            "pipeline with chronological historical fraud-rate encoding."
        ),
        lifespan=lifespan,
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Sanitize errors so non-finite floats (e.g. NaN) do not crash JSONResponse
        safe_errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": str(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": safe_errors},
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> JSONResponse | HealthResponse:
        bundle: dict[str, Any] | None = getattr(request.app.state, "bundle", None)
        load_error: str | None = getattr(request.app.state, "load_error", None)
        if bundle is None:
            payload = HealthResponse(
                status="unhealthy",
                model_loaded=False,
                threshold=None,
                detail=load_error or "Model bundle is not loaded.",
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=bundle.get("metadata", {}).get("model_name", "lightgbm_e7"),
            threshold=round(float(bundle["threshold"]), 6),
        )

    @fastapi_app.post("/predict", response_model=PredictionResponse)
    def predict(payload: TransactionRequest, request: Request) -> PredictionResponse:
        bundle: dict[str, Any] | None = getattr(request.app.state, "bundle", None)
        load_error: str | None = getattr(request.app.state, "load_error", None)
        if bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=load_error or "Model bundle is not loaded.",
            )

        try:
            result = predict_transaction(payload.model_dump(), bundle=bundle)
        except (ValueError, KeyError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        return PredictionResponse(
            transaction_id=result["transaction_id"],
            fraud_risk_score=result["fraud_risk_score"],
            predicted_class=result["predicted_class"],
            threshold=result["threshold"],
            model_name=bundle.get("metadata", {}).get("model_name", "lightgbm_e7"),
            probability_note=PROBABILITY_NOTE,
        )

    return fastapi_app


app = create_app()
