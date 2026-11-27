"""The shortage-risk service: validated requests, guarded prediction, health and metrics.

You write this file.
"""
from __future__ import annotations

from time import perf_counter
from typing import Literal

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from nour.fallback import rule_based_risk
from nour.guards import redact


class PredictRequest(BaseModel):
    """You fill in the fields. Unknown fields must be rejected (`extra="forbid"`). See
    README.md for every field's exact type and bounds: branch_id (^BR-\\d{3}$), item_code
    (^[A-Z]{2}-\\d{5}$), weeks_of_cover (0-52), supplier_lead_time_days (0-180 int),
    orders_last_4w (>=0 int), supplier_fill_rate (0-1), pharmacist_note (default "", at most
    500 characters). Until you do, every request is rejected with a validation error.
    """
    model_config = ConfigDict(extra="forbid")
    branch_id: str = Field(pattern=r"^BR-\d{3}$")
    item_code: str = Field(pattern=r"^[A-Z]{2}-\d{5}$")
    weeks_of_cover: float = Field(ge=0, le=52)
    supplier_lead_time_days: int = Field(ge=0, le=180)
    orders_last_4w: int = Field(ge=0)
    supplier_fill_rate: float = Field(ge=0, le=1)
    pharmacist_note: str = Field(default="", max_length=500)


class PredictResponse(BaseModel):
    """You fill in the fields: risk: float; band: "low"/"medium"/"high";
    source: "model"/"fallback"; note_redacted: str; model_version: str."""
    risk: float
    band: Literal["low", "medium", "high"]
    source: Literal["model", "fallback"]
    note_redacted: str
    model_version: str


def band_for(risk: float) -> str:
    """Below 0.3 -> "low"; below 0.7 -> "medium"; otherwise "high" (so 0.3 is medium, 0.7 is high)."""
    return "low" if risk < 0.3 else "medium" if risk < 0.7 else "high"


class ShortageService:
    def __init__(self, model, model_version: str, training_ranges: dict[str, tuple[float, float]]):
        """`training_ranges` maps a subset of the model's feature names to an inclusive
        (lo, hi) range. `self.log: list[dict]` accumulates one entry per `predict` call."""
        self.model = model
        self.model_version = model_version
        self.training_ranges = training_ranges
        self.log: list[dict] = []

    def predict(self, req: PredictRequest) -> PredictResponse:
        """See README.md "What to build -> nour/service.py" for the exact fallback rules
        (out_of_range, model_error, invalid_output), the feature column order passed to
        `model.predict_proba`, the redaction step, and the log entry's shape."""
        start = perf_counter()
        note_redacted, _ = redact(req.pharmacist_note)
        fields = ("weeks_of_cover", "supplier_lead_time_days", "orders_last_4w", "supplier_fill_rate")
        reason = None
        risk = None
        for name, (low, high) in self.training_ranges.items():
            value = getattr(req, name)
            if not low <= value <= high:
                reason = "out_of_range"
                break

        if reason is None:
            try:
                features = np.array([[getattr(req, field) for field in fields]], dtype=float)
                risk = float(self.model.predict_proba(features)[0, 1])
            except Exception:
                reason = "model_error"
            else:
                if not np.isfinite(risk) or not 0 <= risk <= 1:
                    reason = "invalid_output"

        if reason is not None:
            risk = float(rule_based_risk(req.weeks_of_cover, req.supplier_fill_rate,
                                         req.supplier_lead_time_days))
        source = "fallback" if reason is not None else "model"
        result = PredictResponse(risk=risk, band=band_for(risk), source=source,
                                 note_redacted=note_redacted, model_version=self.model_version)
        self.log.append({"branch_id": req.branch_id, "item_code": req.item_code,
                         "risk": risk, "source": source, "reason": reason,
                         "note": note_redacted, "latency_ms": (perf_counter() - start) * 1000})
        return result

    def metrics(self) -> dict:
        """{"requests", "fallbacks", "fallback_rate", "p95_latency_ms"} computed from self.log
        (zeros when the log is empty; p95 via numpy.percentile(..., 95))."""
        count = len(self.log)
        fallbacks = sum(entry["source"] == "fallback" for entry in self.log)
        return {"requests": count, "fallbacks": fallbacks,
                "fallback_rate": fallbacks / count if count else 0.0,
                "p95_latency_ms": float(np.percentile([entry["latency_ms"] for entry in self.log], 95))
                if count else 0.0}


def create_app(service: ShortageService) -> FastAPI:
    """POST /predict, GET /health -> {"status": "ok", "model_version": ...}, GET /metrics.
    No endpoint may return a traceback."""
    app = FastAPI()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        return service.predict(request)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": service.model_version}

    @app.get("/metrics")
    def metrics() -> dict:
        return service.metrics()

    return app
