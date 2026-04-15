from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0, le=300)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    payment_method: Literal[
        "Electronic check",
        "Bank transfer",
        "Credit card",
        "Mailed check",
    ]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    support_tickets: int = Field(..., ge=0, le=20)
    paperless_billing: Literal["Yes", "No"]


class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_label: Literal["churn", "retain"]
    model_name: str
    model_version: str | None = None
