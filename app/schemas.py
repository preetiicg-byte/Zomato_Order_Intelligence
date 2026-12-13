"""Pydantic request and response schemas for the Part E API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


CITY_VALUES = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_VALUES = Literal["clear", "rain", "heavy_rain"]
PAYMENT_VALUES = Literal["upi", "card", "cod", "wallet"]


class PredictionRequest(BaseModel):
    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: CITY_VALUES
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    weather: WEATHER_VALUES
    payment_mode: PAYMENT_VALUES
    promo_used: Literal[0, 1]


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str = Field(min_length=1)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrail_decisions: dict
