"""
FastAPI service for hotel booking cancellation prediction.

Run from the project root:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it.
"""

import json
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data_prep import ROOT, build_features

MODEL_PATH = ROOT / "models" / "model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"

app = FastAPI(
    title="Hotel Booking Cancellation API",
    description="Predicts the probability that a hotel booking will be cancelled.",
    version="1.0.0",
)

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Model not found. Run `python -m src.train` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


class Booking(BaseModel):
    hotel: Literal["City Hotel", "Resort Hotel"] = "City Hotel"
    lead_time: int = Field(60, ge=0, le=800, description="Days between booking and arrival")
    arrival_date_month: Literal[
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ] = "July"
    arrival_date_week_number: int = Field(27, ge=1, le=53)
    arrival_date_day_of_month: int = Field(15, ge=1, le=31)
    stays_in_weekend_nights: int = Field(1, ge=0, le=20)
    stays_in_week_nights: int = Field(2, ge=0, le=50)
    adults: int = Field(2, ge=0, le=10)
    children: int = Field(0, ge=0, le=10)
    babies: int = Field(0, ge=0, le=10)
    meal: Literal["BB", "HB", "FB", "SC"] = "BB"
    market_segment: Literal[
        "Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"
    ] = "Online TA"
    distribution_channel: Literal["TA/TO", "Direct", "Corporate", "GDS"] = "TA/TO"
    reserved_room_type: Literal["A", "B", "C", "D", "E", "F", "G", "H", "L"] = "A"
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"] = "No Deposit"
    customer_type: Literal["Transient", "Transient-Party", "Contract", "Group"] = "Transient"
    is_repeated_guest: int = Field(0, ge=0, le=1)
    previous_cancellations: int = Field(0, ge=0, le=30)
    previous_bookings_not_canceled: int = Field(0, ge=0, le=80)
    booking_changes: int = Field(0, ge=0, le=25)
    days_in_waiting_list: int = Field(0, ge=0, le=400)
    adr: float = Field(100.0, ge=0, le=1000, description="Average daily rate")
    total_of_special_requests: int = Field(0, ge=0, le=5)
    has_agent: int = Field(1, ge=0, le=1)
    has_company: int = Field(0, ge=0, le=1)


class Prediction(BaseModel):
    cancel_probability: float
    will_cancel: bool
    risk_level: str
    booking_revenue: float
    revenue_at_risk: float


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "High"
    if p >= 0.4:
        return "Medium"
    return "Low"


def predict_booking(booking: Booking) -> Prediction:
    model = get_model()
    row = pd.DataFrame([booking.model_dump()])
    proba = float(model.predict_proba(build_features(row))[0, 1])
    nights = booking.stays_in_weekend_nights + booking.stays_in_week_nights
    revenue = round(booking.adr * nights, 2)
    return Prediction(
        cancel_probability=round(proba, 4),
        will_cancel=proba >= 0.5,
        risk_level=risk_level(proba),
        booking_revenue=revenue,
        revenue_at_risk=round(revenue * proba, 2),
    )


@app.get("/")
def root():
    return {"message": "Hotel Booking Cancellation API. Visit /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/model-info")
def model_info():
    if not INFO_PATH.exists():
        raise HTTPException(status_code=503, detail="Model info not found. Train the model first.")
    return json.loads(INFO_PATH.read_text())


@app.post("/predict", response_model=Prediction)
def predict(booking: Booking):
    return predict_booking(booking)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(bookings: list[Booking]):
    if len(bookings) > 1000:
        raise HTTPException(status_code=400, detail="Send at most 1000 bookings per request.")
    return [predict_booking(b) for b in bookings]
