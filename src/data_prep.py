"""
Data cleaning and feature engineering for the Hotel Booking Cancellation project.

The same `build_features` function is used for training, the FastAPI service and
the Streamlit app, so a booking is always transformed the same way.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "hotel_bookings.csv"

TARGET = "is_canceled"

# Columns removed before modelling, and why:
# - reservation_status / reservation_status_date: recorded AFTER the outcome
#   ("Canceled", "Check-Out") -> direct target leakage.
# - assigned_room_type: room is usually assigned at check-in -> leakage.
# - country: in this dataset many cancelled bookings default to "PRT", so it
#   leaks the label instead of describing the guest.
# - required_car_parking_spaces: 0% of bookings with a parking space were
#   cancelled, which suggests it is recorded at arrival -> likely leakage.
# - agent / company: ID numbers, not meaningful values (we keep has_agent / has_company).
LEAKY_OR_ID_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "country",
    "required_car_parking_spaces",
    "agent",
    "company",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "total_nights",
    "adults",
    "children",
    "babies",
    "total_guests",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
    "has_agent",
    "has_company",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw hotel bookings CSV."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md for download instructions."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix missing values and remove invalid rows."""
    df = df.copy()

    df["children"] = df["children"].fillna(0).astype(int)
    # 'Undefined' and 'SC' both mean "no meal package"
    df["meal"] = df["meal"].replace("Undefined", "SC")

    df["has_agent"] = df["agent"].notna().astype(int) if "agent" in df else 0
    df["has_company"] = df["company"].notna().astype(int) if "company" in df else 0

    # Bookings with no guests or a zero-night stay are data errors
    guests = df["adults"] + df["children"] + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df = df[(guests > 0) & (nights > 0)]

    # Negative or extreme average daily rates are data errors (1 row has adr = 5400)
    df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]

    # 2 rows have an 'Undefined' market segment
    df = df[df["market_segment"] != "Undefined"]

    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features and return only the model input columns."""
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    for col in ("has_agent", "has_company"):
        if col not in df:
            df[col] = 0
    return df[FEATURES]


def load_training_data(path: Path = RAW_DATA_PATH):
    """Return (X, y) ready for model training."""
    df = clean(load_raw(path))
    df = df.drop(columns=[c for c in LEAKY_OR_ID_COLUMNS if c in df])
    return build_features(df), df[TARGET]
