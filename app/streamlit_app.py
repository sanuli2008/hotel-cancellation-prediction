"""
Streamlit demo app for hotel booking cancellation prediction.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # lets Streamlit Cloud import the src package

from src.data_prep import MONTHS, build_features  # noqa: E402

st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


model = load_model()
info = load_json(ROOT / "models" / "model_info.json")

st.title("🏨 Hotel Booking Cancellation Risk")
st.caption(
    f"Predicts whether a booking will be cancelled and how much revenue is at risk. "
    f"Model: **{info['model']}** · ROC-AUC **{info['metrics']['roc_auc']:.3f}** on "
    f"{info['test_rows']:,} unseen bookings."
)

tab_predict, tab_model, tab_about = st.tabs(["Predict a booking", "Model performance", "About"])

with tab_predict:
    with st.form("booking"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Stay")
            hotel = st.selectbox("Hotel type", ["City Hotel", "Resort Hotel"])
            arrival = st.date_input("Arrival date", date.today() + timedelta(days=60))
            weekend_nights = st.number_input("Weekend nights", 0, 20, 1)
            week_nights = st.number_input("Week nights", 0, 50, 2)
            room = st.selectbox("Room type", list("ABCDEFGHL"))
            meal = st.selectbox(
                "Meal plan", ["BB", "HB", "FB", "SC"],
                format_func=lambda m: {"BB": "Bed & Breakfast", "HB": "Half board",
                                       "FB": "Full board", "SC": "No meal"}[m],
            )
        with c2:
            st.subheader("Guests")
            adults = st.number_input("Adults", 0, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
            customer_type = st.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
            repeated = st.checkbox("Repeat guest")
            prev_cancel = st.number_input("Previous cancellations", 0, 30, 0)
            prev_ok = st.number_input("Previous completed bookings", 0, 80, 0)
        with c3:
            st.subheader("Booking")
            booking_date = st.date_input("Booking made on", date.today())
            market = st.selectbox(
                "Market segment",
                ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"],
            )
            channel = st.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS"])
            deposit = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
            adr = st.number_input("Average daily rate (€)", 0.0, 1000.0, 100.0, step=5.0)
            requests = st.slider("Special requests", 0, 5, 0)
        submitted = st.form_submit_button("Predict cancellation risk", type="primary")

    if submitted:
        if adults + children + babies == 0 or weekend_nights + week_nights == 0:
            st.error("A booking needs at least one guest and one night.")
        elif booking_date > arrival:
            st.error("The booking date must be on or before the arrival date.")
        else:
            row = pd.DataFrame([{
                "hotel": hotel,
                "lead_time": (arrival - booking_date).days,
                "arrival_date_month": MONTHS[arrival.month - 1],
                "arrival_date_week_number": arrival.isocalendar()[1],
                "arrival_date_day_of_month": arrival.day,
                "stays_in_weekend_nights": weekend_nights,
                "stays_in_week_nights": week_nights,
                "adults": adults, "children": children, "babies": babies,
                "meal": meal, "market_segment": market, "distribution_channel": channel,
                "reserved_room_type": room, "deposit_type": deposit, "customer_type": customer_type,
                "is_repeated_guest": int(repeated),
                "previous_cancellations": prev_cancel,
                "previous_bookings_not_canceled": prev_ok,
                "booking_changes": 0, "days_in_waiting_list": 0,
                "adr": adr,
                "total_of_special_requests": requests,
                "has_agent": int(channel == "TA/TO"), "has_company": int(customer_type == "Contract"),
            }])
            proba = float(model.predict_proba(build_features(row))[0, 1])
            revenue = adr * (weekend_nights + week_nights)
            level = "High" if proba >= 0.7 else "Medium" if proba >= 0.4 else "Low"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cancellation probability", f"{proba:.0%}")
            m2.metric("Risk level", level)
            m3.metric("Booking revenue", f"€{revenue:,.0f}")
            m4.metric("Expected revenue at risk", f"€{revenue * proba:,.0f}")
            st.progress(proba)

            if level == "High":
                st.warning("High risk: consider asking for a deposit, sending a confirmation reminder, "
                           "or allowing a controlled overbooking buffer for these dates.")
            elif level == "Medium":
                st.info("Medium risk: a reminder email closer to arrival can help secure this booking.")
            else:
                st.success("Low risk: this booking is likely to be honoured.")

with tab_model:
    metrics = load_json(ROOT / "reports" / "metrics.json")
    st.subheader("Model comparison (test set)")
    table = pd.DataFrame(metrics).T.drop(columns="train_seconds")
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cde4f5"),
                 width="stretch")
    fig_dir = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    c1.image(str(fig_dir / "roc_curves.png"), caption="ROC curves")
    c2.image(str(fig_dir / "feature_importance.png"), caption="Top features")
    st.image(str(fig_dir / "confusion_matrix.png"), caption="Confusion matrix", width=420)

with tab_about:
    st.markdown(
        """
**Problem.** Cancellations leave rooms empty and make revenue hard to plan.
Predicting which bookings are likely to cancel lets a hotel act early:
ask for deposits, send reminders or overbook carefully.

**Data.** ~119K bookings from a city hotel and a resort hotel (Antonio, Almeida & Nunes, 2019).
After removing duplicates and invalid rows, ~87K bookings remain.

**Avoiding data leakage.** Columns that are only known after the outcome
(reservation status, assigned room, parking spaces) or that leak the label (country) were removed,
so the score reflects what a hotel could really predict at booking time.

**Stack.** Python · pandas · scikit-learn · XGBoost · FastAPI · Streamlit · Power BI
"""
    )
