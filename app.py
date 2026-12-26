"""Streamlit app: Tehran apartment price estimator.

Run locally:   streamlit run app.py
Requires the files created by notebooks/house_price_regression.ipynb:
    artifacts/model.joblib  and  artifacts/metadata.json
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.housing import FEATURES, predict_with_interval

ROOT = Path(__file__).parent

st.set_page_config(page_title="Tehran Apartment Price Estimator", page_icon="🏠", layout="centered")


@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    bundle = joblib.load(ROOT / "artifacts" / "model.joblib")
    meta = json.loads((ROOT / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
    return bundle, meta


try:
    bundle, meta = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `notebooks/house_price_regression.ipynb` first "
             "so that `artifacts/model.joblib` and `artifacts/metadata.json` are created.")
    st.stop()

st.title("🏠 Tehran Apartment Price Estimator")
st.caption("A machine-learning estimate of the **asking price** of an apartment, with a likely price range.")

# --------------------------------------------------------------------------- #
# Input form
# --------------------------------------------------------------------------- #
area_min, area_max = meta["area_range"]
room_min, room_max = meta["room_range"]

with st.form("inputs"):
    c1, c2 = st.columns(2)
    area = c1.number_input("Area (m²)", min_value=area_min, max_value=area_max, value=100, step=5)
    rooms = c2.selectbox("Rooms", list(range(room_min, room_max + 1)),
                         index=min(2, room_max - room_min))
    address = st.selectbox("Neighborhood", meta["addresses"],
                           help="Type to search. Neighborhoods are sorted by number of listings.")
    a1, a2, a3 = st.columns(3)
    parking = a1.checkbox("Parking", value=True)
    warehouse = a2.checkbox("Warehouse", value=True)
    elevator = a3.checkbox("Elevator", value=True)
    submitted = st.form_submit_button("Estimate price", type="primary", use_container_width=True)

# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
if submitted:
    row = pd.DataFrame([{"Area": area, "Room": rooms, "Parking": int(parking),
                         "Warehouse": int(warehouse), "Elevator": int(elevator),
                         "Address": address}])[FEATURES]
    point, low, high = (float(v[0]) for v in predict_with_interval(bundle, row))
    usd_rate = meta["usd_rate"]
    coverage = meta["interval"]["empirical_test_coverage"]

    m1, m2 = st.columns(2)
    m1.metric("Estimated price", f"{point / 1e9:.2f} billion Toman")
    m2.metric("≈ in USD", f"${point / usd_rate:,.0f}")
    st.success(f"**Likely range:** {low / 1e9:.2f} – {high / 1e9:.2f} billion Toman  \n"
               f"(this kind of range contained the true price for {coverage:.0%} of unseen test listings)")
    st.caption(f"Estimated price per m²: {point / area / 1e6:,.1f} million Toman")

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
with st.expander("About this model"):
    m = meta["test_metrics"]
    st.markdown(
        f"""
- **Model:** {meta['model_name']} trained on {meta['trained_on_rows']:,} listings (log-price target).
- **Typical error on unseen listings:** about {m['MedAPE (%)']:.0f}% of the price
  (MAE ≈ {m['MAE (M Toman)']:,.0f} million Toman, R² = {m['R2']:.2f}).
- **Inputs used:** area, rooms, parking, warehouse, elevator, neighborhood.

**Limitations:** the data contains *asking* prices without dates, and no information about floor,
building age, condition or exact location. Prices in Iran change quickly, so treat the result as a
rough, educational estimate – not a valuation.
"""
    )
