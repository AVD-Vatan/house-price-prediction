# 🏠 Tehran Apartment Price Prediction

End-to-end machine-learning project: from messy apartment listings to a tuned, interpretable model with **prediction intervals** and a **live web app**.

<!-- TODO: replace with your deployed Streamlit link and a screenshot -->
**Live demo:** _add your Streamlit Cloud link here_  ·  ![App screenshot](docs/app.png)

## Highlights
- **Leakage-safe pipeline** – all preprocessing lives inside a scikit-learn `Pipeline`; the leaky `PriceUSD` column is removed.
- **Honest evaluation** – repeated K-fold CV for model selection; the test set is used once at the end.
- **Diagnosed a CV-vs-test gap** instead of ignoring it, and compared two fixes for high-cardinality neighborhoods (rare-category pooling vs target encoding).
- **Hyper-parameter tuning** with `RandomizedSearchCV` (Ridge, Random Forest, HistGradientBoosting, LightGBM).
- **Error analysis & interpretability** – errors by price band and neighborhood, permutation importance, SHAP.
- **Uncertainty** – 80 % prediction interval via quantile regression, with its *measured* coverage.
- **Deployment** – Streamlit app serving the exported model.

## Results
<!-- TODO: after running the notebook, paste the "README-ready table" printed in its last section -->

| Model | R² | MAE (M Toman) | RMSE (M Toman) | MedAPE (%) |
|---|---|---|---|---|
| _fill in_ | | | | |

_Held-out test set. Metrics are on the original price scale. The median-price baseline is included in the notebook for reference._

Key findings: The tuned Random Forest performed best on the held-out test set (R² = 0.857, median error ≈ 17% of the price), cutting the error of a median-price baseline from 62% to 17%. Target encoding of the neighborhood clearly helped the tree models in cross-validation (Random Forest R² 0.78 → 0.81, HistGradientBoosting 0.76 → 0.82), while the linear models stayed unstable (worst CV fold R² below 0). The model is weakest at the extremes of the market: it over-prices the cheapest apartments (median error ≈ 26%, bias +15%), under-prices the most expensive ones (bias −11%, largest absolute error), and is less accurate in outlying areas such as Pardis and Parand (≈ 22% vs ≈ 11% in central neighborhoods).

## Project structure
```
house-price-prediction/
├── notebooks/house_price_regression.ipynb   # full analysis, from cleaning to export
├── src/housing.py                           # cleaning, model factory, metrics (shared by notebook and app)
├── app.py                                   # Streamlit web app
├── artifacts/                               # model.joblib + metadata.json (created by the notebook)
├── data/                                    # put housePrice.csv here (not committed)
├── requirements.txt
└── README.md
```

## Methodology
1. **Cleaning** – numeric conversion of `Area`, missing neighborhoods → `"Unknown"`, duplicates, size filter (20–500 m²), 1 %/99 % price trimming. Every step's row count is logged.
2. **EDA** – skewed price → train on `log1p(price)` via `TransformedTargetRegressor`; location analysis; rare-neighborhood audit.
3. **Benchmark** – median baseline, Linear, Ridge, Random Forest, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM (linear models scaled, trees not).
4. **Investigation** – fold-by-fold diagnosis of unstable linear models (exploding `expm1` predictions from rare neighborhoods).
5. **Encoding** – `OneHotEncoder(min_frequency=…)` vs `TargetEncoder`, chosen by cross-validation.
6. **Tuning** – `RandomizedSearchCV`, optimising MAE.
7. **Evaluation** – test metrics, error by price band and neighborhood.
8. **Interpretability** – permutation importance (on raw columns) and SHAP.
9. **Intervals** – quantile gradient boosting (10 % / 90 %), coverage measured on the test set.
10. **Export** – model re-fitted on all data and saved with `joblib`.

## Quickstart
```bash
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction

python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 1) put housePrice.csv into data/
# 2) run the notebook top to bottom  ->  creates artifacts/
jupyter lab notebooks/house_price_regression.ipynb

# 3) start the web app
streamlit run app.py
```

## Data
- **Dataset:** `housePrice` – `housePrice.csv`, Tehran apartment listings (Area, Room, Parking, Warehouse, Elevator, Address, Price, PriceUSD).
- **Source:** _add the dataset link and licence here_ (the raw file is not included in the repository).

## Limitations
- Asking prices, no listing dates – inflation makes the model a snapshot in time.
- Only six features (no floor, building age, condition or exact coordinates).
- ~3k rows and many tiny neighborhoods → uncertain estimates for rare areas.
- Tree ensembles tend to under-price the most expensive homes.
- The prediction interval is only approximately calibrated (its measured coverage is shown in the app).

## Roadmap
- Geo-coordinates and distance-to-centre / metro features
- Time-aware validation once dates are available
- Conformal prediction for guaranteed-coverage intervals
- Automated tests and CI (GitHub Actions)

## Author
**Abolfazl Vatandoust Miyandehi** · **AVD** – Python / machine-learning developer
[LinkedIn](https://www.linkedin.com/in/abolfazl-vatandoust-miyandehi/) · [GitHub](https://github.com/AVD-Vatan)  <!-- TODO: add your real links -->

_Built as a learning project with the help of an AI tutor (Claude)._
