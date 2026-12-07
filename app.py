from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import streamlit as st

st.set_page_config(
    page_title="Medicine Utilization & Trend Analysis",
    layout="wide",
)

# File path setup: checks repository data/ folder first, then Windows path
REPO_DATA_PATH = Path(__file__).resolve().parent / "data" / "salesmonthly.csv"
LOCAL_DATA_PATH = Path(r"C:\Users\panda\OneDrive\Documents\data\salesmonthly.csv")
DEFAULT_CSV_PATH = (
    REPO_DATA_PATH if REPO_DATA_PATH.exists() else LOCAL_DATA_PATH
)

ATC_TO_PRODUCT = {
    "N02BE": "Paracetamol 500mg (Analgesic & Antipyretic)",
    "N05B": "Alprazolam / Diazepam (Anxiolytics)",
    "R03": "Salbutamol Inhaler (Respiratory)",
    "M01AB": "Diclofenac 50mg (Anti-inflammatory)",
    "M01AE": "Ibuprofen 400mg (NSAID Pain Relief)",
    "N02BA": "Aspirin 75mg (Salicylic Analgesic)",
    "R06": "Cetirizine 10mg (Antihistamine)",
    "N05C": "Zolpidem / Sedatives (Hypnotics)",
}

FEATURES = ["month", "quarter", "prod_code", "lag_1", "lag_2", "lag_3"]


@st.cache_data
def load_and_clean_data(source) -> pd.DataFrame:
  raw_df = pd.read_csv(source)
  date_col = "datum" if "datum" in raw_df.columns else raw_df.columns[0]
  value_cols = [c for c in raw_df.columns if c != date_col]

  long_df = raw_df.melt(
      id_vars=[date_col],
      value_vars=value_cols,
      var_name="category",
      value_name="quantity",
  )

  long_df["date"] = pd.to_datetime(long_df[date_col], errors="coerce")
  long_df["category"] = long_df["category"].astype(str).str.strip()
  long_df["quantity"] = pd.to_numeric(long_df["quantity"], errors="coerce")

  cleaned = long_df.dropna(subset=["date", "category", "quantity"]).copy()
  cleaned = (
      cleaned[cleaned["quantity"] > 0]
      .sort_values(["category", "date"])
      .reset_index(drop=True)
  )

  cleaned["medicine_product"] = cleaned["category"].map(
      lambda code: ATC_TO_PRODUCT.get(code, code)
  )
  cleaned["year_month"] = cleaned["date"].dt.to_period("M").astype(str)
  cleaned["year"] = cleaned["date"].dt.year
  cleaned["month"] = cleaned["date"].dt.month
  cleaned["quarter"] = cleaned["date"].dt.quarter

  # Trend metrics per medicine product
  cleaned["mom_change_pct"] = (
      cleaned.groupby("medicine_product")["quantity"]
      .pct_change()
      .mul(100)
      .round(2)
  )
  cleaned["rolling_3m_avg"] = (
      cleaned.groupby("medicine_product")["quantity"]
      .transform(lambda s: s.rolling(3, min_periods=1).mean())
      .round(2)
  )
  return cleaned


def train_and_forecast(df: pd.DataFrame, horizon_months: int = 3):
  ml_df = df.sort_values(["medicine_product", "date"]).copy()

  prod_cat = ml_df["medicine_product"].astype("category")
  prod_names = list(prod_cat.cat.categories)
  prod_to_code = {name: idx for idx, name in enumerate(prod_names)}
  ml_df["prod_code"] = ml_df["medicine_product"].map(prod_to_code)

  ml_df["lag_1"] = ml_df.groupby("medicine_product")["quantity"].shift(1)
  ml_df["lag_2"] = ml_df.groupby("medicine_product")["quantity"].shift(2)
  ml_df["lag_3"] = ml_df.groupby("medicine_product")["quantity"].shift(3)
  ml_df = ml_df.dropna(subset=["lag_1", "lag_2", "lag_3"]).copy()

  split_date = ml_df["date"].quantile(0.8)
  train = ml_df[ml_df["date"] <= split_date]
  test = ml_df[ml_df["date"] > split_date].copy()

  model = RandomForestRegressor(n_estimators=150, random_state=42)
  model.fit(train[FEATURES], train["quantity"])

  test["predicted_qty"] = model.predict(test[FEATURES]).round(2)
  mae = float(mean_absolute_error(test["quantity"], test["predicted_qty"]))

  # Forecast next N months recursively for each medicine product
  future_rows = []
  for prod in prod_names:
    hist = (
        df[df["medicine_product"] == prod]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(hist) < 3:
      continue

    last_date = hist["date"].iloc[-1]
    cat_code = hist["category"].iloc[-1]
    q_hist = list(hist["quantity"].astype(float).values)
    roll3_hist = list(hist["rolling_3m_avg"].astype(float).values)

    for step in range(1, horizon_months + 1):
      next_dt = (last_date.to_period("M") + step).to_timestamp("M")
      row_x = pd.DataFrame([{
          "month": next_dt.month,
          "quarter": next_dt.quarter,
          "prod_code": prod_to_code[prod],
          "lag_1": q_hist[-1],
          "lag_2": q_hist[-2],
          "lag_3": q_hist[-3],
      }])
      pred_val = max(float(model.predict(row_x)[0]), 0.0)
      base_3m = float(np.mean(roll3_hist[-3:]))
      change_vs_3m = (
          ((pred_val - base_3m) / base_3m * 100) if base_3m > 0 else 0.0
      )

      future_rows.append({
          "year_month": next_dt.strftime("%Y-%m"),
          "horizon": f"+{step}M",
          "category": cat_code,
          "medicine_product": prod,
          "predicted_qty": round(pred_val, 2),
          "baseline_3m_avg": round(base_3m, 2),
          "change_vs_3m_pct": round(change_vs_3m, 2),
          "demand_status": (
              "High Demand Surge"
              if change_vs_3m >= 15.0
              else ("Declining" if change_vs_3m <= -15.0 else "Normal / Steady")
          ),
      })

      q_hist.append(pred_val)
      roll3_hist.append(float(np.mean(q_hist[-3:])))

  return pd.DataFrame(future_rows), mae


# --- Application UI ---
st.title("Medicine Utilization Pattern and Trend Analysis")
st.caption(
    "Analytical dashboard for exploring historical medicine consumption"
    " trends and product demand forecasts. For analytical and planning"
    " purposes only; does not provide medical advice."
)

st.sidebar.header("Data & Forecast Settings")
uploaded_file = st.sidebar.file_uploader(
    "Upload salesmonthly.csv (Optional)", type=["csv"]
)

if uploaded_file is not None:
  df = load_and_clean_data(uploaded_file)
elif DEFAULT_CSV_PATH.exists():
  df = load_and_clean_data(DEFAULT_CSV_PATH)
else:
  st.error(
      "Dataset not found. Place salesmonthly.csv in data/salesmonthly.csv or"
      " upload it in the sidebar."
  )
  st.stop()

horizon = st.sidebar.slider(
    "Forecast Horizon (Months Ahead)", min_value=1, max_value=6, value=3
)
future_df, mae = train_and_forecast(df, horizon_months=horizon)

# Top KPIs
top_prod = (
    df.groupby("medicine_product")["quantity"]
    .sum()
    .sort_values(ascending=False)
)
next_1m = future_df[future_df["horizon"] == "+1M"].sort_values(
    "predicted_qty", ascending=False
)
top_next_prod = (
    next_1m.iloc[0]["medicine_product"] if not next_1m.empty else "N/A"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Quantity Consumed", f"{df['quantity'].sum():,.1f}")
k2.metric("Top Historical Product", top_prod.index[0])
k3.metric("Top Predicted (+1M)", top_next_prod)
k4.metric("Model Test MAE", f"+/- {mae:.2f}")

# Particular Medicine Product Demand Trend
st.subheader("Particular Medicine Product — Demand Trend & Prediction")
products = sorted(df["medicine_product"].unique())
selected_prod = st.selectbox("Select Medicine Product", options=products)

prod_hist = df[df["medicine_product"] == selected_prod].sort_values("date")
prod_fut = future_df[future_df["medicine_product"] == selected_prod].sort_values(
    "year_month"
)

hist_series = prod_hist[["year_month", "quantity", "rolling_3m_avg"]].rename(
    columns={
        "quantity": "Actual Consumption",
        "rolling_3m_avg": "3-Month Rolling Avg",
    }
)
fut_series = prod_fut[["year_month", "predicted_qty"]].rename(
    columns={"predicted_qty": "Predicted Demand"}
)

trend_chart_df = (
    pd.merge(hist_series, fut_series, on="year_month", how="outer")
    .sort_values("year_month")
    .set_index("year_month")
)
st.line_chart(trend_chart_df)

st.markdown("**Upcoming Demand Forecast for Selected Product**")
st.dataframe(prod_fut, use_container_width=True)

# Overall Product Demand Ranking
st.subheader("All Medicine Products — Demand Forecast Ranking")
st.dataframe(
    future_df.sort_values(["year_month", "predicted_qty"], ascending=[True, False]),
    use_container_width=True,
)

# Historical Trend Table & Download
st.subheader("Cleaned Historical Trend Records")
st.dataframe(
    prod_hist[
        [
            "date",
            "year_month",
            "category",
            "medicine_product",
            "quantity",
            "mom_change_pct",
            "rolling_3m_avg",
        ]
    ].tail(36),
    use_container_width=True,
)

st.download_button(
    label="Download Cleaned Trend Data (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="medicine_utilization_cleaned.csv",
    mime="text/csv",
)
