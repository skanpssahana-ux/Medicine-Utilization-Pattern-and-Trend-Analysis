from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import streamlit as st

# ==============================================================================
# [MODIFY 1: PAGE CONFIG & PATHS]
# Keep st.set_page_config() as the very first Streamlit call.
# Update LOCAL_DATA_PATH if your Windows folder path is different.
# ==============================================================================
st.set_page_config(
    page_title="Medicine Utilization Pattern & Diagnostic Analysis",
    layout="wide",
)

REPO_DATA_PATH = Path(__file__).resolve().parent / "data" / "salesmonthly.csv"
LOCAL_DATA_PATH = Path(r"C:\Users\panda\OneDrive\Documents\data\salesmonthly.csv")
DEFAULT_CSV_PATH = (
    REPO_DATA_PATH if REPO_DATA_PATH.exists() else LOCAL_DATA_PATH
)

# ==============================================================================
# [MODIFY 2: ATC CODE TO MEDICINE PRODUCT MAPPING]
# Add, rename, or remove medicine product labels here if your dataset uses
# different codes or you want different representative medicine names.
# ==============================================================================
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

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}

FEATURES = ["month", "quarter", "prod_code", "lag_1", "lag_2", "lag_3"]


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_and_clean_data(source) -> pd.DataFrame:
  raw_df = pd.read_csv(source)
  if raw_df.empty:
    raise ValueError("The uploaded or loaded CSV file is empty.")

  date_col = "datum" if "datum" in raw_df.columns else raw_df.columns[0]
  value_cols = [c for c in raw_df.columns if c != date_col]
  if not value_cols:
    raise ValueError("No medicine category/value columns found in CSV.")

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

  if cleaned.empty:
    raise ValueError(
        "No valid positive consumption rows remained after cleaning."
    )

  cleaned["medicine_product"] = cleaned["category"].map(
      lambda code: ATC_TO_PRODUCT.get(code, code)
  )
  cleaned["year_month"] = cleaned["date"].dt.to_period("M").astype(str)
  cleaned["year"] = cleaned["date"].dt.year
  cleaned["month"] = cleaned["date"].dt.month
  cleaned["quarter"] = cleaned["date"].dt.quarter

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


# ==============================================================================
# [MODIFY 3: DIAGNOSTIC ANALYTICS CALCULATIONS]
# Adjust Pareto thresholds, volatility definitions, or growth comparisons here.
# ==============================================================================
@st.cache_data(show_spinner="Computing diagnostic metrics...")
def compute_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
  summary = (
      df.groupby(["category", "medicine_product"], as_index=False)["quantity"]
      .agg(
          total_qty="sum",
          mean_monthly="mean",
          median_monthly="median",
          std_dev="std",
          min_monthly="min",
          max_monthly="max",
          months_recorded="count",
      )
      .sort_values("total_qty", ascending=False)
      .reset_index(drop=True)
  )

  total_all = summary["total_qty"].sum()
  summary["share_pct"] = np.where(
      total_all > 0, (summary["total_qty"] / total_all) * 100, 0.0
  ).round(2)
  summary["pareto_cum_pct"] = summary["share_pct"].cumsum().round(2)
  summary["std_dev"] = summary["std_dev"].fillna(0.0).round(2)
  summary["mean_monthly"] = summary["mean_monthly"].round(2)
  summary["median_monthly"] = summary["median_monthly"].round(2)
  summary["min_monthly"] = summary["min_monthly"].round(2)
  summary["max_monthly"] = summary["max_monthly"].round(2)

  summary["volatility_cv_pct"] = np.where(
      summary["mean_monthly"] > 0,
      (summary["std_dev"] / summary["mean_monthly"]) * 100,
      0.0,
  ).round(2)

  summary["stability_class"] = np.where(
      summary["volatility_cv_pct"] >= 35.0,
      "High Volatility",
      np.where(
          summary["volatility_cv_pct"] >= 15.0,
          "Moderate Volatility",
          "Steady Baseline",
      ),
  )

  growth_rows = []
  for cat, grp in df.groupby("category"):
    grp_sorted = grp.sort_values("date")
    mid = len(grp_sorted) // 2
    first_avg = grp_sorted.iloc[:mid]["quantity"].mean() if mid > 0 else np.nan
    second_avg = (
        grp_sorted.iloc[mid:]["quantity"].mean()
        if (len(grp_sorted) - mid) > 0
        else np.nan
    )
    shift_pct = (
        ((second_avg - first_avg) / first_avg * 100)
        if pd.notna(first_avg) and first_avg > 0 and pd.notna(second_avg)
        else 0.0
    )
    growth_rows.append({
        "category": cat,
        "first_half_avg": round(float(first_avg), 2)
        if pd.notna(first_avg)
        else 0.0,
        "second_half_avg": round(float(second_avg), 2)
        if pd.notna(second_avg)
        else 0.0,
        "half_shift_pct": round(float(shift_pct), 2),
    })

  return summary.merge(pd.DataFrame(growth_rows), on="category", how="left")


def compute_seasonal_profile(df: pd.DataFrame, product_name: str) -> pd.DataFrame:
  sub = df[df["medicine_product"] == product_name].copy()
  overall_avg = sub["quantity"].mean()
  profile = (
      sub.groupby("month", as_index=False)["quantity"]
      .agg(avg_qty="mean", total_qty="sum")
      .sort_values("month")
  )
  profile["seasonal_index"] = np.where(
      overall_avg > 0, profile["avg_qty"] / overall_avg, 1.0
  ).round(2)
  profile["vs_avg_pct"] = ((profile["seasonal_index"] - 1.0) * 100).round(1)
  profile["month_label"] = profile["month"].map(MONTH_NAMES)
  return profile


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
  pivoted = df.pivot_table(
      index="year_month",
      columns="medicine_product",
      values="quantity",
      aggfunc="sum",
  )
  return pivoted.corr().round(2)


# ==============================================================================
# [MODIFY 4: FORECASTING & SURGE THRESHOLDS]
# Adjust n_estimators, surge/decline thresholds (currently +/- 15%), or features.
# ==============================================================================
@st.cache_data(show_spinner="Training forecasting model...")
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

  if len(ml_df) < 10:
    return pd.DataFrame(), 0.0

  split_idx = max(1, int(len(ml_df) * 0.8))
  train = ml_df.iloc[:split_idx]
  test = ml_df.iloc[split_idx:].copy()

  model = RandomForestRegressor(n_estimators=150, random_state=42)
  model.fit(train[FEATURES], train["quantity"])

  if not test.empty:
    test["predicted_qty"] = model.predict(test[FEATURES]).round(2)
    mae = float(mean_absolute_error(test["quantity"], test["predicted_qty"]))
  else:
    mae = 0.0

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
              "Surge Alert (>= +15%)"
              if change_vs_3m >= 15.0
              else (
                  "Decline Alert (<= -15%)"
                  if change_vs_3m <= -15.0
                  else "Normal / Steady"
              )
          ),
      })

      q_hist.append(pred_val)
      roll3_hist.append(float(np.mean(q_hist[-3:])))

  return pd.DataFrame(future_rows), mae


# ==============================================================================
# [MODIFY 5: UI LAYOUT & TABS]
# Add, remove, or reorder tabs/sections here to match your project presentation.
# ==============================================================================
st.title("Medicine Utilization Pattern and Trend Analysis")
st.caption(
    "Diagnostic and trend analytics dashboard for historical medicine"
    " consumption and demand forecasting. For planning/analytical use only;"
    " not medical advice."
)

st.sidebar.header("Data & Controls")
uploaded_file = st.sidebar.file_uploader(
    "Upload salesmonthly.csv (Optional)", type=["csv"]
)

try:
  if uploaded_file is not None:
    df = load_and_clean_data(uploaded_file)
  elif DEFAULT_CSV_PATH.exists():
    df = load_and_clean_data(DEFAULT_CSV_PATH)
  else:
    st.warning(
        "Dataset not found automatically. Please upload `salesmonthly.csv` in"
        " the sidebar or place it in `data/salesmonthly.csv`."
    )
    st.stop()
except Exception as exc:
  st.error(f"Error loading dataset: {exc}")
  st.stop()

diag_df = compute_diagnostics(df)
horizon = st.sidebar.slider("Forecast Horizon (Months)", 1, 6, 3)
future_df, mae = train_and_forecast(df, horizon_months=horizon)

# Top Summary KPIs
pareto_80_count = int((diag_df["pareto_cum_pct"] <= 80.0).sum())
pareto_80_count = max(pareto_80_count, 1)
most_volatile = diag_df.sort_values("volatility_cv_pct", ascending=False).iloc[
    0
]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Consumed Volume", f"{df['quantity'].sum():,.1f}")
k2.metric(
    "Core 80% Pareto Group", f"{pareto_80_count} of {len(diag_df)} products"
)
k3.metric(
    "Highest Volatility",
    f"{most_volatile['category']} ({most_volatile['volatility_cv_pct']}%)",
)
k4.metric("Forecast Test MAE", f"+/- {mae:.2f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Pareto & Volatility Diagnostics",
    "2. Product Trend & Seasonality",
    "3. Cross-Category Correlation",
    "4. Demand Forecast & Data",
])

with tab1:
  st.subheader("Pareto (80/20) Volume Share & Volatility Breakdown")
  st.markdown(
      "Identifies which medicine products drive the majority of total volume"
      " (`Pareto Cumulative %`) and which swing sharply month-to-month"
      " (`Volatility CV %`)."
  )

  col_a, col_b = st.columns(2)
  with col_a:
    st.markdown("**Total Volume by Medicine Product**")
    st.bar_chart(
        diag_df.set_index("medicine_product")["total_qty"], use_container_width=True
    )
  with col_b:
    st.markdown("**Monthly Volatility (CV %) by Medicine Product**")
    st.bar_chart(
        diag_df.set_index("medicine_product")["volatility_cv_pct"],
        use_container_width=True,
    )

  st.dataframe(diag_df, use_container_width=True)

with tab2:
  st.subheader("Particular Medicine Product — Trend & Seasonal Index")
  products = sorted(df["medicine_product"].unique())
  selected_prod = st.selectbox("Select Medicine Product", options=products)

  prod_hist = df[df["medicine_product"] == selected_prod].sort_values("date")
  prod_fut = (
      future_df[future_df["medicine_product"] == selected_prod].sort_values(
          "year_month"
      )
      if not future_df.empty
      else pd.DataFrame()
  )

  hist_chart = prod_hist[["year_month", "quantity", "rolling_3m_avg"]].rename(
      columns={
          "quantity": "Actual Consumption",
          "rolling_3m_avg": "3-Month Rolling Avg",
      }
  )
  if not prod_fut.empty:
    fut_chart = prod_fut[["year_month", "predicted_qty"]].rename(
        columns={"predicted_qty": "Predicted Demand"}
    )
    merged_chart = (
        pd.merge(hist_chart, fut_chart, on="year_month", how="outer")
        .sort_values("year_month")
        .set_index("year_month")
    )
  else:
    merged_chart = hist_chart.set_index("year_month")

  st.line_chart(merged_chart, use_container_width=True)

  st.markdown(
      "**Seasonal Index by Month** (`1.00` = average month; `> 1.00` = peak"
      " month)"
  )
  seasonal_df = compute_seasonal_profile(df, selected_prod)
  st.bar_chart(
      seasonal_df.set_index("month_label")["seasonal_index"],
      use_container_width=True,
  )
  st.dataframe(seasonal_df, use_container_width=True)

with tab3:
  st.subheader("Cross-Category Consumption Correlation")
  st.markdown(
      "Values near `+1.0` mean two medicine groups tend to rise and fall"
      " together over time."
  )
  corr_df = compute_correlation_matrix(df)
  st.dataframe(corr_df.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

with tab4:
  st.subheader("Multi-Month Forecast & Cleaned Dataset")
  if not future_df.empty:
    st.dataframe(
        future_df.sort_values(
            ["year_month", "predicted_qty"], ascending=[True, False]
        ),
        use_container_width=True,
    )
  else:
    st.info("Not enough historical records to generate multi-month forecasts.")

  st.markdown("**Cleaned Historical Records**")
  st.dataframe(df.tail(50), use_container_width=True)

  st.download_button(
      label="Download Cleaned Dataset (CSV)",
      data=df.to_csv(index=False).encode("utf-8"),
      file_name="medicine_utilization_cleaned.csv",
      mime="text/csv",
  )
