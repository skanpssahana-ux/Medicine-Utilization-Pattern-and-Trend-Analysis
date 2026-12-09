from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import streamlit as st

st.set_page_config(
    page_title="Medicine Utilization Pattern & Diagnostic Analysis",
    page_icon="💊",
    layout="wide",
)


def _detect_date_column(df: pd.DataFrame) -> str | None:
    """Finds a date or month column if present."""
    candidates = ["Datum", "datum", "Date", "date", "Month", "month", "DS", "ds"]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _get_medicine_columns(df: pd.DataFrame, date_col: str | None) -> list[str]:
    """Extracts numeric medicine columns excluding helper or time columns."""
    exclude = {
        date_col,
        "Year",
        "year",
        "Month_Num",
        "month_num",
        "Quarter",
        "quarter",
        "Total",
        "total",
    }
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in exclude and df[c].fillna(0).sum() > 0]


@st.cache_data
def load_dataset(uploaded_file) -> pd.DataFrame:
    """Loads uploaded CSV or falls back to local salesmonthly.csv if present."""
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        local_candidates = [Path("salesmonthly.csv"), Path("data/salesmonthly.csv")]
        found_path = next((p for p in local_candidates if p.exists()), None)
        if found_path is None:
            return pd.DataFrame()
        raw_df = pd.read_csv(found_path)

    df = raw_df.copy()
    date_col = _detect_date_column(df)
    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
        if date_col != "Datum":
            df = df.rename(columns={date_col: "Datum"})

    med_cols = _get_medicine_columns(df, "Datum" if "Datum" in df.columns else None)
    for col in med_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def _classify_abc(share_series: pd.Series) -> pd.Series:
    """Classifies items into A (top 80%), B (next 15%), C (remaining 5%)."""
    sorted_shares = share_series.sort_values(ascending=False)
    cum_share = sorted_shares.cumsum()
    labels: dict[str, str] = {}
    for med, c_val in cum_share.items():
        if c_val <= 0.80:
            labels[med] = "A"
        elif c_val <= 0.95:
            labels[med] = "B"
        else:
            labels[med] = "C"
    return pd.Series(labels)


def _classify_xyz(cv_series: pd.Series) -> pd.Series:
    """Classifies demand variability using Coefficient of Variation (CV = std / mean)."""
    labels: dict[str, str] = {}
    for med, cv in cv_series.items():
        if pd.isna(cv):
            labels[med] = "Z"
        elif cv < 0.50:
            labels[med] = "X"
        elif cv <= 1.00:
            labels[med] = "Y"
        else:
            labels[med] = "Z"
    return pd.Series(labels)


def _action_recommendation(abc_xyz: str) -> str:
    """Returns prescriptive inventory rule for an ABC-XYZ code."""
    rules = {
        "AX": "High volume & steady: Auto-reorder with tight safety stock (15–20%).",
        "AY": "High volume & seasonal spikes: Keep 30% buffer before peak months.",
        "AZ": "High volume & erratic: Frequent review + dynamic buffer (35–40%).",
        "BX": "Moderate & steady: Standard periodic replenishment cycle.",
        "BY": "Moderate & variable: Monitor monthly trend & keep 20–25% buffer.",
        "BZ": "Moderate & spiky: Order cautiously; verify outbreak/campaign triggers.",
        "CX": "Low volume & steady: Batch order infrequently to reduce handling cost.",
        "CY": "Low volume & variable: Keep minimal stock; order on threshold.",
        "CZ": "Low volume & irregular: Strict on-demand / low-stock to prevent expiry.",
    }
    return rules.get(abc_xyz, "Review demand pattern and set custom reorder point.")


def detect_anomalies(
    df: pd.DataFrame, med_col: str, has_date: bool, z_threshold: float = 2.0
) -> pd.DataFrame:
    """Detects statistical spikes and drops using Z-score relative to historical mean/std."""
    series = df[med_col].astype(float)
    mean_val = float(series.mean())
    std_val = float(series.std())

    if std_val == 0 or np.isnan(std_val):
        return pd.DataFrame(columns=["Period", "Volume", "Z-Score", "Anomaly Type"])

    z_scores = (series - mean_val) / std_val
    periods = (
        df["Datum"].dt.strftime("%Y-%m")
        if has_date
        else [f"Row {i + 1}" for i in range(len(series))]
    )

    records = []
    for p, val, z in zip(periods, series.values, z_scores.values):
        if abs(z) >= z_threshold:
            records.append({
                "Period": p,
                "Volume": round(float(val), 1),
                "Z-Score": round(float(z), 2),
                "Anomaly Type": "Spike (+Anomaly)" if z > 0 else "Drop (-Anomaly)",
            })

    return pd.DataFrame(records)


def forecast_with_baseline_and_band(
    series: pd.Series, horizon_months: int = 3
) -> dict[str, object]:
    """
    Compares RandomForestRegressor against a 3-Month Rolling Baseline
    and computes a growing confidence range (Lower - Upper band).
    """
    clean = series.astype(float).reset_index(drop=True)
    n = len(clean)
    if n < 4:
        last_val = float(clean.iloc[-1]) if n > 0 else 0.0
        rf_fc = [round(last_val, 2)] * horizon_months
        base_fc = [round(last_val, 2)] * horizon_months
        spread = max(5.0, last_val * 0.15)
        low_fc = [round(max(0.0, v - spread), 2) for v in rf_fc]
        high_fc = [round(v + spread, 2) for v in rf_fc]
        return {
            "rf_forecast": rf_fc,
            "baseline_forecast": base_fc,
            "lower_band": low_fc,
            "upper_band": high_fc,
            "rf_mae": None,
            "base_mae": None,
        }

    lags = min(3, n - 1)
    rows = []
    targets = []
    for idx in range(lags, n):
        rows.append([clean.iloc[idx - k] for k in range(1, lags + 1)])
        targets.append(clean.iloc[idx])

    X_train = np.array(rows)
    y_train = np.array(targets)

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    rf_mae: float | None = None
    base_mae: float | None = None
    band_unit = max(5.0, float(clean.std()) * 0.25)

    split = max(2, int(len(X_train) * 0.8))
    if split < len(X_train):
        val_model = RandomForestRegressor(n_estimators=150, random_state=42)
        val_model.fit(X_train[:split], y_train[:split])
        rf_preds_val = val_model.predict(X_train[split:])
        # Baseline validation prediction = mean of lag features in X_train[split:]
        base_preds_val = np.mean(X_train[split:], axis=1)

        rf_mae = float(mean_absolute_error(y_train[split:], rf_preds_val))
        base_mae = float(mean_absolute_error(y_train[split:], base_preds_val))
        band_unit = max(rf_mae, 1.0)

    # Multi-step RF forecast
    history_rf = list(clean.values)
    rf_fc: list[float] = []
    for _ in range(horizon_months):
        feat = np.array([[history_rf[-k] for k in range(1, lags + 1)]])
        pred_next = max(0.0, float(model.predict(feat)[0]))
        rf_fc.append(round(pred_next, 2))
        history_rf.append(pred_next)

    # Multi-step 3-month rolling baseline forecast
    history_base = list(clean.values)
    base_fc: list[float] = []
    for _ in range(horizon_months):
        window_mean = float(np.mean(history_base[-3:]))
        val = max(0.0, window_mean)
        base_fc.append(round(val, 2))
        history_base.append(val)

    # Confidence band widens slightly across future steps (sqrt scaling)
    low_fc: list[float] = []
    high_fc: list[float] = []
    for step_idx, val in enumerate(rf_fc, start=1):
        margin = band_unit * np.sqrt(step_idx)
        low_fc.append(round(max(0.0, val - margin), 2))
        high_fc.append(round(val + margin, 2))

    return {
        "rf_forecast": rf_fc,
        "baseline_forecast": base_fc,
        "lower_band": low_fc,
        "upper_band": high_fc,
        "rf_mae": rf_mae,
        "base_mae": base_mae,
    }


# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.title("💊 Medicine Utilization Pattern & Diagnostic Analysis")
st.caption(
    "Trend diagnostics, anomaly detection, RF vs. baseline model comparison with confidence band, "
    "and decision intelligence (ABC-XYZ, What-If Simulator, Per-Medicine Override & CSV Export)."
)

with st.sidebar:
    st.header("Data & Model Settings")
    uploaded_csv = st.file_uploader("Upload salesmonthly.csv", type=["csv"])
    forecast_horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=6, value=3)
    z_thresh = st.slider("Anomaly Z-Score Threshold (±σ)", min_value=1.5, max_value=3.0, value=2.0, step=0.25)

df = load_dataset(uploaded_csv)

if df.empty:
    st.info("Please upload **salesmonthly.csv** using the sidebar uploader to begin analysis.")
    st.stop()

has_date = "Datum" in df.columns
med_cols = _get_medicine_columns(df, "Datum" if has_date else None)

if not med_cols:
    st.error("No numeric medicine columns with positive values were found in the dataset.")
    st.stop()

with st.sidebar:
    selected_med = st.selectbox("Focus Medicine (Tabs 1 & 2)", options=med_cols)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Trend, Anomalies & Forecast",
    "2. Seasonality & Patterns",
    "3. Cross-Category Correlation",
    "4. Multi-Month Forecast & Data",
    "5. Inventory Risk, Simulator & Export",
])

# ---------------------------------------------------------
# TAB 1: TREND, ANOMALIES, MODEL COMPARISON & CONFIDENCE BAND
# ---------------------------------------------------------
with tab1:
    st.subheader(f"Trend, Anomalies & Forecast — {selected_med}")
    x_axis = df["Datum"] if has_date else df.index
    y_series = df[selected_med]

    mom_pct = y_series.pct_change() * 100.0
    roll_3m = y_series.rolling(window=3, min_periods=1).mean()
    fc_pack = forecast_with_baseline_and_band(y_series, horizon_months=forecast_horizon)
    anomalies_df = detect_anomalies(df, selected_med, has_date, z_threshold=z_thresh)

    rf_fc = fc_pack["rf_forecast"]
    base_fc = fc_pack["baseline_forecast"]
    low_fc = fc_pack["lower_band"]
    high_fc = fc_pack["upper_band"]
    rf_mae = fc_pack["rf_mae"]
    base_mae = fc_pack["base_mae"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest Month Volume", f"{y_series.iloc[-1]:,.1f}")
    latest_mom = mom_pct.iloc[-1]
    m2.metric("Latest MoM Change", "N/A" if pd.isna(latest_mom) else f"{latest_mom:+.1f}%")
    m3.metric("RF MAE vs. Baseline MAE", (
        "N/A"
        if rf_mae is None or base_mae is None
        else f"{rf_mae:,.1f} vs {base_mae:,.1f}"
    ))
    m4.metric("Detected Anomalies", f"{len(anomalies_df)}")

    # Build combined historical + forecast + confidence band chart
    fig_comb = go.Figure()

    fig_comb.add_trace(
        go.Scatter(
            x=x_axis,
            y=y_series.values,
            mode="lines+markers",
            name="Actual Volume",
        )
    )
    fig_comb.add_trace(
        go.Scatter(
            x=x_axis,
            y=roll_3m.values,
            mode="lines",
            name="3M Rolling Avg",
            line={"dash": "dot"},
        )
    )

    if not anomalies_df.empty:
        anom_mask = pd.Series(False, index=df.index)
        period_labels = (
            df["Datum"].dt.strftime("%Y-%m")
            if has_date
            else pd.Series([f"Row {i + 1}" for i in range(len(df))], index=df.index)
        )
        anom_mask = period_labels.isin(anomalies_df["Period"])
        fig_comb.add_trace(
            go.Scatter(
                x=df.loc[anom_mask, "Datum"] if has_date else df.index[anom_mask],
                y=df.loc[anom_mask, selected_med],
                mode="markers",
                name=f"Anomaly (|Z| >= {z_thresh})",
                marker={"size": 11, "symbol": "diamond", "color": "#E53935"},
            )
        )

    # Future step labels
    if has_date and len(df["Datum"]) > 0:
        last_dt = df["Datum"].iloc[-1]
        future_x = [last_dt + pd.DateOffset(months=i) for i in range(1, forecast_horizon + 1)]
    else:
        future_x = [f"Month +{i}" for i in range(1, forecast_horizon + 1)]

    # Shaded confidence band
    fig_comb.add_trace(
        go.Scatter(
            x=list(future_x) + list(reversed(list(future_x))),
            y=list(high_fc) + list(reversed(list(low_fc))),
            fill="toself",
            fillcolor="rgba(25, 118, 210, 0.16)",
            line={"color": "rgba(255,255,255,0)"},
            name="Confidence Band (Lower–Upper)",
        )
    )
    fig_comb.add_trace(
        go.Scatter(
            x=future_x,
            y=rf_fc,
            mode="lines+markers",
            name="RF Forecast",
            line={"color": "#1565C0", "width": 3},
        )
    )
    fig_comb.add_trace(
        go.Scatter(
            x=future_x,
            y=base_fc,
            mode="lines+markers",
            name="3M Baseline Forecast",
            line={"color": "#FB8C00", "dash": "dash"},
        )
    )

    fig_comb.update_layout(
        height=400,
        title=f"{selected_med} — Historical Trend, Anomalies & Multi-Model Forecast",
        xaxis_title="Period",
        yaxis_title="Utilization Volume",
    )
    st.plotly_chart(fig_comb, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"**Forecast Comparison & Confidence Range ({selected_med}):**")
        fc_comp_df = pd.DataFrame({
            "Step": [f"Month +{i}" for i in range(1, forecast_horizon + 1)],
            "RF Forecast": rf_fc,
            "3M Baseline": base_fc,
            "Lower Band": low_fc,
            "Upper Band": high_fc,
        })
        st.dataframe(fc_comp_df, hide_index=True, width="stretch")

    with c_right:
        st.markdown(f"**Detected Anomalies (|Z| >= {z_thresh}):**")
        if anomalies_df.empty:
            st.info("No extreme anomalies detected at the current Z-score threshold.")
        else:
            st.dataframe(anomalies_df, hide_index=True, width="stretch")

# ---------------------------------------------------------
# TAB 2: SEASONALITY & PATTERNS
# ---------------------------------------------------------
with tab2:
    st.subheader(f"Seasonality & Monthly Pattern — {selected_med}")
    if has_date:
        season_df = df.copy()
        season_df["Month_Name"] = season_df["Datum"].dt.strftime("%b")
        season_df["Month_Num"] = season_df["Datum"].dt.month
        monthly_avg = (
            season_df.groupby(["Month_Num", "Month_Name"], as_index=False)[selected_med]
            .mean()
            .sort_values("Month_Num")
        )
        fig_season = px.bar(
            monthly_avg,
            x="Month_Name",
            y=selected_med,
            title=f"Average Utilization by Calendar Month ({selected_med})",
        )
        fig_season.update_layout(height=380)
        st.plotly_chart(fig_season, width="stretch")
    else:
        st.warning("No date column (`Datum`) found for calendar seasonality breakdown.")

# ---------------------------------------------------------
# TAB 3: CROSS-CATEGORY CORRELATION
# ---------------------------------------------------------
with tab3:
    st.subheader("Cross-Category Utilization Correlation")
    if len(med_cols) >= 2:
        corr_df = df[med_cols].corr().round(2)
        fig_corr = px.imshow(
            corr_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Medicine-to-Medicine Correlation Matrix",
        )
        fig_corr.update_layout(height=420)
        st.plotly_chart(fig_corr, width="stretch")
        st.dataframe(corr_df, width="stretch")
    else:
        st.info("At least two medicine columns are needed to compute correlation.")

# ---------------------------------------------------------
# TAB 4: MULTI-MONTH FORECAST & CLEANED DATASET
# ---------------------------------------------------------
with tab4:
    st.subheader("Multi-Month Forecast & Cleaned Dataset")
    all_forecasts: dict[str, list[float]] = {}
    for col in med_cols:
        pack = forecast_with_baseline_and_band(df[col], horizon_months=forecast_horizon)
        all_forecasts[col] = pack["rf_forecast"]  # type: ignore[assignment]

    forecast_summary = pd.DataFrame(
        all_forecasts,
        index=[f"Month +{i}" for i in range(1, forecast_horizon + 1)],
    )
    forecast_summary.index.name = "Forecast Step"
    st.dataframe(forecast_summary, width="stretch")

    st.markdown("### Cleaned Dataset Preview")
    st.dataframe(df.tail(24), width="stretch", hide_index=True)

# ---------------------------------------------------------
# TAB 5: INVENTORY RISK, SIMULATOR, OVERRIDE & CSV EXPORT
# ---------------------------------------------------------
with tab5:
    st.subheader("5. Inventory Risk, What-If Simulator & Executive Export")
    st.caption(
        "Prescriptive decision layer: test outbreak/supply shocks, classify ABC-XYZ risk, "
        "override individual medicine stock/cost, and export the action report."
    )

    st.markdown("### A. What-If Outbreak & Supply Chain Simulator")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        scenario_preset = st.selectbox(
            "Scenario Preset",
            options=[
                "Normal Baseline (0% Surge)",
                "Monsoon / Flu Surge (+35%)",
                "Severe Outbreak (+65%)",
                "Post-Season Dip (-20%)",
            ],
        )

    preset_surge_map = {
        "Normal Baseline (0% Surge)": 0,
        "Monsoon / Flu Surge (+35%)": 35,
        "Severe Outbreak (+65%)": 65,
        "Post-Season Dip (-20%)": -20,
    }
    default_surge = preset_surge_map[scenario_preset]

    with c2:
        surge_pct = st.slider(
            "Demand Surge / Shift (%)",
            min_value=-50,
            max_value=150,
            value=default_surge,
            step=5,
        )

    with c3:
        stock_months_cover = st.slider(
            "Default Stock Cover (Months of Normal Demand)",
            min_value=0.5,
            max_value=6.0,
            value=2.0,
            step=0.5,
        )

    with c4:
        supplier_delay_days = st.slider(
            "Supplier Lead-Time Delay (Days)",
            min_value=0,
            max_value=45,
            value=7,
            step=1,
        )

    recent_df = df.tail(12) if len(df) >= 12 else df
    total_vol = recent_df[med_cols].sum()
    grand_total = float(total_vol.sum())
    vol_share = total_vol / grand_total if grand_total > 0 else total_vol * 0.0

    mean_monthly = recent_df[med_cols].mean()
    std_monthly = recent_df[med_cols].std().fillna(0.0)
    cv_series = pd.Series(
        np.where(mean_monthly > 0, std_monthly / mean_monthly, 0.0),
        index=med_cols,
    )

    abc_labels = _classify_abc(vol_share)
    xyz_labels = _classify_xyz(cv_series)

    with st.expander("B. Financial, Expiry & Per-Medicine Stock/Cost Override (₹)", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            default_unit_price_inr = st.number_input(
                "Default Cost per Unit / Pack (₹)",
                min_value=1.0,
                max_value=10000.0,
                value=120.0,
                step=10.0,
            )
        with f2:
            shelf_life_months = st.slider(
                "Average Remaining Shelf Life (Months)",
                min_value=2,
                max_value=24,
                value=6,
                step=1,
            )
        with f3:
            expiry_risk_factor = st.slider(
                "Excess Stock Expiry Rate (%)",
                min_value=10,
                max_value=100,
                value=50,
                step=5,
            )

        st.markdown("**Per-Medicine Custom Override:**")
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            override_med = st.selectbox("Select Medicine to Override", options=med_cols)
        with o2:
            enable_override = st.checkbox("Apply Custom Stock & Price", value=False)
        with o3:
            custom_stock_units = st.number_input(
                "Custom Current Stock (Units)",
                min_value=0.0,
                max_value=1000000.0,
                value=float(round(mean_monthly[override_med] * stock_months_cover, 1)),
                step=50.0,
            )
        with o4:
            custom_price_inr = st.number_input(
                "Custom Unit Price (₹)",
                min_value=1.0,
                max_value=50000.0,
                value=float(default_unit_price_inr),
                step=10.0,
            )

    surge_multiplier = 1.0 + (surge_pct / 100.0)
    simulated_monthly_demand = mean_monthly * surge_multiplier
    current_stock_series = (mean_monthly * stock_months_cover).copy()
    unit_price_series = pd.Series(float(default_unit_price_inr), index=med_cols)

    if enable_override:
        current_stock_series[override_med] = float(custom_stock_units)
        unit_price_series[override_med] = float(custom_price_inr)

    days_of_cover_series = pd.Series(
        np.round(
            np.where(
                simulated_monthly_demand > 0,
                (current_stock_series / simulated_monthly_demand) * 30.0,
                999.0,
            ),
            1,
        ),
        index=med_cols,
    )

    risk_threshold_days = supplier_delay_days + 7
    stockout_flag = np.where(
        days_of_cover_series <= risk_threshold_days,
        "High Stock-Out Risk",
        np.where(
            days_of_cover_series <= risk_threshold_days + 10,
            "Watchlist",
            "Healthy",
        ),
    )

    proj_3m_demand = simulated_monthly_demand * 3.0
    max_absorbable_before_expiry = simulated_monthly_demand * shelf_life_months
    excess_units_at_risk = np.maximum(
        0.0,
        (current_stock_series - max_absorbable_before_expiry) * (expiry_risk_factor / 100.0),
    )
    estimated_expiry_loss_inr = np.round(excess_units_at_risk * unit_price_series, 2)

    summary_df = pd.DataFrame({
        "Medicine": med_cols,
        "12M Total Units": np.round(total_vol.values, 1),
        "Volume Share (%)": np.round(vol_share.values * 100.0, 2),
        "CV (Volatility)": np.round(cv_series.values, 2),
        "ABC": [abc_labels.get(m, "C") for m in med_cols],
        "XYZ": [xyz_labels.get(m, "Z") for m in med_cols],
    })
    summary_df["ABC-XYZ"] = summary_df["ABC"] + summary_df["XYZ"]
    summary_df["Simulated Monthly Demand"] = np.round(
        [simulated_monthly_demand[m] for m in med_cols], 1
    )
    summary_df["3M Simulated Demand"] = np.round([proj_3m_demand[m] for m in med_cols], 1)
    summary_df["Current Stock (Units)"] = np.round(
        [current_stock_series[m] for m in med_cols], 1
    )
    summary_df["Days of Cover"] = [days_of_cover_series[m] for m in med_cols]
    summary_df["Stock Status"] = stockout_flag
    summary_df["Est. Expiry Loss (₹)"] = [estimated_expiry_loss_inr[m] for m in med_cols]
    summary_df["Recommended Action"] = summary_df["ABC-XYZ"].map(_action_recommendation)

    summary_df = summary_df.sort_values(
        by=["12M Total Units", "Est. Expiry Loss (₹)"],
        ascending=[False, False],
    ).reset_index(drop=True)

    high_risk_count = int((summary_df["Stock Status"] == "High Stock-Out Risk").sum())
    watchlist_count = int((summary_df["Stock Status"] == "Watchlist").sum())
    total_expiry_loss_inr = float(summary_df["Est. Expiry Loss (₹)"].sum())
    top_risk_meds = summary_df[summary_df["Stock Status"] == "High Stock-Out Risk"][
        "Medicine"
    ].tolist()
    top_vol_med = summary_df.iloc[0]["Medicine"]
    most_volatile_row = summary_df.sort_values("CV (Volatility)", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated Demand Shift", f"{surge_pct:+d}%")
    k2.metric("High Stock-Out Risk SKUs", f"{high_risk_count} / {len(med_cols)}")
    k3.metric("Watchlist SKUs", f"{watchlist_count}")
    k4.metric("Est. Expiry Loss Exposure", f"₹{total_expiry_loss_inr:,.0f}")

    # Executive Action Brief + One-Click CSV Download
    st.markdown("### C. Executive Action Brief & Report Export")
    exec_col, dl_col = st.columns([3, 1])

    with exec_col:
        risk_text = (
            f"Immediate reorder needed for **{', '.join(top_risk_meds[:4])}** "
            f"(cover <= {risk_threshold_days} days)."
            if top_risk_meds
            else "No immediate stock-out breaches under current assumptions."
        )
        st.info(
            f"- **Dominant Volume Driver:** **{top_vol_med}** leads 12-month utilization.\n"
            f"- **Highest Demand Volatility:** **{most_volatile_row['Medicine']}** "
            f"(CV = {most_volatile_row['CV (Volatility)']}, Class {most_volatile_row['ABC-XYZ']}).\n"
            f"- **Stock-Out Status ({surge_pct:+d}% shift, {supplier_delay_days}d delay):** {risk_text}\n"
            f"- **Financial Expiry Exposure:** Estimated **₹{total_expiry_loss_inr:,.0f}** across "
            f"{shelf_life_months}-month remaining shelf life."
        )

    with dl_col:
        csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Risk Report (CSV)",
            data=csv_bytes,
            file_name="medicine_inventory_risk_report.csv",
            mime="text/csv",
            width="stretch",
        )

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("#### Days of Stock Cover vs. Risk Threshold")
        fig_cover = px.bar(
            summary_df,
            x="Medicine",
            y="Days of Cover",
            color="Stock Status",
            color_discrete_map={
                "High Stock-Out Risk": "#E53935",
                "Watchlist": "#FB8C00",
                "Healthy": "#2E7D32",
            },
            hover_data=["ABC-XYZ", "Simulated Monthly Demand", "Current Stock (Units)"],
        )
        fig_cover.add_hline(
            y=risk_threshold_days,
            line_dash="dash",
            line_color="#B71C1C",
            annotation_text=f"Risk Threshold ({risk_threshold_days}d)",
        )
        fig_cover.update_layout(height=360, xaxis_title="Medicine", yaxis_title="Days of Cover")
        st.plotly_chart(fig_cover, width="stretch")

    with v2:
        st.markdown("#### ABC-XYZ Matrix Distribution")
        matrix_counts = (
            summary_df.groupby(["ABC", "XYZ"]).size().reset_index(name="Medicine Count")
        )
        fig_matrix = px.density_heatmap(
            matrix_counts,
            x="XYZ",
            y="ABC",
            z="Medicine Count",
            text_auto=True,
            color_continuous_scale="Blues",
            category_orders={"ABC": ["A", "B", "C"], "XYZ": ["X", "Y", "Z"]},
        )
        fig_matrix.update_layout(height=360)
        st.plotly_chart(fig_matrix, width="stretch")

    st.markdown("#### Prescriptive Inventory & Expiry Risk Table")
    filter_status = st.multiselect(
        "Filter by Stock Status",
        options=["High Stock-Out Risk", "Watchlist", "Healthy"],
        default=["High Stock-Out Risk", "Watchlist", "Healthy"],
    )
    filtered_df = summary_df[summary_df["Stock Status"].isin(filter_status)]

    st.dataframe(
        filtered_df[[
            "Medicine",
            "ABC-XYZ",
            "CV (Volatility)",
            "Simulated Monthly Demand",
            "3M Simulated Demand",
            "Days of Cover",
            "Stock Status",
            "Est. Expiry Loss (₹)",
            "Recommended Action",
        ]],
        width="stretch",
        hide_index=True,
    )
    
