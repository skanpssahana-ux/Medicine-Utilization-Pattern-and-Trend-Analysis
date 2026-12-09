import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _detect_date_column(df: pd.DataFrame) -> str | None:
    """Finds a date/month column if present in the uploaded dataset."""
    candidates = ["Datum", "datum", "Date", "date", "Month", "month", "DS", "ds"]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _get_medicine_columns(df: pd.DataFrame, date_col: str | None) -> list[str]:
    """Extracts numeric medicine columns excluding helper/time columns."""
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
    med_cols = [c for c in numeric_cols if c not in exclude and df[c].sum() > 0]
    return med_cols


def _classify_abc(share_series: pd.Series) -> pd.Series:
    """Classifies medicines into A (top 80% cumulative), B (next 15%), C (rest)."""
    sorted_shares = share_series.sort_values(ascending=False)
    cum_share = sorted_shares.cumsum()

    labels = {}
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
    labels = {}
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
    """Provides prescriptive inventory action based on ABC-XYZ code."""
    rules = {
        "AX": "High volume & steady: Auto-reorder with tight safety stock (15–20%).",
        "AY": "High volume & seasonal spikes: Keep 30% buffer before peak months.",
        "AZ": "High volume & erratic: Frequent review + dynamic safety stock (35–40%).",
        "BX": "Moderate & steady: Standard periodic replenishment cycle.",
        "BY": "Moderate & variable: Monitor monthly trend & keep 20–25% buffer.",
        "BZ": "Moderate & spiky: Order cautiously; verify outbreak/campaign triggers.",
        "CX": "Low volume & steady: Batch order infrequently to reduce handling cost.",
        "CY": "Low volume & variable: Keep minimal stock; order on threshold.",
        "CZ": "Low volume & irregular: Strict on-demand / low-stock to prevent expiry.",
    }
    return rules.get(abc_xyz, "Review demand pattern and set custom reorder point.")


def render_tab5_risk_simulator(df: pd.DataFrame) -> None:
    """Renders Tab 5: ABC-XYZ Matrix, What-If Outbreak Simulator, and Expiry Loss Calculator."""
    st.subheader("5. Inventory Risk, What-If Simulator & Expiry Loss")
    st.caption(
        "Upgrade beyond static forecasting: test outbreak/supply shocks, classify ABC-XYZ risk, "
        "and estimate financial expiry exposure in ₹."
    )

    if df is None or df.empty:
        st.warning("Please upload or load a valid medicine utilization dataset first.")
        return

    work_df = df.copy()
    date_col = _detect_date_column(work_df)
    if date_col is not None:
        work_df[date_col] = pd.to_datetime(work_df[date_col], errors="coerce")
        work_df = work_df.dropna(subset=[date_col]).sort_values(date_col)

    med_cols = _get_medicine_columns(work_df, date_col)
    if not med_cols:
        st.error("No numeric medicine columns with positive utilization were found.")
        return

    # ---------------------------------------------------------
    # SECTION A: WHAT-IF OUTBREAK & SUPPLY SHOCK CONTROLS
    # ---------------------------------------------------------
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
            "Current Stock Available (Months of Normal Demand)",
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

    # ---------------------------------------------------------
    # SECTION B: EXPIRY & COST ASSUMPTIONS (IN ₹)
    # ---------------------------------------------------------
    with st.expander("Financial & Expiry Parameters (₹ Assumptions)", expanded=False):
        f1, f2, f3 = st.columns(3)
        with f1:
            avg_unit_price_inr = st.number_input(
                "Avg. Cost per Unit / Pack (₹)",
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

    # ---------------------------------------------------------
    # CORE ANALYTICS: ABC-XYZ + WHAT-IF + EXPIRY LOSS
    # ---------------------------------------------------------
    # Use last 12 months (or all rows if fewer) for recent baseline & volatility
    recent_df = work_df.tail(12) if len(work_df) >= 12 else work_df

    total_vol = recent_df[med_cols].sum()
    grand_total = total_vol.sum()
    vol_share = total_vol / grand_total if grand_total > 0 else total_vol * 0

    mean_monthly = recent_df[med_cols].mean()
    std_monthly = recent_df[med_cols].std().fillna(0.0)
    cv_series = np.where(mean_monthly > 0, std_monthly / mean_monthly, 0.0)
    cv_series = pd.Series(cv_series, index=med_cols)

    abc_labels = _classify_abc(vol_share)
    xyz_labels = _classify_xyz(cv_series)

    surge_multiplier = 1.0 + (surge_pct / 100.0)
    simulated_monthly_demand = mean_monthly * surge_multiplier

    # Effective stock in units based on baseline monthly demand * cover months
    current_stock_units = mean_monthly * stock_months_cover

    # Effective days of cover under simulated demand (assuming 30 days/month)
    days_of_cover = np.where(
        simulated_monthly_demand > 0,
        (current_stock_units / simulated_monthly_demand) * 30.0,
        999.0,
    )
    days_of_cover_series = pd.Series(np.round(days_of_cover, 1), index=med_cols)

    # Stock-out risk if days of cover <= supplier delay + 7-day safety buffer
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

    # 3-month projected demand under simulation
    proj_3m_demand = simulated_monthly_demand * 3.0

    # Max usable demand before expiry window closes (shelf_life_months * simulated_monthly_demand)
    max_absorbable_before_expiry = simulated_monthly_demand * shelf_life_months
    excess_units_at_risk = np.maximum(
        0.0, (current_stock_units - max_absorbable_before_expiry) * (expiry_risk_factor / 100.0)
    )
    estimated_expiry_loss_inr = np.round(excess_units_at_risk * avg_unit_price_inr, 2)

    summary_df = pd.DataFrame(
        {
            "Medicine": med_cols,
            "12M Total Units": np.round(total_vol.values, 1),
            "Volume Share (%)": np.round(vol_share.values * 100, 2),
            "CV (Volatility)": np.round(cv_series.values, 2),
            "ABC": [abc_labels.get(m, "C") for m in med_cols],
            "XYZ": [xyz_labels.get(m, "Z") for m in med_cols],
        }
    )
    summary_df["ABC-XYZ"] = summary_df["ABC"] + summary_df["XYZ"]
    summary_df["Simulated Monthly Demand"] = np.round(
        [simulated_monthly_demand[m] for m in med_cols], 1
    )
    summary_df["3M Simulated Demand"] = np.round([proj_3m_demand[m] for m in med_cols], 1)
    summary_df["Current Stock (Units)"] = np.round(
        [current_stock_units[m] for m in med_cols], 1
    )
    summary_df["Days of Cover"] = [days_of_cover_series[m] for m in med_cols]
    summary_df["Stock Status"] = stockout_flag
    summary_df["Est. Expiry Loss (₹)"] = [estimated_expiry_loss_inr[m] for m in med_cols]
    summary_df["Recommended Action"] = summary_df["ABC-XYZ"].map(_action_recommendation)

    summary_df = summary_df.sort_values(
        by=["12M Total Units", "Est. Expiry Loss (₹)"], ascending=[False, False]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # TOP KPI CARDS
    # ---------------------------------------------------------
    high_risk_count = int((summary_df["Stock Status"] == "High Stock-Out Risk").sum())
    watchlist_count = int((summary_df["Stock Status"] == "Watchlist").sum())
    total_expiry_loss_inr = float(summary_df["Est. Expiry Loss (₹)"].sum())
    top_risk_meds = summary_df[summary_df["Stock Status"] == "High Stock-Out Risk"][
        "Medicine"
    ].tolist()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated Demand Shift", f"{surge_pct:+d}%")
    k2.metric("High Stock-Out Risk SKUs", f"{high_risk_count} / {len(med_cols)}")
    k3.metric("Watchlist SKUs", f"{watchlist_count}")
    k4.metric("Est. Expiry Loss Exposure", f"₹{total_expiry_loss_inr:,.0f}")

    if top_risk_meds:
        st.error(
            f"**Immediate Reorder Alert:** Under **{surge_pct:+d}%** demand and **{supplier_delay_days} days** "
            f"supplier delay, these medicines face high stock-out risk first: **{', '.join(top_risk_meds[:5])}**."
        )
    else:
        st.success(
            f"No immediate stock-out alerts under **{surge_pct:+d}%** demand shift with "
            f"**{stock_months_cover:.1f} months** of stock cover."
        )

    # ---------------------------------------------------------
    # VISUALS: STOCK COVER & ABC-XYZ MATRIX
    # ---------------------------------------------------------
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
        st.plotly_chart(fig_cover, use_container_width=True)

    with v2:
        st.markdown("#### ABC-XYZ Matrix Distribution")
        matrix_counts = (
            summary_df.groupby(["ABC", "XYZ"])
            .size()
            .reset_index(name="Medicine Count")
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
        st.plotly_chart(fig_matrix, use_container_width=True)

    # ---------------------------------------------------------
    # PRESCRIPTIVE ACTION & EXPIRY TABLE
    # ---------------------------------------------------------
    st.markdown("#### Prescriptive Inventory & Expiry Risk Table")
    filter_status = st.multiselect(
        "Filter by Stock Status",
        options=["High Stock-Out Risk", "Watchlist", "Healthy"],
        default=["High Stock-Out Risk", "Watchlist", "Healthy"],
    )
    filtered_df = summary_df[summary_df["Stock Status"].isin(filter_status)]

    st.dataframe(
        filtered_df[
            [
                "Medicine",
                "ABC-XYZ",
                "CV (Volatility)",
                "Simulated Monthly Demand",
                "3M Simulated Demand",
                "Days of Cover",
                "Stock Status",
                "Est. Expiry Loss (₹)",
                "Recommended Action",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
