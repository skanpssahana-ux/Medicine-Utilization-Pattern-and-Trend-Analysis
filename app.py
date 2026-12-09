import numpy as np
import pandas as pd


def compute_category_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
  """Computes volume share, Pareto cumulative %, volatility (CV%),

  min/max range, and overall period growth per medicine/category.
  """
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
  summary["share_pct"] = (summary["total_qty"] / total_all * 100).round(2)
  summary["pareto_cum_pct"] = summary["share_pct"].cumsum().round(2)
  summary["std_dev"] = summary["std_dev"].fillna(0.0)
  summary["volatility_cv_pct"] = np.where(
      summary["mean_monthly"] > 0,
      (summary["std_dev"] / summary["mean_monthly"]) * 100,
      0.0,
  ).round(2)

  # Compare first half vs second half average monthly usage per category
  growth_rows = []
  for cat, grp in df.groupby("category"):
    grp_sorted = grp.sort_values("date")
    mid = len(grp_sorted) // 2
    first_half_avg = grp_sorted.iloc[:mid]["quantity"].mean() if mid > 0 else np.nan
    second_half_avg = (
        grp_sorted.iloc[mid:]["quantity"].mean()
        if len(grp_sorted) - mid > 0
        else np.nan
    )
    shift_pct = (
        ((second_half_avg - first_half_avg) / first_half_avg * 100)
        if pd.notna(first_half_avg) and first_half_avg > 0
        else 0.0
    )
    growth_rows.append({
        "category": cat,
        "first_half_avg": round(float(first_half_avg), 2)
        if pd.notna(first_half_avg)
        else 0.0,
        "second_half_avg": round(float(second_half_avg), 2)
        if pd.notna(second_half_avg)
        else 0.0,
        "half_over_half_pct": round(float(shift_pct), 2),
    })

  growth_df = pd.DataFrame(growth_rows)
  return summary.merge(growth_df, on="category", how="left")


def compute_seasonal_index(df: pd.DataFrame, category: str) -> pd.DataFrame:
  """Calculates how each calendar month (1-12) compares to the category's average.

  Index > 1.0 = above-average consumption month; < 1.0 = below-average month.
  """
  sub = df[df["category"] == category].copy()
  overall_avg = sub["quantity"].mean()

  monthly_profile = (
      sub.groupby("month", as_index=False)["quantity"]
      .agg(avg_qty="mean", total_qty="sum")
      .sort_values("month")
  )
  monthly_profile["seasonal_index"] = (
      monthly_profile["avg_qty"] / overall_avg
  ).round(2)
  monthly_profile["vs_baseline_pct"] = (
      (monthly_profile["seasonal_index"] - 1.0) * 100
  ).round(1)
  month_names = {
      1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
      7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
  }
  monthly_profile["month_name"] = monthly_profile["month"].map(month_names)
  return monthly_profile


def compute_category_correlation(df: pd.DataFrame) -> pd.DataFrame:
  """Computes correlation across medicine categories over time."""
  pivoted = df.pivot_table(
      index="year_month", columns="category", values="quantity", aggfunc="sum"
  )
  return pivoted.corr().round(2)
