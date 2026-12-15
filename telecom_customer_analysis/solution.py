"""Exploratory analysis and data manipulation of telecom customer data.

Entry point: ``explanatory_analysis(charges_data_path, personal_data_path,
plan_data_path)``, which returns a dictionary with the keys listed in the
task description.

Available packages: pandas 2.2.3, scipy 1.15.3, numpy 2.2.5.
"""

import numpy as np
import pandas as pd
from scipy import stats

TRIM_PROPORTION = 0.1  # reject 10% of the biggest and 10% of the smallest

TENURE_BINS = [0, 24, 48, 60, np.inf]
TENURE_LABELS = ["group1", "group2", "group3", "group4"]


def _to_bool(series: pd.Series) -> pd.Series:
    """Map Yes/No, True/False and 1/0 style values to booleans."""
    if series.dtype == bool:
        return series
    mapping = {"yes": True, "no": False, "true": True, "false": False,
               "1": True, "0": False}
    return series.astype(str).str.strip().str.lower().map(mapping)


def _trimmed_mean_full_column(series: pd.Series, proportion: float) -> int:
    """Drop the smallest and biggest ``proportion`` of the column, where the
    count to drop is based on the full column length (NaNs included), then
    average the remaining non-empty values and round to an integer."""
    k = int(proportion * len(series))
    values = np.sort(series.dropna().to_numpy())
    kept = values[k:len(values) - k]
    return int(round(kept.mean()))


def _pct(fraction: float) -> int:
    """Turn a fraction into a percentage rounded to the nearest integer."""
    return int(round(fraction * 100))


def explanatory_analysis(charges_data_path, personal_data_path, plan_data_path):
    charges_data = pd.read_csv(charges_data_path)
    personal_data = pd.read_csv(personal_data_path)
    plan_data = pd.read_csv(plan_data_path)

    # 2a. Trimmed average of the non-empty monthlyCharges values. The 10% cut
    # at each end is counted on the entire column, missing values included.
    monthly_charges_mean = _trimmed_mean_full_column(
        charges_data["monthlyCharges"], TRIM_PROPORTION)

    # 2b. Fill monthlyCharges with that value, then totalCharges with
    # monthlyCharges * tenure.
    charges_data_updated = charges_data.copy()
    charges_data_updated["monthlyCharges"] = charges_data_updated[
        "monthlyCharges"].fillna(monthly_charges_mean)
    charges_data_updated["totalCharges"] = charges_data_updated[
        "totalCharges"].fillna(
            charges_data_updated["monthlyCharges"] * charges_data_updated["tenure"])

    # 3. Bin tenure into (0, 24], (24, 48], (48, 60], (60, Inf).
    charges_data_updated["tenureBinned"] = pd.cut(
        charges_data_updated["tenure"], bins=TENURE_BINS,
        labels=TENURE_LABELS, right=True)

    # 4. Churn rate as a rounded percentage.
    churn_pct = _pct(_to_bool(charges_data_updated["churn"]).mean())

    # 5. Inner join with personal_data, then left join with plan_data.
    data_merged = charges_data_updated.merge(
        personal_data, on="customerID", how="inner")
    data_merged = data_merged.merge(plan_data, on="customerID", how="left")

    # 6. Percentage of customers older than 60.
    pct_age_above_60 = _pct((data_merged["age"] > 60).mean())

    # 7. Counts of each internetService value.
    internet_service_counts = data_merged["internetService"].value_counts().to_dict()

    results = {
        "monthly_charges_mean": monthly_charges_mean,
        "charges_data_updated": charges_data_updated,
        "churn_pct": churn_pct,
        "data_merged": data_merged,
        "pct_age_above_60": pct_age_above_60,
        "internet_service_counts": internet_service_counts,
    }
    return results


if __name__ == "__main__":
    result = explanatory_analysis(
        "./data/charges_data.csv",
        "./data/personal_data.csv",
        "./data/plan_data.csv",
    )
    for key, value in result.items():
        if isinstance(value, pd.DataFrame):
            print(f"{key}: DataFrame {value.shape}")
            print(value.head(), "\n")
        else:
            print(f"{key}: {value}")
