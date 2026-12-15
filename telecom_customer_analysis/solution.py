import pandas as pd
from scipy import stats
import numpy as np

def explanatory_analysis(charges_data_path, personal_data_path, plan_data_path):
    # 1. Read all three datasets
    charges_data = pd.read_csv(charges_data_path)
    personal_data = pd.read_csv(personal_data_path)
    plan_data = pd.read_csv(plan_data_path)

    # 2. Trimmed mean (10% each end, missing values included), then fill
    monthly_charges_mean = int(round(stats.trim_mean(charges_data["monthlyCharges"], 0.1)))
    charges_data["monthlyCharges"] = charges_data["monthlyCharges"].fillna(monthly_charges_mean)
    charges_data["totalCharges"] = charges_data["totalCharges"].fillna(
        charges_data["monthlyCharges"] * charges_data["tenure"])

    # 3. Bin tenure
    charges_data["tenureBinned"] = pd.cut(
        charges_data["tenure"], bins=[0, 24, 48, 60, np.inf],
        labels=["group1", "group2", "group3", "group4"])

    # 4. Churn rate (%)
    churn_pct = int(round((charges_data["churn"] == "Yes").mean() * 100))

    # 5. Inner join with personal_data, then left join with plan_data
    data_merged = charges_data.merge(personal_data, on="customerID", how="inner")
    data_merged = data_merged.merge(plan_data, on="customerID", how="left")

    # 6. Percentage of customers older than 60
    pct_age_above_60 = int(round((data_merged["age"] > 60).mean() * 100))

    # 7. internetService value counts
    internet_service_counts = data_merged["internetService"].value_counts().to_dict()

    results = {
        "monthly_charges_mean": monthly_charges_mean,
        "charges_data_updated": charges_data,
        "churn_pct": churn_pct,
        "data_merged": data_merged,
        "pct_age_above_60": pct_age_above_60,
        "internet_service_counts": internet_service_counts,
    }
    return results
