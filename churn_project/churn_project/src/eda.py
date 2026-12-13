"""
eda.py
------
Loads the raw customer churn data, cleans it, and produces a set of
exploratory data analysis (EDA) plots saved under outputs/figures/.

Run:
    python src/eda.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

RAW_PATH = "data/customer_churn.csv"
FIG_DIR = "outputs/figures"


def load_and_clean(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 1. Drop exact duplicate rows (ignoring customer_id which is always unique)
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "customer_id"])
    print(f"Dropped {before - len(df)} duplicate rows.")

    # 2. Handle missing values: total_charges has a small number of NaNs.
    #    A sensible fill is tenure * monthly_charges (what the total "should" be).
    missing_mask = df["total_charges"].isna()
    df.loc[missing_mask, "total_charges"] = (
        df.loc[missing_mask, "tenure"] * df.loc[missing_mask, "monthly_charges"]
    )
    print(f"Filled {missing_mask.sum()} missing total_charges values.")

    # 3. Basic sanity: tenure 0 with total_charges > monthly_charges doesn't make
    #    sense; clip to monthly_charges in that edge case.
    zero_tenure = df["tenure"] == 0
    df.loc[zero_tenure, "total_charges"] = df.loc[zero_tenure, "monthly_charges"]

    df["churn_flag"] = (df["churn"] == "Yes").astype(int)
    return df


def run_eda(df: pd.DataFrame, fig_dir: str = FIG_DIR) -> None:
    os.makedirs(fig_dir, exist_ok=True)

    # --- Class balance ---
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="churn", hue="churn", palette="Set2", legend=False)
    plt.title("Churn Class Balance")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/01_churn_balance.png", dpi=150)
    plt.close()

    # --- Churn rate by contract type ---
    plt.figure(figsize=(6, 4))
    rate = df.groupby("contract_type")["churn_flag"].mean().sort_values()
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index, palette="Blues_d", legend=False)
    plt.ylabel("Churn rate")
    plt.title("Churn Rate by Contract Type")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/02_churn_by_contract.png", dpi=150)
    plt.close()

    # --- Churn rate by internet service ---
    plt.figure(figsize=(6, 4))
    rate = df.groupby("internet_service")["churn_flag"].mean().sort_values()
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index, palette="Oranges_d", legend=False)
    plt.ylabel("Churn rate")
    plt.title("Churn Rate by Internet Service")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/03_churn_by_internet.png", dpi=150)
    plt.close()

    # --- Tenure distribution by churn ---
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue="churn", kde=True, element="step", stat="density")
    plt.title("Tenure Distribution by Churn")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/04_tenure_distribution.png", dpi=150)
    plt.close()

    # --- Monthly charges distribution by churn ---
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="churn", y="monthly_charges", hue="churn", palette="Set3", legend=False)
    plt.title("Monthly Charges by Churn")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/05_monthly_charges_boxplot.png", dpi=150)
    plt.close()

    # --- Correlation heatmap of numeric features ---
    plt.figure(figsize=(6, 5))
    numeric_cols = ["senior_citizen", "tenure", "monthly_charges", "total_charges", "churn_flag"]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (numeric features)")
    plt.tight_layout()
    plt.savefig(f"{fig_dir}/06_correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"Saved 6 EDA figures to {fig_dir}/")


if __name__ == "__main__":
    df = load_and_clean()
    df.to_csv("data/customer_churn_clean.csv", index=False)
    run_eda(df)
    print(df.describe(include="all").T)
