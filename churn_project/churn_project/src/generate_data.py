"""
generate_data.py
-----------------
Generates a realistic SYNTHETIC customer churn dataset and saves it to
data/customer_churn.csv

Why synthetic data?
This script builds the dataset from scratch with realistic relationships
(e.g. month-to-month contracts churn more, long tenure churns less) so the
whole pipeline (EDA -> feature engineering -> modeling) can be run offline,
reproducibly, with no external downloads required. You can swap this file
out at any time for a loader that reads a real CSV (e.g. the Kaggle
Telco Customer Churn dataset) and the rest of the pipeline (eda.py,
train.py) will work unchanged, as long as column names match.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_CUSTOMERS = 5000


def generate_customer_churn_data(n_customers: int = N_CUSTOMERS,
                                  seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{10000 + i}" for i in range(n_customers)]

    # --- Demographics ---
    senior_citizen = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_customers, p=[0.30, 0.70])

    # --- Account info ---
    tenure = rng.integers(0, 73, size=n_customers)  # months, 0-72
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers, p=[0.55, 0.24, 0.21]
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_customers, p=[0.34, 0.23, 0.22, 0.21]
    )

    # --- Services ---
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_customers, p=[0.34, 0.44, 0.22]
    )
    online_security = rng.choice(["Yes", "No"], size=n_customers, p=[0.29, 0.71])
    tech_support = rng.choice(["Yes", "No"], size=n_customers, p=[0.29, 0.71])
    streaming_tv = rng.choice(["Yes", "No"], size=n_customers, p=[0.38, 0.62])

    # --- Charges ---
    base_charge = rng.normal(55, 15, size=n_customers)
    internet_bonus = np.where(internet_service == "Fiber optic", 25,
                               np.where(internet_service == "DSL", 10, 0))
    extra_services_bonus = (
        (online_security == "Yes").astype(int) * 5
        + (tech_support == "Yes").astype(int) * 5
        + (streaming_tv == "Yes").astype(int) * 8
    )
    monthly_charges = np.clip(base_charge + internet_bonus + extra_services_bonus, 18, 150)
    total_charges = np.round(monthly_charges * np.maximum(tenure, 1) *
                              rng.normal(1.0, 0.03, size=n_customers), 2)
    monthly_charges = np.round(monthly_charges, 2)

    # --- Build the target (churn) from a realistic underlying "risk score" ---
    # Higher risk --> higher probability of churn. Coefficients are chosen by
    # hand to encode well-known churn drivers; noise keeps it realistic
    # (not perfectly separable), which is what you'll see in real data too.
    risk = np.full(n_customers, -2.6)  # intercept: keeps overall churn rate realistic (~25-30%)
    risk += np.where(contract_type == "Month-to-month", 1.6, 0.0)
    risk += np.where(contract_type == "One year", 0.4, 0.0)
    risk += np.where(internet_service == "Fiber optic", 0.7, 0.0)
    risk += np.where(online_security == "No", 0.5, 0.0)
    risk += np.where(tech_support == "No", 0.5, 0.0)
    risk += np.where(paperless_billing == "Yes", 0.3, 0.0)
    risk += np.where(payment_method == "Electronic check", 0.5, 0.0)
    risk += (monthly_charges - 55) / 40.0          # pricier -> more likely to churn
    risk -= (tenure / 72.0) * 2.2                   # loyal customers churn less
    risk += rng.normal(0, 0.6, size=n_customers)    # noise

    churn_probability = 1 / (1 + np.exp(-risk))      # sigmoid -> probability
    churn = (rng.random(n_customers) < churn_probability).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customer_id": customer_id,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "contract_type": contract_type,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "online_security": online_security,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "churn": churn_label,
    })

    # Inject a small amount of realistic messiness (missing values, dupes)
    # so the cleaning step in the pipeline has real work to do.
    missing_idx = rng.choice(n_customers, size=int(0.01 * n_customers), replace=False)
    df.loc[missing_idx, "total_charges"] = np.nan

    dup_idx = rng.choice(n_customers, size=15, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df


if __name__ == "__main__":
    df = generate_customer_churn_data()
    df.to_csv("data/customer_churn.csv", index=False)
    print(f"Saved {len(df)} rows to data/customer_churn.csv")
    print(df["churn"].value_counts(normalize=True).round(3))
