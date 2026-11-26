"""Generate a reproducible synthetic motor-insurance claims dataset.

This is educational/demo data. It is not sourced from a real insurer and must
not be used to make real claim decisions.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "insurance_claims.csv"


def generate_claims(n_rows: int = 6000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 76, n_rows)
    gender = rng.choice(["Female", "Male", "Other"], n_rows, p=[0.47, 0.51, 0.02])
    policy_type = rng.choice(
        ["Comprehensive", "Third Party", "Collision Only"],
        n_rows, p=[0.60, 0.25, 0.15]
    )
    vehicle_age = np.clip(rng.normal(6.5, 4.3, n_rows).round(), 0, 25).astype(int)
    accident_severity = rng.choice(
        ["Minor", "Moderate", "Major"], n_rows, p=[0.43, 0.42, 0.15]
    )
    incident_hour = rng.integers(0, 24, n_rows)
    annual_premium = np.clip(rng.lognormal(np.log(18000), 0.42, n_rows), 5000, 65000).round(0)
    claim_amount = np.clip(rng.lognormal(np.log(62000), 0.72, n_rows), 3000, 600000).round(0)
    days_to_report = np.clip(rng.gamma(1.6, 3.0, n_rows).round(), 0, 30).astype(int)
    police_report = rng.choice(["Yes", "No"], n_rows, p=[0.72, 0.28])
    witness_present = rng.choice(["Yes", "No"], n_rows, p=[0.48, 0.52])
    previous_claims = np.clip(rng.poisson(0.65, n_rows), 0, 6).astype(int)
    customer_tenure_years = np.clip(rng.gamma(2.2, 3.0, n_rows), 0, 25).round(1)
    address_change_6m = rng.choice(["Yes", "No"], n_rows, p=[0.13, 0.87])
    vehicle_ownership = rng.choice(["Own", "Finance", "Lease"], n_rows, p=[0.54, 0.36, 0.10])
    claim_channel = rng.choice(["Online", "Agent", "Phone"], n_rows, p=[0.46, 0.37, 0.17])

    # Latent risk score used only to create the synthetic target.
    # It deliberately includes overlapping, noisy signals rather than a perfect rule.
    amount_ratio = claim_amount / np.maximum(annual_premium, 1)
    risk_score = (
        0.085 * np.maximum(days_to_report - 3, 0)
        + 1.05 * (police_report == "No")
        + 0.62 * (witness_present == "No")
        + 0.48 * np.minimum(previous_claims, 4)
        + 0.85 * (customer_tenure_years < 1.0)
        + 0.95 * (address_change_6m == "Yes")
        + 0.40 * (incident_hour <= 4)
        + 0.42 * (accident_severity == "Major")
        + 0.35 * (claim_channel == "Online")
        + 0.65 * (amount_ratio > 5.0)
        + 0.55 * (claim_amount > 180000)
        + rng.normal(0, 0.25, n_rows)
    )
    # Shift the score so the expected positive-label rate is about 12%,
    # while retaining variation between lower- and higher-risk examples.
    low, high = -10.0, 2.0
    for _ in range(60):
        midpoint = (low + high) / 2
        mean_probability = np.mean(1 / (1 + np.exp(-(risk_score + midpoint))))
        if mean_probability > 0.12:
            high = midpoint
        else:
            low = midpoint
    logit = risk_score + (low + high) / 2
    fraud_probability = 1 / (1 + np.exp(-logit))
    fraud_reported = rng.binomial(1, fraud_probability, n_rows).astype(int)

    df = pd.DataFrame({
        "claim_id": [f"CLM{idx:06d}" for idx in range(1, n_rows + 1)],
        "age": age,
        "gender": gender,
        "policy_type": policy_type,
        "vehicle_age": vehicle_age,
        "accident_severity": accident_severity,
        "incident_hour": incident_hour,
        "claim_amount": claim_amount,
        "annual_premium": annual_premium,
        "days_to_report": days_to_report,
        "police_report": police_report,
        "witness_present": witness_present,
        "previous_claims": previous_claims,
        "customer_tenure_years": customer_tenure_years,
        "address_change_6m": address_change_6m,
        "vehicle_ownership": vehicle_ownership,
        "claim_channel": claim_channel,
        "fraud_reported": fraud_reported,
    })
    return df


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate_claims()
    data.to_csv(DATA_PATH, index=False)
    fraud_rate = data["fraud_reported"].mean() * 100
    print(f"Saved {len(data):,} synthetic claims to: {DATA_PATH}")
    print(f"Fraud-labelled claims: {data['fraud_reported'].sum():,} ({fraud_rate:.1f}%)")
