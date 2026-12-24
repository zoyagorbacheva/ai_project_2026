"""Синтетический датасет «Отток клиентов» (churn_demo) — главный демо-датасет С1/С4. ~27% оттока
(дисбаланс ~3:1 -> class_weight='balanced'), пропуски TotalCharges при tenure<3 (как в реальном Telco).
Фиксированный seed=42.
"""
import numpy as np
import pandas as pd

def make_churn(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    customer_id = [f"CID{rng.randint(10000, 99999)}-{i:04d}" for i in range(n)]
    gender = rng.choice(["Male", "Female"], n)
    senior = rng.choice([0, 1], n, p=[0.83, 0.17])
    partner = rng.choice(["Yes", "No"], n)
    dependents = rng.choice(["Yes", "No"], n, p=[0.70, 0.30])
    phone = rng.choice(["Yes", "No"], n, p=[0.88, 0.12])
    multiple_lines = rng.choice(["Yes", "No", "No phone service"], n)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.30, 0.40, 0.30])
    security = rng.choice(["Yes", "No", "No internet service"], n)
    support = rng.choice(["Yes", "No", "No internet service"], n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.30, 0.15])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n)
    tenure = rng.poisson(20, n).clip(0, 72).astype(int)
    monthly = rng.normal(70, 22, n).clip(18, 125).round(2)
    # TotalCharges ~ tenure*monthly*noise; пропуски у новых клиентов (tenure<3)
    total = (tenure * monthly * rng.uniform(0.9, 1.1, n)).round(2)
    total[tenure < 3] = np.nan
    # Churn: вероятность растёт при Month-to-month, Fiber, высоком месячном счёте,
    # малом tenure. Порог подобран так, чтобы отток был ~27% (дисбаланс ~3:1).
    mm = (contract == "Month-to-month").astype(int)
    fiber = (internet == "Fiber optic").astype(int)
    logit = (
        -1.05 - 0.21 * tenure + 0.045 * monthly + 1.25 * mm + 0.40 * fiber + 0.50 * senior
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.rand(n) < prob, "Yes", "No")
    df = pd.DataFrame({
        "customerID": customer_id, "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "PhoneService": phone, "MultipleLines": multiple_lines,
        "InternetService": internet, "OnlineSecurity": security, "TechSupport": support,
        "Contract": contract, "PaymentMethod": payment, "tenure": tenure, "MonthlyCharges": monthly,
        "TotalCharges": total, "Churn": churn,
    })
    return df

if __name__ == "__main__":
    d = make_churn()
    print(d.shape)
    print(d.head(3).to_string)
    print("Churn:", d["Churn"].value_counts().to_dict(), "| дисбаланс ~",
          round(d["Churn"].value_counts().max() / d["Churn"].value_counts().min(), 2))
    print("Пропусков TotalCharges:", int(d["TotalCharges"].isna().sum()))