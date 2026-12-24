"""Демо-датасеты учебного контура — только основные случаи (по одному на тип задачи).
Каждый датасет — фиксированный seed, без сети, «учебная» структура, видимая глазами в EDA:
классификация (отток ~3:1), регрессия (цены жилья), кластеризация (сегменты), мультикласс (3 класса тарифа).
Реестр DEMOS — единый источник: ключи для load_source(), подписи для сайдбара, target/задача.
"""
import numpy as np
import pandas as pd

def make_churn(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    from datasets.make_churn import make_churn as _mc
    return _mc(n, seed)

def make_housing(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    idx = [f"H{i:05d}" for i in range(n)]
    med_inc = rng.normal(3.5, 0.9, n).clip(0.5, 8.0)
    house_age = rng.normal(30, 12, n).clip(1, 60)
    rooms_per = rng.normal(5.5, 1.5, n).clip(1, 12)
    bedrooms_per = rng.normal(1.1, 0.4, n).clip(0.3, 3.0)
    pop = rng.poisson(1200, n).clip(50, 8000)
    ocean = rng.choice(["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"], n,
                       p=[0.12, 0.40, 0.30, 0.15, 0.03])
    price = (2.5 * med_inc + 0.04 * house_age - 0.6 * rooms_per + 0.3 * bedrooms_per - 0.0002 * pop
             + np.where(ocean == "INLAND", -0.8, 1.0))
    price = price * rng.uniform(0.92, 1.08, n) + rng.normal(0, 0.35, n)
    price = np.clip(np.abs(price) ** 1.6, 0.5, 500.0)
    df = pd.DataFrame({
        "house_id": idx, "MedInc": np.round(med_inc, 3), "HouseAge": np.round(house_age, 1),
        "AveRooms": np.round(rooms_per, 2), "AveBedrms": np.round(bedrooms_per, 2),
        "Population": pop.astype(int), "OceanProx": ocean, "MedHouseVal": np.round(price, 2),
    })
    return df

def make_segments(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    from sklearn.datasets import make_blobs
    x, lab = make_blobs(n_samples=n, n_features=4, centers=3, cluster_std=[1.2, 1.6, 1.0],
                        center_box=(-6, 6), random_state=seed)
    df = pd.DataFrame(x, columns=["Spending", "TenureYrs", "SupportCalls", "MonthlyFee"])
    df["cust_id"] = [f"S{i:04d}" for i in range(n)]
    df["Region"] = rng.choice(["North", "South", "West", "East"], n)
    df["Tier"] = rng.choice(["Gold", "Silver", "Bronze"], n, p=[0.2, 0.5, 0.3])
    df = df[["cust_id", "Spending", "TenureYrs", "SupportCalls", "MonthlyFee", "Region", "Tier"]]
    return df

def make_multiclass(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Мультиклассовая классификация: 3 класса тарифа (Low/Medium/High) по 3 числовым признакам.
    Классы примерно равны (~33% каждый) -> ветка «дисбаланс ≤1.5:1», balanced НЕ применяется.
    Один категориальный признак Region (4 категории, ≤15 -> OneHot). Стопов нет."""
    rng = np.random.RandomState(seed)
    spending = rng.normal(60, 18, n).clip(10, 130)
    tenure = rng.poisson(18, n).clip(0, 72).astype(int)
    support = rng.poisson(2, n).clip(0, 12)
    region = rng.choice(["North", "South", "West", "East"], n)
    score = 0.55 * spending - 0.18 * tenure - 0.30 * support
    noise = rng.normal(0, 12, n)
    s = score + noise
    tier = np.where(s < s[np.argsort(s)][int(n * 0.33)], "Low",
                    np.where(s < s[np.argsort(s)][int(n * 0.66)], "Medium", "High"))
    df = pd.DataFrame({
        "cust_id": [f"M{i:05d}" for i in range(n)], "Spending": np.round(spending, 2),
        "TenureYrs": tenure, "SupportCalls": support, "Region": region, "Tier": tier,
    })
    return df

DEMOS = {
    "demo_churn": {"factory": make_churn, "target": "Churn", "task": "classification",
                   "note": "отток, ~27% Yes, дисбаланс ~3:1 → class_weight='balanced' (стопов нет)"},
    "demo_reg": {"factory": make_housing, "target": "MedHouseVal", "task": "regression",
                 "note": "цены жилья, числовая цель с длинным хвостом (Ridge→RF→HGBR, R2/MAE)"},
    "demo_clust": {"factory": make_segments, "target": None, "task": "clustering",
                   "note": "сегменты, цели НЕТ — путь кластеризации (KMeans/GMM, silhouette)"},
    "demo_multiclass": {"factory": make_multiclass, "target": "Tier", "task": "classification",
                        "note": "мультикласс: 3 класса тарифа (Low/Medium/High), ~равные доли, без стопов"},
}

def demo_choices() -> list[tuple[str, str]]:
    """Пары (key, подпись) для сайдбара — в порядке учебного маршрута."""
    order = ["demo_churn", "demo_reg", "demo_clust", "demo_multiclass"]
    labels = {
        "demo_churn": " Демо: churn (классификация, ~3:1)",
        "demo_reg": " Демо: housing (регрессия)", "demo_clust": " Демо: segments (кластеризация)",
        "demo_multiclass": " Демо: tier (мультикласс, 3 класса)",
    }
    return [(k, labels[k]) for k in order if k in DEMOS]