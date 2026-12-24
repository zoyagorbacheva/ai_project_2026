"""Пайплайн-инструменты (контур tools, детерминированные, seed=42). Классификация с целью;
регрессия/кластеризация — второй режим контура. Экспорт ноутбука (export_notebook()).py есть.
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, r2_score, mean_absolute_error
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler

from datasets.make_churn import make_churn
from rules.task import detect_task, imbalance_ratio, select_candidates

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(APP_DIR))  # корень проекта ml-labo (для exports/, logs/)

# --- соответствие «тип задачи -> семейство моделей» (принудительное) ----------
# Ключи factory-имён ДОЛЖНЫ совпадать с cand.factory в rules/task.py select_candidates.
# Классификацию нельзя обучить регрессором и наоборот: train_evaluate берёт модель
# только из семейства своей задачи, иначе кандидат пропускается с пометкой, а не падает.
TASK_FACTORIES = {
    "classification": {
        "LogisticRegression": LogisticRegression, "RandomForestClassifier": RandomForestClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier, "GradientBoostingClassifier": GradientBoostingClassifier,
        "ExtraTreesClassifier": ExtraTreesClassifier, "AdaBoostClassifier": AdaBoostClassifier,
        "KNeighborsClassifier": KNeighborsClassifier, "SVC": SVC,
    },
    "regression": {
        "Ridge": Ridge, "RandomForestRegressor": RandomForestRegressor,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor, "GradientBoostingRegressor": GradientBoostingRegressor,
        "ExtraTreesRegressor": ExtraTreesRegressor, "AdaBoostRegressor": AdaBoostRegressor,
        "KNeighborsRegressor": KNeighborsRegressor, "SVR": SVR,
    },
    "clustering": {"KMeans": KMeans, "GaussianMixture": GaussianMixture},
}

def _factory_for(task: str, factory_name: str):
    """Вернуть sklearn-класс только если он принадлежит семейству задачи (соответствие моделей)."""
    return TASK_FACTORIES.get(task, {}).get(factory_name)

MAX_COLS = 500
MAX_BYTES = 50 * 1024 * 1024

# --- загрузка -----------------------------------------------------------------
def load_source(kind: str, uploaded=None, n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """kind: 'demo_churn' | 'demo_reg' | 'demo_clust' | 'demo_multiclass' | 'csv'. Демо-источники — единый реестр DEMOS;
    фабрика вызывается с её дефолтами (n/seed закреплены в фабрике: churn 3000, reg 2000,
    clust 1500, multiclass 3000) — форсировать n нельзя (грузилось бы дефолтное n демо
    вместо выбранного маленького — и стоп «<50» не срабатывал). CSV/XLSX — проверки входа: имя/расширение, размер, колонки."""
    from datasets.demo_data import DEMOS
    if kind in DEMOS:
        return DEMOS[kind]["factory"]()
    if uploaded is None:
        raise ValueError("Файл не выбран.")
    name = getattr(uploaded, "name", "").lower()
    size = getattr(uploaded, "size", 0) or 0
    if size > MAX_BYTES:
        raise ValueError(f"Слишком большой файл: {size / 1e6:.1f} МБ > 50 МБ (контур).")
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded)
    elif name.endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        raise ValueError("Поддерживаются CSV и Excel (.xlsx/.xls).")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"Слишком много колонок: {df.shape[1]} > {MAX_COLS} (контур).")
    if df.shape[0] < 2:
        raise ValueError("В файле меньше 2 строк.")
    df.columns = [str(c).strip() for c in df.columns]
    return df

# --- профиль (шаг 1) -----------------------------------------------------------
def profile_df(df: pd.DataFrame, target_col: str | None) -> dict:
    rows, cols = df.shape
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    miss = int(df.isna().sum().sum())
    miss_pct = 100.0 * miss / (rows * cols) if rows * cols else 0.0
    out = {"rows": rows, "cols": cols, "num": len(num_cols), "cat": len(cat_cols), "missing": miss,
           "missing_pct": round(miss_pct, 2), "target": target_col in df.columns if target_col else False,
           "imbalance": 1.0, "leak": None, "stop": False, "stop_reason": "", "lines": []}
    lines = [f"Паспорт: {rows} строк x {cols} колонок; числа: {len(num_cols)}, категории: {len(cat_cols)}; "
             f"пропуски: {miss} ({miss_pct:.1f}%)."]
    if rows < 50:
        out["stop"], out["stop_reason"] = True, f"мало данных: {rows} строк < 50"
        lines.append(f"СТОП: {rows} строк — меньше 50. на таком объёме f1 шумит, разбор остановлен.")
    if target_col and target_col in df.columns:
        y = df[target_col]
        is_class_like = (y.dtype == object or y.dtype == bool or y.nunique() <= 15)
        if is_class_like:
            ratio = imbalance_ratio(y)
            out["imbalance"] = round(ratio, 2)
            lines.append(f"Дисбаланс цели «{target_col}» ≈ {ratio:.1f}:1 "
                         f"({' class_weight=balanced' if ratio > 1.5 else 'дисбаланс ≤1.5:1 — обычная настройка'}).")
            if ratio > 10:
                out["stop"], out["stop_reason"] = True, f"дисбаланс {ratio:.1f}:1 > 10:1"
                lines.append(f"СТОП: перекос {ratio:.1f}:1 больше порога 10:1 — обучение не запускается.")
        else:
            out["imbalance"] = 1.0
            lines.append(f"Цель «{target_col}» числовая ({y.nunique()} уникальных) → регрессия, дисбаланс не считается.")
        leak = _find_leak(df, target_col)
        if leak:
            out["leak"], out["stop"], out["stop_reason"] = leak, True, f"утечка: {leak}"
            lines.append(f"СТОП: в данных есть «{leak}» — признак, равный цели. Обучать нельзя (контур).")
    out["lines"] = lines
    return out

def _find_leak(df: pd.DataFrame, target_col: str) -> str | None:
    """Утечка: колонка, позлементно равная цели (не множеству — иначе Yes/No ловились как «утечка»)."""
    y = df[target_col]
    for c in df.columns:
        if c == target_col:
            continue
        if df[c].equals(y):
            return c
    return None

# --- EDA (шаг 2) ---------------------------------------------------------------
def eda_figs(df: pd.DataFrame, target_col: str | None):
    """Возвращает (fig_target, fig_corr) — plotly-объекты для показа в Streamlit."""
    import plotly.express as px
    y = df[target_col] if target_col and target_col in df.columns else None
    if y is not None and (y.dtype == object or y.nunique() <= 15):
        counts = y.value_counts().reset_index()
        counts.columns = ["value", "count"]
        fig_target = px.bar(counts, x="value", y="count", title=f"Распределение цели «{target_col}»",
                          color_discrete_sequence=["#e45756", "#f58518", "#54a24b", "#4c78a8", "#e8c1a0",
                                                   "#72b7b2", "#ff9da7", "#9d755d", "#bab0ac", "#864d7d"])
    elif y is not None:
        fig_target = px.histogram(y.dropna(), nbins=30, title=f"Распределение цели «{target_col}» (числовая)",
                                  color_discrete_sequence=["#4c78a8"])
    else:
        fig_target = px.bar(title="Цель не выбрана — распределение не показываем (кластеризация)")
    num = df.select_dtypes(include="number").columns.tolist()
    # цель НЕ убираем из матрицы корреляций и из списка осей шага 2 — студент видит её среди
    # выбираемых признаков (гистограмма/scatter/корреляции — это и есть EDA). В preprocess (шаг 3)
    # цель из фич уходит отдельно — здесь только «посмотреть данные».
    corr = df[num].corr() if num else pd.DataFrame
    fig_corr = px.imshow(corr.round(2), text_auto=True, aspect="auto",
                         title="Корреляции числовых признаков (цель в матрице, как любой признак)",
                         color_continuous_scale="turbo")
    return fig_target, fig_corr

def eda_extras(df: pd.DataFrame, target_col: str | None, x: str | None = None, y: str | None = None) -> dict:
    """Шаг 2b — «просто посмотреть данные» интерактивно (plotly: hover, зум, легенда). scatter: пара
    числовых признаков (по умолчанию первые два), цвет = цель. box: первый числовой по категориям цели."""
    import plotly.express as px
    num_cols = df.select_dtypes(include="number").columns.tolist()
    is_cat = target_col and target_col in df.columns and (df[target_col].dtype == object or df[target_col].nunique() <= 15)
    sx = x if x in num_cols else (num_cols[0] if num_cols else None)
    sy = y if y in num_cols else (num_cols[1] if len(num_cols) > 1 else sx)
    out = {"scatter": None, "box": None, "num_cols": num_cols, "target_is_cat": bool(is_cat), "scatter_x": sx, "scatter_y": sy}
    sample = df.sample(min(1500, len(df)), random_state=42) if len(df) > 1500 else df.copy()
    if sx and sy and target_col:
        color_series = sample[target_col] if (is_cat and target_col in sample.columns) else None
        out["scatter"] = px.scatter(sample, x=sx, y=sy, color=color_series,
                                    title=f"{sx} vs {sy} (цвет = {target_col if is_cat else 'без цвета'})",
                                    opacity=0.6, hover_data=[target_col] if target_col else None)
        out["scatter"].update_layout(dragmode="lasso")
    if target_col and is_cat and num_cols:
        box_feat = next((c for c in num_cols if c != target_col), None)
        if box_feat:
            box_df = sample[[box_feat, target_col]].dropna()
            if len(box_df) > 0:
                out["box"] = px.box(box_df, x=target_col, y=box_feat, title=f"Распределение «{box_feat}» по «{target_col}»")
    return out

def eda_hist(df: pd.DataFrame, col: str | None, bins: int = 25):
    """Гистограмма числового признака (живой выбор в интерфейсе). None — если признак не числовой."""
    import plotly.express as px
    if not col or col not in df.columns or df[col].dtype.kind not in "iufc":
        return None
    return px.histogram(df[col].dropna(), nbins=bins, title=f"Гистограмма «{col}» (все строки)")

# --- Матрица связи: числа (|r|) + категории (V Крамера) + пара категория-число (η) ---
def _pair_cramers_v(a: pd.Series, b: pd.Series) -> float:
    """V Крамера для двух категориальных (хи-квадрат на таблице сопряжённости). 0..1."""
    from scipy.stats import chi2_contingency
    try:
        data = pd.crosstab(a.astype(str), b.astype(str), dropna=True)
        if data.shape[0] < 2 or data.shape[1] < 2:
            return 0.0
        chi2 = chi2_contingency(data, correction=True).statistic
        n = float(data.to_numpy().sum())
        if n <= 0 or chi2 is None:
            return 0.0
        k = min(data.shape)
        return float(np.sqrt(min(chi2, n * (k - 1)) / max(n * (k - 1), 1e-9)))
    except Exception:
        return 0.0

def _pair_eta(cat: pd.Series, num: pd.Series) -> float:
    """Корреляционное отношение η: числовой признак группируется по категориям. 0..1."""
    pair = pd.DataFrame({"c": cat, "n": num}).dropna()
    if pair.shape[0] < 5:
        return 0.0
    overall = pair["n"].mean()
    if not (0 < pair["n"].var()):
        return 0.0
    g = pair.groupby("c")["n"]
    ssb = float(((g.mean() - overall) ** 2 * g.size()).sum())
    return float(np.sqrt(ssb / (((pair["n"] - overall) ** 2).sum())))

def eda_assoc_matrix(df: pd.DataFrame, target_col: str | None = None, max_cols: int = 20) -> dict:
    """Матрица «силы связи» для ВСЕХ колонок: число-число -> |Pearson r|; категория-категория -> V;
    категория-число -> η. Всё в шкале 0..1. id-колонки (≥90% уникальных) отбрасываются."""
    import plotly.express as px
    note_parts = []
    work = df.copy()
    if target_col and target_col in work.columns:
        pass  # цель остаётся в матрице — её связь с текстовыми фичами и есть главное
    dropped = [c for c in work.columns
               if work[c].dtype == object and int(work[c].nunique(dropna=True)) >= int(0.9 * max(1, len(work)))]
    work = work.drop(columns=dropped, errors="ignore")
    cols = [c for c in work.columns][:max_cols]
    if len(cols) > max_cols:
        note_parts.append(f"показаны первые {max_cols} колонок из {work.shape[1]}")
    is_num = {c: work[c].dtype.kind in "iufc" for c in cols}
    matrix = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i, ci in enumerate(cols):
        matrix.loc[ci, ci] = 1.0
        for cj in cols[i + 1:]:
            a, b = work[ci], work[cj]
            key_i, key_j = bool(is_num[ci]), bool(is_num[cj])
            if key_i and key_j:
                r = a.corr(b)
                val = abs(float(r)) if pd.notna(r) else 0.0
            elif not key_i and not key_j:
                val = _pair_cramers_v(a, b)
            else:
                cat, num = (a, b) if not key_i else (b, a)
                val = _pair_eta(cat, num)
            matrix.loc[ci, cj] = matrix.loc[cj, ci] = round(val, 2)
    fig = None
    if len(cols) >= 2:
        fig = px.imshow(np.round(matrix.values, 2), x=cols, y=cols, text_auto=True, aspect="auto",
                        title="Матрица связи: |r| (числа) / V Крамера (категории) / η (категория-число) — шкала 0..1",
                        color_continuous_scale="turbo")
        fig.update_layout(dragmode="pan")
    note = "; ".join(note_parts) or ("знак корреляции отброшен намеренно: шкала — сила связи 0..1; "
                                     "категории и цель Churn в матрице (не исключены, как в |r|-тепловой карте)")
    return {"fig": fig, "matrix": matrix, "dropped": dropped, "note": note}

# --- предобработка (шаг 3) ---------------------------------------------------
def preprocess(df: pd.DataFrame, target_col: str | None, seed: int = 42, mode: str = "pupil") -> dict:
    """Классификация: OneHot (<=15 категорий, drop_first) на исходных категориях + StandardScaler на исходные
    числовые (дамми не масштабируем) + split 70/30 stratify. feature_names фиксирован (num_cols+dummy_cols) —
    на нём держится predict_new. Регрессия/кластеризация — свои ветки."""
    task, task_why = detect_task(df, target_col)
    out = {"task": task, "task_why": task_why, "warnings": [], "dropped_cat": [], "seed": seed, "mode": mode,
           "feature_names": None, "classes": None, "y_map": None, "X_train": None, "X_test": None, "y_train": None,
           "y_test": None, "scaler": None, "medians": None, "dummy_cols": None, "num_cols": None, "split": (0.7, 0.3)}

    # --- Этап 2: регрессия (Ridge→RF→HGBR) и кластеризация (KMeans→GMM) -----------------
    if task == "regression":
        dfx = df.drop(columns=[target_col])
        y_raw = pd.to_numeric(df[target_col], errors="coerce")
        keep = y_raw.notna().values
        dfx = dfx.loc[keep]
        y = y_raw.loc[keep]
        num_cols = dfx.select_dtypes(include="number").columns.tolist()
        medians = dfx[num_cols].median().fillna(0).to_dict()
        X_num = dfx[num_cols].fillna(medians)
        cat_cols = [c for c in dfx.columns if c not in num_cols]
        kept_dummy, dropped = [], []
        for c in cat_cols:
            if dfx[c].nunique(dropna=True) <= 15:
                kept_dummy.append(c)
            else:
                dropped.append(c)
                out["warnings"].append(f"Колонка «{c}» ({dfx[c].nunique()} категорий) не OneHot в v1 (>15) — отброшена.")
        X_cat = pd.get_dummies(dfx[kept_dummy], drop_first=True, dtype=int) if kept_dummy else pd.DataFrame(index=dfx.index)
        dummy_cols = X_cat.columns.tolist()
        feature_names = num_cols + dummy_cols
        X = pd.concat([X_num, X_cat], axis=1)[feature_names]
        strat = None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=strat)
        scaler = StandardScaler()
        X_train_num = scaler.fit_transform(X_train[num_cols].values.astype(float))
        X_test_num = scaler.transform(X_test[num_cols].values.astype(float))
        X_train = pd.DataFrame(np.hstack([X_train_num, X_train[dummy_cols].values]), columns=feature_names)
        X_test = pd.DataFrame(np.hstack([X_test_num, X_test[dummy_cols].values]), columns=feature_names)
        out.update({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
                    "feature_names": feature_names, "classes": None, "y_map": None, "scaler": scaler,
                    "medians": medians, "dummy_cols": dummy_cols, "num_cols": num_cols, "dropped_cat": dropped,
                    "n_features": len(feature_names), "_src_cats": kept_dummy})
        out["warnings"].append("Этап 2: регрессия — OneHot (≤15) + StandardScaler на числа + split 70/30 seed=42. Ridge→RF→HGBR, метрики R2/MAE.")
        return out

    if task == "clustering":
        from sklearn.cluster import KMeans  # noqa: F401
        from sklearn.mixture import GaussianMixture  # noqa: F401
        X = df.select_dtypes(include="number").dropna()
        out["X_train"], out["X_test"] = X, None
        out["y_train"], out["y_test"], out["classes"], out["y_map"] = None, None, None, None
        out["num_cols"] = list(X.columns)
        out["feature_names"] = list(X.columns)
        if X.shape[1] < 2 or len(X) < 3:
            out["x_train_ok"] = False
            out["warnings"].append("Кластеризация не обучится: нужны ≥2 числовые фичи и ≥3 строки без пропусков "
                                   f"(сейчас фич={X.shape[1]}, строк={len(X)}). Добавьте числовые колонки или выберите другой датасет.")
            out["n_features"] = X.shape[1]
            return out
        out["scaler"] = StandardScaler().fit(X.values)
        out["x_train_ok"] = True
        out["n_features"] = X.shape[1]
        out["warnings"].append("Этап 2: кластеризация — KMeans(k по silhouette 2..6) + GMM(cov='full'); метрик точности нет, только silhouette (не ждите confusion matrix).")
        return out

    y_raw = df[target_col].copy()
    classes = sorted(y_raw.dropna().unique().tolist())
    y_map = {c: i for i, c in enumerate(classes)}
    y = y_raw.map(y_map).astype(int)
    dfx = df.drop(columns=[target_col])
    num_cols = dfx.select_dtypes(include="number").columns.tolist()
    medians = dfx[num_cols].median().fillna(0).to_dict()
    X_num = dfx[num_cols].fillna(medians)
    cat_cols = [c for c in dfx.columns if c not in num_cols]
    kept_dummy, dropped = [], []
    for c in cat_cols:
        if dfx[c].nunique(dropna=True) <= 15:
            kept_dummy.append(c)
        else:
            dropped.append(c)
            out["warnings"].append(f"Колонка «{c}» ({dfx[c].nunique()} категорий) не OneHot в v1 (>15) — отброшена.")
    X_cat = pd.get_dummies(dfx[kept_dummy], drop_first=True, dtype=int) if kept_dummy else pd.DataFrame(index=dfx.index)
    dummy_cols = X_cat.columns.tolist()
    feature_names = num_cols + dummy_cols
    X = pd.concat([X_num, X_cat], axis=1)[feature_names]
    strat = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=strat)
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[num_cols].values.astype(float))
    X_test_num = scaler.transform(X_test[num_cols].values.astype(float))
    X_train = pd.DataFrame(np.hstack([X_train_num, X_train[dummy_cols].values]), columns=feature_names)
    X_test = pd.DataFrame(np.hstack([X_test_num, X_test[dummy_cols].values]), columns=feature_names)
    out.update({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
                "feature_names": feature_names, "classes": classes, "y_map": y_map, "scaler": scaler,
                "medians": medians, "dummy_cols": dummy_cols, "num_cols": num_cols, "dropped_cat": dropped,
                "n_features": len(feature_names), "_src_cats": kept_dummy})
    return out

# --- обучение + оценка (шаги 4-5) --------------------------------------------
def train_evaluate(info: dict, seed: int = 42) -> list[dict]:
    """3 кандидата по rules/task.py (порядок фиксирован). Метрики — положительный класс (индекс 1).
    [{name, why, metrics, cm:[tn,fp,fn,tp], model, sec}]. Этап 2: регрессия (R2/MAE) и кластеризация
    (silhouette) — без confusion matrix."""
    task = info.get("task", "classification")
    mode = info.get("mode", "pupil")
    if task == "clustering":
        if info.get("X_train") is None or getattr(info.get("X_train"), "shape", (0,))[1] < 2 or len(info.get("X_train", [])) < 3:
            why = ("кластеризация не обучилась: нужны ≥2 числовые фичи и ≥3 строки без пропусков "
                   f"(фич={getattr(info.get('X_train'), 'shape', (0, 0))[1] if info.get('X_train') is not None else 0}, "
                   f"строк={len(info.get('X_train', []))}). Выберите датасет с числовыми признаками.")
            return [{"name": "Кластеризация — не обучилась", "factory": "KMeans", "hp": "", "why": why,
                     "metrics": {"silhouette": None, "k": None, "sec": 0.0}, "cm": None, "model": None, "sec": 0.0}]
        return _train_clustering(info, seed)
    if task == "regression" and info.get("X_train") is not None:
        return _train_regression(info, seed, mode)
    Xtr, Xte = info["X_train"], info["X_test"]
    ytr, yte = info["y_train"], info["y_test"]
    ratio = imbalance_ratio(pd.Series(ytr)) if ytr is not None else 1.0
    candidates = select_candidates(task, ratio, info.get("n_features", 0), mode)
    return train_candidates(info, candidates, seed)

def _train_regression(info: dict, seed: int, mode: str = "pupil") -> list[dict]:
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
    from sklearn.ensemble import ExtraTreesRegressor, AdaBoostRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.metrics import r2_score, mean_absolute_error
    Xtr = info["X_train"].select_dtypes(include="number")
    Xte = info["X_test"].select_dtypes(include="number")
    ytr, yte = info["y_train"], info["y_test"]
    base = [("Ridge · регрессор", Ridge(random_state=seed)),
            ("RandomForest · регрессор", RandomForestRegressor(random_state=seed, n_estimators=120)),
            ("HistGradientBoosting · регрессор", HistGradientBoostingRegressor(random_state=seed))]
    if mode == "mentor":
        base += [("GradientBoosting · регрессор", GradientBoostingRegressor(random_state=seed, n_estimators=120, max_depth=4)),
                 ("ExtraTrees · регрессор", ExtraTreesRegressor(random_state=seed, n_estimators=120, n_jobs=-1)),
                 ("AdaBoost · регрессор", AdaBoostRegressor(random_state=seed, n_estimators=120, learning_rate=0.8)),
                 ("KNN · регрессор", KNeighborsRegressor(n_neighbors=9)),
                 ("SVR · регрессор", SVR(max_iter=1000))]
    rows = []
    for name, m in base:
        t0 = pd.Timestamp.now().timestamp()
        m.fit(Xtr, ytr)
        sec = round(pd.Timestamp.now().timestamp() - t0, 2)
        yp = m.predict(Xte)
        rows.append({"name": name, "factory": type(m).__name__, "hp": "",
                     "why": "регрессия (Ridge→RF→HGBR, порядок фиксирован)",
                     "metrics": {"r2": round(float(r2_score(yte, yp)), 4), "mae": round(float(mean_absolute_error(yte, yp)), 4),
                                 "sec": sec}, "cm": None, "model": m, "sec": sec})
    return rows

def _train_clustering(info: dict, seed: int) -> list[dict]:
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score
    X = info["X_train"].select_dtypes(include="number")
    rows = []
    if X.shape[1] < 2 or len(X) < 3:
        why = (f"кластеризация не обучилась: нужны ≥2 числовые фичи и ≥3 строки (сейчас фич={X.shape[1]}, строк={len(X)}). "
               "Выберите датасет с числовыми признаками или включите их в предобработку.")
        rows.append({"name": "Кластеризация — не обучилась", "factory": "KMeans", "hp": "",
                     "why": why, "metrics": {"silhouette": None, "k": None, "sec": 0.0},
                     "cm": None, "model": None, "sec": 0.0})
        return rows
    sils = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
        lab = km.fit_predict(X)
        sils[k] = float(silhouette_score(X, lab)) if len(X) >= 2 and len(set(lab)) > 1 else None
    valid = {k: v for k, v in sils.items() if v is not None}
    best_k = max(valid, key=lambda k: valid[k]) if valid else 3
    best_sil = valid.get(best_k)
    k_txt = ", ".join(f"{k}: {v:.3f}" for k, v in sorted(valid.items()))
    km_best = KMeans(n_clusters=best_k, random_state=seed, n_init="auto")
    t0 = pd.Timestamp.now().timestamp()
    lab_best = km_best.fit_predict(X)
    sec = round(pd.Timestamp.now().timestamp() - t0, 2)
    rows.append({"name": f"KMeans(auto-k={best_k}) · кластеризатор", "factory": "KMeans", "hp": f"n_clusters={best_k}",
                 "why": (f"кластеризация без цели: k по silhouette 2..6 — почему k={best_k}: max silhouette ({k_txt}); фикс. n=3 убран"),
                 "metrics": {"silhouette": round(best_sil, 4) if best_sil is not None else None, "k": int(best_k), "sec": sec},
                 "cm": None, "model": km_best, "sec": sec})
    gmm = GaussianMixture(n_components=best_k if best_k >= 2 else 3, random_state=seed)
    t0 = pd.Timestamp.now().timestamp()
    lab_gmm = gmm.fit_predict(X)
    sec = round(pd.Timestamp.now().timestamp() - t0, 2)
    sil_gmm = float(silhouette_score(X, lab_gmm)) if len(X) >= 2 and len(set(lab_gmm)) > 1 else None
    rows.append({"name": "GMM(cov='full') · кластеризатор", "factory": "GaussianMixture",
                 "hp": f"n_components={gmm.n_components}", "why": "кластеризация без цели — метрика silhouette (не accuracy)",
                 "metrics": {"silhouette": round(sil_gmm, 4) if sil_gmm is not None else None, "k": int(best_k), "sec": sec},
                 "cm": None, "model": gmm, "sec": sec})
    return rows

def k_explain(results: list[dict], idx: int | None = None) -> str:
    """Строка «почему k=…» для кластеризации: из строки KMeans(auto-k=…) результата."""
    if not results:
        return "кластеризация не обучена (нет результатов)"
    row = results[idx] if (idx is not None and 0 <= idx < len(results)) else next(
        (r for r in results if "auto-k" in str(r.get("name", ""))), None)
    if row is None:
        row = results[0]
    met = row.get("metrics") or {}
    k = met.get("k")
    sil = met.get("silhouette")
    if k is None:
        return "k не выбран (кластеризация): фикс. n=3 в v1"
    return (f"почему k={k}: silhouette по k=2..6 максимален при k={k} (silhouette={sil}) — "
            f"«кластеризация без цели, метрика silhouette, не accuracy»")

def train_candidates(info: dict, cands: list, seed: int = 42) -> list[dict]:
    """Обучить ровно переданный список кандидатов (без повторного расширения сетки). Классификация:
    accuracy/precision/recall/f1 + cm. Используется шагом 5 (через train_evaluate()) и шагом 9 (сетка Наставника)."""
    task = info.get("task", "classification")
    Xtr, Xte = info["X_train"], info["X_test"]
    ytr, yte = info["y_train"], info["y_test"]
    rows = []
    for cand in cands:
        clf = _factory_for(task, cand.factory)
        if clf is None:
            rows.append({"name": cand.name, "why": cand.why, "metrics": {}, "cm": None, "model": None, "sec": 0.0,
                         "note": f"пропущена: {cand.factory} не из семейства «{task}»"})
            continue
        kwargs = dict(cand.kwargs)
        import inspect as _inspect
        clf_sig = _inspect.signature(clf)
        if "random_state" in clf_sig.parameters:
            kwargs.setdefault("random_state", seed)
        else:
            kwargs.pop("random_state", None)
        t0 = pd.Timestamp.now().timestamp()
        model = clf(**kwargs).fit(Xtr, ytr)
        sec = round(pd.Timestamp.now().timestamp() - t0, 2)
        hp_txt = ", ".join(f"{k}={v}" for k, v in sorted(cand.kwargs.items()))
        ypred = model.predict(Xte)
        if task == "regression":
            from sklearn.metrics import r2_score as _r2, mean_absolute_error as _mae
            rows.append({"name": cand.name, "factory": cand.factory, "hp": hp_txt,
                         "hp_patch": dict(getattr(cand, "hp", {}) or {}), "why": cand.why,
                         "metrics": {"r2": round(float(_r2(yte, ypred)), 4), "mae": round(float(_mae(yte, ypred)), 4), "sec": sec},
                         "cm": None, "model": model, "sec": sec})
            continue
        acc = float(accuracy_score(yte, ypred))
        n_classes = int(yte.nunique())
        avg = "weighted" if n_classes > 2 else "binary"
        prec, rec, f1, _ = precision_recall_fscore_support(yte, ypred, average=avg, zero_division=0)
        cm = confusion_matrix(yte, ypred).tolist() if n_classes > 1 else None
        metrics = {"accuracy": round(acc, 4), "f1": round(float(f1), 4), "sec": sec}
        if n_classes == 2:
            metrics["precision"] = round(float(prec), 4)
            metrics["recall"] = round(float(rec), 4)
        else:
            metrics["precision"] = round(float(prec), 4)
            metrics["recall"] = round(float(rec), 4)
            metrics["n_classes"] = n_classes
        rows.append({"name": cand.name, "factory": cand.factory, "hp": hp_txt, "hp_patch": dict(getattr(cand, "hp", {}) or {}),
                     "why": cand.why, "metrics": metrics, "cm": cm, "model": model, "sec": sec})
    return rows

def compare_best(results: list[dict]) -> int:
    """Лучшая по f1; при равенстве — фиксированный порядок списка (воспроизводимость). Этап 2: регрессия —
    по r2, кластеризация — по silhouette (None — в конец)."""

    def _score(r):
        m = r.get("metrics") or {}
        return (m.get("f1") if m.get("f1") is not None else
                (m.get("r2") if m.get("r2") is not None else
                 (m.get("silhouette") if m.get("silhouette") is not None else -1)))

    return max(range(len(results)), key=lambda i: (_score(results[i]) if _score(results[i]) is not None else -1))

# --- предсказание на новых данных (шаг 7) ------------------------------------
def predict_new(df_new: pd.DataFrame, info: dict, model, threshold: float = 0.5) -> pd.DataFrame:
    """Тестовый CSV: X из сырых колонок (числа масштабируем, категории OneHot-reindex к feature_names,
    пропавшие дамми = 0, median-impute из fit, scaler.transform() не fit). id-колонка уходит в вывод как id.
    - классификация: proba (макс. вероятность) + класс меткой;
    - регрессия: value; - кластеризация: cluster (без меток, без proba)."""
    fn = info["feature_names"]
    num_cols = info["num_cols"]
    base = df_new.copy()
    id_col = None
    for cand in ("customerID", "cust_id", "id", "ID", "Id"):
        if cand in base.columns:
            id_col = base[cand]
            break
    task = info.get("task", "classification")
    missing = [c for c in num_cols if c not in base.columns]
    if missing:
        raise ValueError(f"В тестовом файле нет числовых колонок: {missing}. Нужны те же фичи (цель не нужна).")
    med = info.get("medians") or {}
    X_num = base[num_cols].fillna(med).values.astype(float)
    X_num = info["scaler"].transform(X_num)
    dummy_target = fn[len(num_cols):]
    src_cats = [c for c in (info.get("_src_cats") or []) if c in base.columns]
    X_cat = pd.get_dummies(base[src_cats], drop_first=True, dtype=int) if src_cats else pd.DataFrame(index=base.index)
    X_cat = X_cat.reindex(columns=dummy_target, fill_value=0)
    X = pd.DataFrame(np.hstack([X_num, X_cat.values]), columns=fn)
    if task == "regression":
        yp = model.predict(X)
        out = pd.DataFrame({"value": np.round(yp, 4)})
        if id_col is not None:
            out.insert(0, "id", id_col.values)
        return out
    if task == "clustering":
        lab = model.predict(X) if hasattr(model, "predict") else model.fit_predict(X)
        out = pd.DataFrame({"cluster": np.asarray(lab).astype(int)})
        if id_col is not None:
            out.insert(0, "id", id_col.values)
        return out
    proba = model.predict_proba(X)
    n_classes = proba.shape[1]
    labels = info["classes"]
    if n_classes == 2:
        cls = (proba[:, 1] >= threshold).astype(int)
        out = pd.DataFrame({"proba": np.round(proba[:, 1], 4), "class": cls})
        out["class"] = out["class"].map({0: labels[0], 1: labels[1]})
    else:
        idx = proba.argmax(axis=1)
        out = pd.DataFrame({"proba": np.round(proba.max(axis=1), 4), "class": idx})
        out["class"] = out["class"].map({i: labels[i] for i in range(n_classes)})
    if id_col is not None:
        out.insert(0, "id", id_col.values)
    return out

# --- экспорт ноутбука (шаг 8) ----------------------------------------
def _b64_png(fig) -> str:
    """matplotlib fig -> base64 PNG (для вставки картинкой в markdown-ячейку). Agg, без файла."""
    import io, base64
    import matplotlib.pyplot as _plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    _plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"

def _md_table(results: list[dict]) -> str:
    """Markdown-таблица метрик из результатов шага 5 (агрегаты; sec не пишем)."""
    if not results:
        return "- (нет результатов — шаг 5 не выполнен)"
    keys = sorted({k for r in results for k in (r.get("metrics") or {}) if k != "sec"})
    if not keys:
        return "\n".join(f"- {r['name']}: (без метрик)" for r in results)
    head = "| модель | " + " | ".join(keys) + " |"
    sep = "| --- " * (len(keys) + 1) + "|"
    body = "\n".join("| " + r["name"] + " | " + " | ".join(str(r.get("metrics", {}).get(k, "—")) for k in keys) + " |" for r in results)
    return "\n".join([head, sep, body])

def _chart_png(fn):
    """Один график -> base64-PNG; любое исключение -> '' (отчёт не падает из-за картинки)."""
    try:
        return fn
    except Exception:
        return ""

def _draw_dist(counts) -> str:
    """Распределение цели (посчитано в сессии) -> base64 PNG. >15 классов -> топ-15 + «остальные»."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not (isinstance(counts, dict) and counts):
        return ""
    items = sorted(counts.items(), key=lambda kv: -int(kv[1]))
    total = sum(int(v) for _, v in items)
    if len(items) > 15:
        rest = total - sum(int(v) for _, v in items[:15])
        items = items[:15]
        if rest > 0:
            items.append(("остальные", rest))
    labels = ["(пропуски)" if isinstance(k, float) and k != k else str(k) for k, _ in items]
    vals = [int(v) for _, v in items]
    fig, ax = plt.subplots(figsize=(max(6.2, len(items) * 1.05), 3.8))
    cmap = plt.cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(items))]
    bars = ax.bar(range(len(items)), vals, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_title("Распределение цели (посчитано в сессии, шаг 2)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fs_a = max(5, 8 - len(items) * 0.28)
    for b, v in zip(bars, vals):
        ax.text(b.get_x + b.get_width / 2, v, str(v), ha="center", va="bottom", fontsize=fs_a)
    fig.tight_layout(pad=1.1)
    return _b64_png(fig)

def _draw_heatmap(df_plot, title, labels=None, fmt=".2f") -> str:
    """Тепловая карта (корреляции / матрица связи / confusion matrix, 0..1) -> base64 PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not (isinstance(df_plot, pd.DataFrame) and df_plot.shape[0] >= 2 and df_plot.shape[1] >= 2):
        return ""
    n = df_plot.shape[1]
    vals = np.asarray(df_plot.values, dtype=float)
    fig, ax = plt.subplots(figsize=(max(6.4, n * 0.78), max(4.7, n * 0.56)))
    im = ax.imshow(np.clip(vals, 0, 1), cmap="coolwarm", vmin=0, vmax=1, aspect="auto")
    fs = max(6, 9 - n * 0.14)
    ax.set_xticks(range(len(df_plot.columns)))
    ax.set_xticklabels(df_plot.columns, rotation=45, ha="right", fontsize=fs)
    ax.set_yticks(range(len(df_plot.index)))
    ax.set_yticklabels(df_plot.index, fontsize=fs)
    if labels is not None and len(labels):
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([str(l) for l in labels], rotation=45, ha="right", fontsize=fs)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([str(l) for l in labels], fontsize=fs)
    ax.set_title(title)
    ann_fs = max(5, 8 - n * 0.12)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if not np.isfinite(v):
                continue
            color = "white" if abs(v) > 0.55 else "black"
            ax.text(j, i, f"{v:{fmt}}", ha="center", va="center", fontsize=ann_fs, color=color)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    try:
        fig.tight_layout(pad=1.1)
    except Exception:
        fig.subplots_adjust(right=0.86, bottom=0.26)
    return _b64_png(fig)

def _md_img_cell(title: str, uri: str, note: str = "") -> str:
    if not uri:
        return ""
    return f"### {title}\n\n![{title}]({uri})\n\n{note}".rstrip()

def export_notebook(info: dict, results: list[dict], best_i: int | None, sid: str, mode: str, counts=None, corr=None,
                    assoc=None, profile_lines=None, stop_reason: str = "", warnings=None, candidates=None,
                    feat_count: int | None = None, fig_target=None, fig_corr=None, fig_assoc=None, fig_scatter=None,
                    fig_box=None, fig_hist=None, fig_imp=None, cm=None, cm_labels=None, scatter_x: str | None = None,
                    scatter_y: str | None = None, hist_col: str | None = None, dtypes_rows=None, profile=None,
                    pred_summary: str | None = None, journal_lines=None, source_label: str = "демо", png_scatter=None,
                    png_box=None, png_hist=None, png_imp=None, png_dist=None, png_corr=None, png_assoc=None,
                    test_summary: str | None = None, fig_clust_pca=None, fig_resid=None, fig_clf_pca=None) -> str:
    """Отчёт сессии в виде блокнота — «как на странице»: те же артефакты, что видел пользователь, структурированными
    ячейками. Строки исходной таблицы в файл НЕ пишутся (жёсткое ): только агрегаты. PNG — пиксели графиков
    страницы, не строки датасета. Графики self-sufficient: dist — px.bar() по счётчикам, corr/assoc/cm — px.imshow() по
    матрицам. При ошибке kaleido — matplotlib-фолбэк (Agg). Один битый график даёт пустую ячейку, а не падение.
    Пишет exports/<sid>_C1.ipynb."""
    import nbformat
    os.makedirs(os.path.join(ROOT_DIR, "exports"), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    task = (info or {}).get("task", "classification")
    best = (results or [])[best_i] if (results and best_i is not None) else None
    best_txt = (best["name"] if best else "—") + (f" — {best['why']}" if best and best.get("why") else "")
    warn_txt = "\n".join(f"-  {w}" for w in (warnings or [])) or "- предупреждений нет"
    cand_txt = "\n".join(f"- **{c.name}** — {c.why}" for c in (candidates or [])) or "- (кандидаты не посчитаны — шаг 4 не выполнен)"
    task_label = {"regression": "регрессия — цель числовая, >15 уникальных (ожидаемое значение, не класс)",
                  "clustering": "кластеризация — цели нет (группы без меток, метрика silhouette, не accuracy)",
                  "classification": "классификация — цель категориальная / ≤15 уникальных"}.get(task, task)
    prof = profile or {}
    shape_txt = (f"{prof.get('rows', '?')} строк × {prof.get('cols', '?')} колонок · пропусков {prof.get('missing', '?')} · "
                f"дисбаланс {prof.get('imbalance', '?')}:1 · утечка {prof.get('leak', '—')}") if prof else "профиль не собран (шаг 1)"
    dtypes_txt = "\n".join(f"- `{r.get('колонка', r.get('col', ''))}` — {r.get('тип', r.get('dtype', '?'))} · "
                           f"уникальных {r.get('уникальных', r.get('unique', '?'))} · пропусков {r.get('пропусков', r.get('missing', '?'))}"
                           for r in (dtypes_rows or [])) or "- (типы не показаны — шаг 0/2)"
    n_feat = feat_count if isinstance(feat_count, int) else (info or {}).get("n_features")
    imp_txt = ""
    if fig_imp is not None or isinstance(feat_count, (list, tuple, dict)):
        pass
    imp_lines = []
    if isinstance(feat_count, dict) and feat_count:
        imp_lines = [f"- {n}: {float(v):.3f}" for n, v in sorted(feat_count.items(), key=lambda kv: -float(kv[1]))[:12]]
    imp_txt = ("\n".join(imp_lines)) if imp_lines else (f"- признаков после предобработки: {n_feat}" if isinstance(n_feat, int) else "")

    # --- картинки: plotly-фигура сессии → готовые PNG-байты (Agg, «как на странице») → из агрегатов → matplotlib-фолбэк.
    def _uri(fig=None, agg_kind=None, png_bytes=None, **agg):
        b = png_bytes or fig_png(fig) or (_png_from_agg(agg_kind, **agg) if agg_kind else None)
        return _data_uri(b) if isinstance(b, (bytes, bytearray)) else ""
    dist_uri = _uri(fig_target, "dist", png_bytes=png_dist, counts=counts)
    corr_uri = _uri(fig_corr, "corr", png_bytes=png_corr, corr=corr)
    assoc_uri = _uri(fig_assoc, "assoc", png_bytes=png_assoc, assoc=assoc)
    cm_uri = _uri(agg_kind="cm", cm=cm, cm_labels=cm_labels) if (cm is not None and cm_labels) else ""
    scatter_uri = _uri(fig_scatter, png_bytes=png_scatter)
    box_uri = _uri(fig_box, png_bytes=png_box)
    hist_uri = _uri(fig_hist, png_bytes=png_hist)
    imp_uri = _uri(fig_imp, "imp", png_bytes=png_imp, counts=feat_count if isinstance(feat_count, dict) else None)

    nb = nbformat.v4.new_notebook()
    nb.metadata.setdefault("kernelspec", {"name": "python3", "display_name": "Python 3"})
    cells = [
        nbformat.v4.new_markdown_cell(
            f"# ИИ-помощник «Машинное обучение» — отчёт сессии `{sid}` · режим «{mode}»\n\n"
            f"**Задача сессии:** {task} — {task_label}.\n**Источник:** {source_label}. "
            f"**Строк × колонок:** {shape_txt}.\n**Признаков после предобработки:** {n_feat if isinstance(n_feat, int) else '—'}.\n\n"
            "**Как получено.** Детерминированный пайплайн:\n"
            "- seed=42, фикс-порядок моделей → тот же CSV даёт ту же лучшую (воспроизводимость);\n"
            "- split 70/30 stratify по цели; OneHot ≤15 категорий + StandardScaler (только исходные числовые);\n"
            "- в файл идут агрегаты сессии (счётчики, матрицы 0..1, метрики, имена/типы колонок). "
            "Строки исходной таблицы **не пишутся**; журнал сессии и LLM-слой строк не получают.\n\n"
            "**Журнал сессии:** `logs/<sid>.csv` (без строк данных).\n"),
        nbformat.v4.new_markdown_cell(
            "## Шаг 0–1 · Паспорт и стоп-сигналы\n\n" + shape_txt + "\n\n"
            + (dtypes_txt + "\n\n" if dtypes_rows else "")
            + "\n".join(profile_lines or ["- (паспорт не собран — шаг 1 не выполнен)"]) + "\n\n"
            + (f"**СТОП:** {stop_reason}" if stop_reason else "- стоп-сигналов нет: дисбаланс ≤10:1, утечки нет, строк ≥50.") + "\n\n"
            "Стоп-сигналы останавливают разбор **до** обучения (не «обучить на мусоре»):\n"
            "- дисбаланс цели >10:1;\n- признак, позлементно равный цели (утечка);\n- меньше 50 строк.\n"
            "Текст стоп-линии — а не падение."),
        nbformat.v4.new_markdown_cell(
            f"## Шаги 3–4 · Тип задачи и выбор моделей\n\n"
            f"- Задача: **{task}** — {task_label}.\n"
            "- Определение детерминированное (цель в rules/task.py):\n"
            " - категориальная/bool цель или числовая ≤15 уникальных → классификация;\n"
            " - числовая >15 уникальных → регрессия;\n"
            " - цели нет → кластеризация.\n"
            "- Кандидаты (порядок фиксирован → воспроизводимость выбора лучшей):\n\n" + cand_txt + "\n\n"
            "- >1.5:1 → `class_weight='balanced'`; ≤1.5:1 → порог 0.5.\n"
            "- «Наставник» добавляет GradientBoosting/ExtraTrees/AdaBoost/KNN/SVC (или регрессорные версии) — "
            "та же открытая сетка (`rules/task.py`, `mentor_variants()`).\n\n" + warn_txt),
        nbformat.v4.new_markdown_cell("## Шаг 2 · EDA — как на странице (plotly, посчитано в сессии)\n\n"
                                      "Графики: распределение цели, корреляции |r|, матрица связи, scatter/box/hist — "
                                      "ровно те фигуры, что рисовались в интерфейсе."),
    ]
    if dist_uri:
        cells.append(nbformat.v4.new_markdown_cell("### Распределение цели (шаг 2)\n\n![цель](" + dist_uri + ")"))
    if corr_uri:
        cells.append(nbformat.v4.new_markdown_cell("### Корреляции числовых признаков (шаг 2)\n\n![corr](" + corr_uri + ")"))
    if assoc_uri:
        cells.append(nbformat.v4.new_markdown_cell("### Матрица связи всех колонок (шаг 2c)\n\n![assoc](" + assoc_uri + ")"))
    if scatter_uri and scatter_x and scatter_y:
        cells.append(nbformat.v4.new_markdown_cell(f"### {scatter_x} vs {scatter_y} (шаг 2b, цвет = цель)\n\n![scatter]({scatter_uri})"))
    if hist_uri and hist_col:
        cells.append(nbformat.v4.new_markdown_cell(f"### Гистограмма «{hist_col}» (шаг 2b)\n\n![hist]({hist_uri})"))
    if box_uri:
        cells.append(nbformat.v4.new_markdown_cell("### Признак по классам цели (шаг 2b)\n\n![box](" + box_uri + ")"))
    cells.append(nbformat.v4.new_markdown_cell(
        "## Шаг 3 · Предобработка (OneHot ≤15 · StandardScaler · 70/30 · seed=42)\n\n"
        f"- Фич после кодирования: **{n_feat if isinstance(n_feat, int) else '—'}**; "
        f"отброшено категорий >15: {(info or {}).get('dropped_cat') or '—'}.\n"
        f"- Классы: {(info or {}).get('classes', ['—'])}.\n\n" + warn_txt))
    cells.append(nbformat.v4.new_markdown_cell(
        "## Шаги 5–6 · Метрики (посчитаны в сессии) и лучшая модель\n\n" + _md_table(results) + "\n\n"
        f"**Лучшая:** {best_txt}\n\n"
        " — `compare_best()`:\n"
        "- f1 (классификация) → r2 (регрессия) → silhouette (кластеризация);\n"
        "- None-метрики — в конец; при равенстве — фиксированный порядок списка.\n\n"
        "Это и есть «почему эта, а не соседняя»."))
    if imp_uri and imp_txt:
        cells.append(nbformat.v4.new_markdown_cell("### Важность признаков («Наставник», топ-12)\n\n" + imp_txt + "\n\n![imp](" + imp_uri + ")"))
    elif imp_txt:
        cells.append(nbformat.v4.new_markdown_cell("### Важность признаков («Наставник», топ-12)\n\n" + imp_txt))
    if cm_uri:
        cells.append(nbformat.v4.new_markdown_cell("### Confusion matrix (тест, сессия)\n\n![cm](" + cm_uri + ")"))
    # --- Шаг 6: графики «по факту обучения» (PCA кластеров / остатки регрессии / PCA классов) ---
    def _step6_cell(title, uri, note):
        return nbformat.v4.new_markdown_cell(f"### Шаг 6 · {title}\n\n![{title}]({uri})\n\n{note}")
    _ac_pngs = analysis_charts_png(info, results, best_i if best_i is not None else compare_best(results))
    clust_uri = _uri(fig=fig_clust_pca, png_bytes=_ac_pngs.get("clust_pca"))
    resid_uri = _uri(fig=fig_resid, png_bytes=_ac_pngs.get("resid"))
    clf_uri = _uri(fig=fig_clf_pca, png_bytes=_ac_pngs.get("clf_pca"))
    if clust_uri:
        cells.append(_step6_cell("кластеризация: PCA(2), цвет = кластер (трейн)",
                                 clust_uri,
                                 "Плотные облака по отдельности — кластеры получились; всё вперемешку — silhouette низкий. "
                                 "Две панели (KMeans/GMM) — согласны ли модели друг с другом."))
    if resid_uri:
        cells.append(_step6_cell("регрессия: факт vs предсказание и остатки vs предсказание (тест)",
                                 resid_uri,
                                 "Левая панель: точки на y=x — точное предсказание (R2 — насколько плотно облако к диагонали). "
                                 "Правая: честный тест на «выучил или шум» — хорошо облако случайно вокруг нуля без узора "
                                 "(воронка/дуга = систематическая потеря)."))
    if clf_uri:
        cells.append(_step6_cell("классификация: PCA(2) теста — истинный класс vs предсказанный",
                                 clf_uri,
                                 "Где справа класс «залезает» на место другого в проекции, где слева всё чисто — там модель путает. "
                                 "Разделение видно глазами уже в 2D — сигнал сильный (это проекция, не 100D)."))
    if pred_summary:
        cells.append(nbformat.v4.new_markdown_cell("## Шаг 7 · Предсказание на тесте\n\n" + pred_summary))
    if journal_lines:
        cells.append(nbformat.v4.new_markdown_cell("## Журнал сессии (без строк данных)\n\n```\n" + "\n".join(journal_lines[-40:]) + "\n```"))
    if test_summary:
        cells.append(nbformat.v4.new_markdown_cell("## Тест по работе (агрегат)\n\n" + test_summary))
    cells.append(nbformat.v4.new_code_cell(
        "# Воспроизводимый пайплайн (seed=42; те же шаги, что в интерфейсе — реальные имена API)\n"
        "import pandas as pd\nfrom tools.pipeline import load_source(), profile_df(), preprocess(), train_evaluate(), compare_best(), predict_new(), export_notebook()\n"
        "from rules.task import detect_task(), imbalance_ratio(), select_candidates()\n\n"
        "df = load_source('demo_churn')  # ключ реестра DEMOS: 'demo_churn'|'demo_reg'|'demo_clust'|'demo_multiclass'\n"
        "target = 'Churn'  # шаг 0: цель в интерфейсе (у своего CSV — selectbox «Шаг 0»)\n"
        "prof = profile_df(df, target)  # паспорт + стоп-сигналы (печатает, не падает)\n"
        "for line in prof['lines']: print(line)\n"
        "if prof['stop']: print('СТОП:', prof['stop_reason'])  # разбор остановлен ДО обучения\n"
        "info = preprocess(df, target, 42, mode='pupil')  # OneHot<=15 + StandardScaler + split 70/30 stratify; mode='mentor' — сетка Наставника\n"
        "task, _ = detect_task(df, target)\n"
        "ratio = imbalance_ratio(df[target].dropna())\n"
        "cands = select_candidates(task, ratio, info['n_features'], mode='pupil')\n"
        "results = train_evaluate(info, 42)  # 3 кандидата (Ученик) / сетка Наставника\n"
        "best_i = compare_best(results)  # f1 -> r2 -> silhouette; None в конец\n"
        "print(results[best_i]['name'], results[best_i]['metrics'])\n"
        "# pred = predict_new(test_df, info, results[best_i]['model'])  # шаг 7 -> predictions.csv\n"
        "# export_notebook(info, results, best_i, sid, mode, counts=..., corr=..., assoc=..., dtypes_rows=..., profile=..., journal_lines=..., source_label=...)  # этот файл"))
    nb.cells = cells
    path = os.path.join(ROOT_DIR, "exports", f"{sid}_C1.ipynb")
    os.makedirs(os.path.join(ROOT_DIR, "exports"), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return nbformat.writes(nb)

def _cm_fig(cm, labels):
    """Confusion matrix (агрегат 0..N) -> plotly px.imshow() Figure; None при нехватке данных/ошибке."""
    try:
        import numpy as _np
        import plotly.express as _px
        arr = _np.array(cm)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return None
        labs = [str(l) for l in (labels or range(arr.shape[0]))]
        fig = _px.imshow(arr.round(0), x=labs, y=labs, text_auto=True, aspect="auto",
                         title="Confusion matrix (тест, сессия)")
        fig.update_layout(font_size=11)
        return fig
    except Exception:
        return None

# --- PNG-кнопка в самом Streamlit (шаг 2b/2c/5): matplotlib Agg, скачивание bytes ----------
def _b64_to_bytes(data_uri: str) -> bytes:
    import base64 as _b64
    return _b64.b64decode(data_uri.split(",", 1)[1]) if data_uri and "," in data_uri else b""

def fig_png(fig) -> bytes | None:
    """plotly Figure -> PNG bytes, «как на страничке». Порядок: fig.to_image -> kaleido -> None."""
    if fig is None:
        return None
    try:
        return fig.to_image(format="png", scale=1.6)
    except Exception:
        pass
    try:
        import kaleido  # noqa: F401
        import asyncio as _asyncio
        import tempfile as _tf
        if hasattr(kaleido, "get_fig"):
            b = kaleido.get_fig(fig, format="png", scale=1.6)
            return bytes(b) if isinstance(b, (bytes, bytearray)) else None
        tmp = os.path.join(_tf.gettempdir, f"ml_png_{os.getpid}_{id(fig)}.png")
        _asyncio.run(kaleido.write_fig(fig, tmp, format="png", scale=1.6))
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            with open(tmp, "rb") as f:
                return f.read()
    except Exception:
        return None
    return None

def _data_uri(png=None) -> str:
    """bytes (PNG) / data-uri str / None -> data:image/png;base64,... строка ('' при пустом)."""
    if not png:
        return ""
    if isinstance(png, str):
        return png if png.startswith("data:image/") else "data:image/png;base64," + png
    import base64 as _b64
    return "data:image/png;base64," + _b64.b64encode(png).decode("ascii")

def _png_from_agg(kind: str, counts=None, corr=None, assoc=None, cm=None, cm_labels=None) -> bytes | None:
    """PNG «как на страничке» из АГРЕГАТОВ (без строк df): dist — plotly px.bar() по счётчикам,
    corr/assoc/cm — heatmap по матрице. При любой проблеме — matplotlib (Agg), который НЕ требует kaleido."""
    try:
        import plotly.express as px
        if kind == "dist" and isinstance(counts, dict) and counts:
            items = sorted(counts.items(), key=lambda kv: -int(kv[1]))
            if len(items) > 15:
                total = sum(int(v) for _, v in items)
                rest = total - sum(int(v) for _, v in items[:15])
                items = items[:15]
                if rest > 0:
                    items.append(("остальные", rest))
            cdf = pd.DataFrame({"значение": [str(k) for k, _ in items], "счётчик": [int(v) for _, v in items]})
            b = fig_png(px.bar(cdf, x="значение", y="счётчик", title="Распределение цели (посчитано в сессии, шаг 2)",
                               color_discrete_sequence=["#e45756", "#f58518", "#54a24b", "#4c78a8", "#e8c1a0", "#72b7b2",
                                                        "#ff9da7", "#9d755d", "#bab0ac", "#864d7d"][: max(3, len(items))]))
            if b:
                return b
        if kind in ("corr", "assoc", "cm") and isinstance(corr if kind == "corr" else (assoc if kind == "assoc" else cm), (pd.DataFrame, np.ndarray)):
            mat = corr if kind == "corr" else (assoc if kind == "assoc" else cm)
            mdf = mat if isinstance(mat, pd.DataFrame) else pd.DataFrame(mat)
            if mdf.shape[0] >= 2 and mdf.shape[1] >= 2:
                title = ("Корреляции числовых признаков (|r|, посчитано в сессии, шаг 2)" if kind == "corr"
                         else ("Матрица связи всех колонок (|r| / V / η, 0..1, шаг 2c)" if kind == "assoc"
                               else "Confusion matrix (тест, сессия)"))
                b = fig_png(px.imshow(mdf.round(2), text_auto=True, aspect="auto", title=title,
                                        color_continuous_scale="turbo"))
                if b:
                    return b
    except Exception:
        pass
    # --- matplotlib-фолбэк (Agg): без kaleido, гарантированно рисует --------------------
    try:
        import matplotlib.pyplot as plt
        if kind == "dist":
            return _chart_png(lambda: _draw_dist(counts)) if isinstance(counts, dict) and counts else None
        if kind == "corr" and isinstance(corr, pd.DataFrame) and corr.shape[0] >= 2 and corr.shape[1] >= 2:
            return _chart_png(lambda: _draw_heatmap(corr, "Корреляции числовых признаков (|r|, посчитано в сессии, шаг 2)"))
        if kind == "assoc" and isinstance(assoc, pd.DataFrame) and assoc.shape[0] >= 2 and assoc.shape[1] >= 2:
            return _chart_png(lambda: _draw_heatmap(assoc, "Матрица связи всех колонок (|r|/V/η, 0..1, шаг 2c)"))
        if kind == "cm" and cm is not None and cm_labels:
            arr = np.array(cm)
            if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
                labs = [str(l) for l in cm_labels]
                return _chart_png(lambda: _draw_heatmap(pd.DataFrame(arr, index=labs, columns=labs),
                                                        "Confusion matrix (тест, сессия)", labels=labs, fmt=".0f"))
        return None
    except Exception:
        return None
    return None

def _md_img(title: str, uri: str, note: str = "") -> str:
    if not uri:
        return ""
    return f"### {title}\n\n![{title}]({uri})\n\n{note}"

def _ply_png(fig) -> str:
    """plotly Figure -> data:image/png;base64 (для markdown-ячейки отчёта). Пусто при ошибке."""
    b = fig_png(fig)
    if not b:
        return ""
    import base64 as _b64
    return "data:image/png;base64," + _b64.b64encode(b).decode("ascii")

def _png_bytes(fig) -> bytes:
    import io
    import matplotlib.pyplot as _plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    _plt.close(fig)
    return buf.getvalue()

def chart_png(kind: str, df=None, target=None, x=None, y=None, counts=None, corr=None, assoc=None, col=None, cm=None,
              labels=None) -> bytes | None:
    """Нарисовать тот же «посчитанный» график в PNG (matplotlib Agg) для кнопки «Сохранить PNG» в UI. kinds:
    dist, hist, corr, assoc, scatter, box, cm. Возвращает bytes (для st.download_button); None — если нечего рисовать."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io as _io
    except Exception:
        return None
    if kind == "dist" and (isinstance(counts, dict) and counts or (df is not None and target and target in df.columns)):
        cnt = counts if isinstance(counts, dict) and counts else df[target].value_counts(dropna=False).to_dict()
        items = sorted(cnt.items(), key=lambda kv: -int(kv[1]))
        total = sum(int(v) for _, v in items)
        if len(items) > 15:
            rest = total - sum(int(v) for _, v in items[:15])
            items = items[:15]
            if rest > 0:
                items.append(("остальные", rest))
        labels = ["(пропуски)" if isinstance(k, float) and k != k else str(k) for k, _ in items]
        vals = [int(v) for _, v in items]
        fig, ax = plt.subplots(figsize=(max(6.2, len(items) * 1.05), 3.8))
        cmap = plt.cm.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(len(items))]
        bars = ax.bar(range(len(items)), vals, color=colors, edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_title("Распределение цели (шаг 2, сессия)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fs_a = max(5, 8 - len(items) * 0.28)
        for b, v in zip(bars, vals):
            ax.text(b.get_x + b.get_width / 2, v, str(v), ha="center", va="bottom", fontsize=fs_a)
        fig.tight_layout(pad=1.1)
        return _png_bytes(fig)
    if kind == "hist" and df is not None and col and col in df.columns and df[col].dtype.kind in "iufc":
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.hist(df[col].dropna(), bins=25, color="#4c72b0", edgecolor="white", linewidth=0.3)
        ax.set_title(f"Гистограмма «{col}» (шаг 2b, сессия)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout(pad=1.1)
        return _png_bytes(fig)
    if kind == "corr" and isinstance(corr, pd.DataFrame) and corr.shape[1] >= 2:
        return _b64_to_bytes(_draw_heatmap(corr, "Корреляции числовых признаков (|r|, шаг 2, сессия)"))
    if kind == "assoc" and isinstance(assoc, pd.DataFrame) and assoc.shape[1] >= 2:
        return _b64_to_bytes(_draw_heatmap(assoc, "Матрица связи колонок (|r|/V/η, 0..1, шаг 2c, сессия)"))
    if kind == "scatter" and df is not None and x and y and x in df.columns and y in df.columns:
        fig, ax = plt.subplots(figsize=(6.3, 4.3))
        smp = df.sample(min(1500, len(df)), random_state=42) if len(df) > 1500 else df
        if target and target in df.columns and (df[target].dtype == object or df[target].nunique() <= 15):
            cats = smp[target].astype("category").cat.codes.values
            ax.scatter(smp[x], smp[y], c=cats, cmap="tab10", s=14, alpha=0.55)
            ax.set_title(f"{x} vs {y} (цвет = {target}, сессия)")
        else:
            ax.scatter(smp[x], smp[y], s=14, alpha=0.55, color="#4c72b0")
            ax.set_title(f"{x} vs {y} (шаг 2b, сессия)")
        ax.grid(alpha=0.25)
        fig.tight_layout(pad=1.1)
        return _png_bytes(fig)
    if kind == "box" and df is not None and target and target in df.columns:
        numc0 = [c for c in df.select_dtypes(include="number").columns.tolist() if c != target]
        if numc0:
            uniq = df[target].dropna().unique().tolist()[:10]
            groups = [df.loc[df[target] == v, numc0[0]].dropna().values for v in uniq if v in df[target].values]
            if groups:
                fig, ax = plt.subplots(figsize=(6.3, 4.0))
                ax.boxplot(groups, tick_labels=[str(v) for v in uniq], patch_artist=True,
                           boxprops=dict(facecolor="#4c72b0", alpha=0.6))
                ax.set_title(f"«{numc0[0]}» по «{target}» (шаг 2b, сессия)")
                ax.grid(axis="y", alpha=0.3)
                ax.set_axisbelow(True)
                fig.tight_layout(pad=1.1)
                return _png_bytes(fig)
    if kind == "cm" and cm is not None and labels:
        fig, ax = plt.subplots(figsize=(4.6, 4.1))
        arr = np.array(cm)
        im = ax.imshow(arr, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title("Confusion matrix (тест, сессия)")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, str(int(arr[i, j])), ha="center", va="center", fontsize=8,
                        color="white" if arr[i, j] > arr.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        fig.tight_layout(pad=1.1)
        return _png_bytes(fig)
    return None


# --- Шаг 6: «что видно по факту обучения» — графики из настоящих результатов ----
def _pca_matrix(X, fit_X=None):
    """Числовой фрейм (X) -> PCA(2) массив n×2. fit_X — на чём fit (для теста: трейн); иначе fit на X.
    NaN -> 0, защита от падающих колонок. Возвращает (pca, arr2d) или (None, None) при ошибке."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        if X is None:
            return None, None
        xf = pd.DataFrame(X).select_dtypes(include="number").fillna(0)
        if xf.shape[1] < 2:
            return None, None
        if fit_X is not None:
            fit_f = pd.DataFrame(fit_X).select_dtypes(include="number").fillna(0)
            if fit_f.shape[1] < 2:
                return None, None
            scaler = StandardScaler().fit(fit_f.values)
            pca = PCA(n_components=2, random_state=42).fit(scaler.transform(fit_f.values))
            arr = pca.transform(scaler.transform(xf.values))
        else:
            scaler = StandardScaler().fit(xf.values)
            pca = PCA(n_components=2, random_state=42).fit(scaler.transform(xf.values))
            arr = pca.transform(scaler.transform(xf.values))
        return pca, arr
    except Exception:
        return None, None


def _class_colors(n):
    """n различимых цветов (tab10 + тёмная палитра) для дискретных классов/кластеров."""
    base = ["#4c78a8", "#e45756", "#54a24b", "#f58518", "#72b7b2", "#e8c1a0", "#9d755d", "#ff9da7", "#864d7d", "#bab0ac"]
    if n <= len(base):
        return base[:n]
    return [f"hsl({int(360 * k / n)}, 68%, 48%)" for k in range(n)]


def _clust_pca_fig(info, results, best_i=None):
    """Кластеризация: PCA(2) точек трейна, цвет = кластер. Если в результатах обе модели (KMeans и GMM) —
    2 панели «KMeans vs GMM» на одной выборке (что выбрали бы разные модели). plotly Figure или None."""
    try:
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        X = info.get("X_train")
        pca, arr = _pca_matrix(X)
        if arr is None:
            return None
        rows = [r for r in (results or []) if r.get("model") is not None]
        if not rows:
            return None
        labels = {}
        for r in rows:
            m = r["model"]
            try:
                lab = m.predict(X) if hasattr(m, "predict") else m.fit_predict(X)
                labels[r["name"]] = np.asarray(lab).astype(int)
            except Exception:
                pass
        if not labels:
            return None
        names = list(labels)
        if True:  # одна диаграмма PCA — первая/лучшая модель кластеризации (без панелей «рядом»)
            lab = labels[names[0]]
            uniq = sorted(set(int(v) for v in lab))
            colors = _class_colors(len(uniq))
            traces = [go.Scatter(x=arr[lab == c, 0], y=arr[lab == c, 1], mode="markers",
                                 marker=dict(color=colors[i], size=5, opacity=0.65), name=f"кластер {c}")
                      for i, c in enumerate(uniq)]
            fig = go.Figure(traces)
            fig.update_layout(title=f"Шаг 6 · кластеры «{names[0]}» в PCA(2) (трейн, цвет = кластер)",
                              margin=dict(l=10, r=10, t=40, b=10), height=460, xaxis_title="PCA1", yaxis_title="PCA2")
            return fig
        fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.16)
        for i, name in enumerate(names, start=1):
            lab = labels[name]
            uniq = sorted(set(int(v) for v in lab))
            colors = _class_colors(len(uniq))
            for j, c in enumerate(uniq):
                mask = lab == c
                fig.add_trace(go.Scatter(x=arr[mask, 0], y=arr[mask, 1], mode="markers",
                                         marker=dict(color=colors[j], size=5, opacity=0.65),
                                         name=f"кластер {c}", legendgroup=f"g{i}", showlegend=(i == 1)),
                              row=1, col=i)
        fig.update_layout(title="Шаг 6 · кластеризация: одна и та же выборка, разные модели (PCA 2D, цвет = кластер)",
                          margin=dict(l=10, r=10, t=40, b=10), height=460, showlegend=True)
        fig.update_xaxes(title_text="PCA1")
        fig.update_yaxes(title_text="PCA2")
        return fig
    except Exception:
        return None


def _reg_resid_fig(info, results, best_i):
    """Регрессия: «факт vs предсказание» и «остатки vs предсказание» лучшей модели на тесте. plotly Figure (2 панели) или None."""
    try:
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        Xte = info.get("X_test")
        yte = info.get("y_test")
        if Xte is None or yte is None or not results or best_i is None:
            return None
        m = results[best_i].get("model")
        if m is None:
            return None
        yp = np.asarray(m.predict(Xte)).ravel()
        yv = np.asarray(yte).ravel()
        if len(yp) != len(yv) or len(yp) == 0:
            return None
        resid = yv - yp
        fig = make_subplots(rows=1, cols=2, subplot_titles=["факт vs предсказание (тест)", "остатки vs предсказание (тест)"],
                            horizontal_spacing=0.18)
        fig.add_trace(go.Scatter(x=yp, y=yv, mode="markers", marker=dict(color="#4c78a8", size=5, opacity=0.55),
                                 name="объекты"), row=1, col=1)
        lo, hi = float(min(yp.min(), yv.min())), float(max(yp.max(), yv.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#d9534f", dash="dash"),
                                 name="y = x"), row=1, col=1)
        fig.add_trace(go.Scatter(x=yp, y=resid, mode="markers", marker=dict(color="#54a24b", size=5, opacity=0.55),
                                 name="остаток"), row=1, col=2)
        fig.add_trace(go.Scatter(x=[yp.min(), yp.max()], y=[0, 0], mode="lines", line=dict(color="#d9534f", dash="dash"),
                                 name="0"), row=1, col=2)
        fig.update_xaxes(title_text="предсказание", row=1, col=1)
        fig.update_yaxes(title_text="факт", row=1, col=1)
        fig.update_xaxes(title_text="предсказание", row=1, col=2)
        fig.update_yaxes(title_text="остаток = факт − предсказание", row=1, col=2)
        r2v = (results[best_i].get("metrics") or {}).get("r2")
        r2_txt = f"R2={r2v}" if r2v is not None else "R2=—"
        fig.update_layout(title=f"Шаг 6 · регрессия: «{results[best_i]['name']}» — {r2_txt} (тест, одни и те же точки на обеих панелях)",
                          margin=dict(l=10, r=10, t=40, b=10), height=460, showlegend=False)
        return fig
    except Exception:
        return None


def _clf_pca_fig(info, results, best_i):
    """Классификация: PCA(2) теста, цвет = истинный класс (панель 1) и предсказанный класс (панель 2).
    Видно, где модель «путает» классы в проекции. plotly Figure или None."""
    try:
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        Xte = info.get("X_test")
        yte = info.get("y_test")
        classes = info.get("classes")
        if Xte is None or yte is None or not results or best_i is None:
            return None
        m = results[best_i].get("model")
        if m is None:
            return None
        pca, arr = _pca_matrix(Xte, fit_X=info.get("X_train"))
        if arr is None:
            return None
        ytrue = np.asarray(yte).astype(int)
        ypred = np.asarray(m.predict(Xte)).astype(int)
        labs = classes if classes else [str(i) for i in range(int(max(ytrue.max(), ypred.max())) + 1)]

        def _panel(yv, legend=True):
            uniq = sorted(set(int(v) for v in yv))
            colors = _class_colors(len(uniq))
            traces = []
            for i, c in enumerate(uniq):
                mask = yv == c
                name = labs[c] if c < len(labs) else str(c)
                traces.append(go.Scatter(x=arr[mask, 0], y=arr[mask, 1], mode="markers",
                                         marker=dict(color=colors[i], size=5, opacity=0.65), name=str(name), showlegend=legend))
            return traces

        t1 = _panel(ytrue, True)
        t2 = _panel(ypred, False)
        fig = make_subplots(rows=1, cols=2, subplot_titles=["истинный класс (тест)", "предсказанный класс (тест)"],
                            horizontal_spacing=0.16)
        for tr in t1:
            fig.add_trace(tr, row=1, col=1)
        for tr in t2:
            fig.add_trace(tr, row=1, col=2)
        acc = (results[best_i].get("metrics") or {}).get("accuracy")
        acc_txt = f"accuracy={acc}" if acc is not None else "accuracy=—"
        fig.update_layout(title=f"Шаг 6 · классификация: «{results[best_i]['name']}» — где путает классы (PCA 2D, тест), {acc_txt}",
                          margin=dict(l=10, r=10, t=40, b=10), height=480, showlegend=True)
        fig.update_xaxes(title_text="PCA1")
        fig.update_yaxes(title_text="PCA2")
        return fig
    except Exception:
        return None


def analysis_charts_png(info: dict, results: list[dict], best_i: int | None) -> dict:
    """Шаг-6 графики в PNG (matplotlib Agg, ЦВЕТНЫЕ) — гарантированно без kaleido (в отличие от fig_png plotly-фигур).
    Кластеризация — без цели: PCA по X_train, цвет = кластер лучшей модели. Возвращает
    {clust_pca | resid | clf_pca: bytes|None, task: str}; любая ошибка → None по ключу, отчёт не падает."""
    out = {"clust_pca": None, "resid": None, "clf_pca": None, "task": (info or {}).get("task", "classification")}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return out
    if not results or best_i is None:
        return out
    task = out["task"]
    rows = [r for r in results if r.get("model") is not None]
    m = rows[best_i].get("model") if 0 <= best_i < len(rows) else None
    if m is None:
        return out
    try:
        if task == "clustering":
            pca, arr = _pca_matrix(info.get("X_train"))
            if arr is None:
                return out
            lab = np.asarray(m.predict(info.get("X_train")) if hasattr(m, "predict") else m.fit_predict(info.get("X_train"))).astype(int)
            uniq = sorted(set(int(v) for v in lab))
            colors = _class_colors(len(uniq))
            fig, ax = plt.subplots(figsize=(7, 5))
            for i, c in enumerate(uniq):
                mask = lab == c
                ax.scatter(arr[mask, 0], arr[mask, 1], s=18, color=colors[i], alpha=0.65, label=f"кластер {c}")
            ax.legend(fontsize=8, markerscale=1.2, loc="best")
            ax.set_title(f"Шаг 6 · кластеры «{rows[best_i]['name']}» в PCA(2) (трейн, цвет = кластер)")
            ax.set_xlabel("PCA1"); ax.set_ylabel("PCA2"); ax.grid(alpha=0.25); ax.set_axisbelow(True)
            fig.tight_layout(pad=1.1)
            out["clust_pca"] = _png_bytes(fig)
        elif task == "regression":
            Xte, yte = info.get("X_test"), info.get("y_test")
            if Xte is None or yte is None:
                return out
            yp = np.asarray(m.predict(Xte)).ravel()
            yv = np.asarray(yte).ravel()
            if len(yp) != len(yv) or len(yp) == 0:
                return out
            resid = yv - yp
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
            lo, hi = float(min(yp.min(), yv.min())), float(max(yp.max(), yv.max()))
            axes[0].scatter(yp, yv, s=18, color="#4c78a8", alpha=0.55)
            axes[0].plot([lo, hi], [lo, hi], color="#d9534f", ls="--", lw=1.2)
            axes[0].set_title("факт vs предсказание (тест)"); axes[0].set_xlabel("предсказание"); axes[0].set_ylabel("факт"); axes[0].grid(alpha=0.25); axes[0].set_axisbelow(True)
            axes[1].scatter(yp, resid, s=18, color="#54a24b", alpha=0.55)
            axes[1].axhline(0, color="#d9534f", ls="--", lw=1.2)
            axes[1].set_title("остатки vs предсказание (тест)"); axes[1].set_xlabel("предсказание"); axes[1].set_ylabel("остаток = факт − предсказание"); axes[1].grid(alpha=0.25); axes[1].set_axisbelow(True)
            fig.suptitle(f"Шаг 6 · регрессия: «{rows[best_i]['name']}» (тест)", y=1.02)
            fig.tight_layout()
            out["resid"] = _png_bytes(fig)
        else:
            Xte, yte = info.get("X_test"), info.get("y_test")
            classes = info.get("classes")
            if Xte is None or yte is None:
                return out
            pca, arr = _pca_matrix(Xte, fit_X=info.get("X_train"))
            if arr is None:
                return out
            ytrue = np.asarray(yte).astype(int)
            ypred = np.asarray(m.predict(Xte)).astype(int)
            labs = classes if classes else [str(i) for i in range(int(max(ytrue.max(), ypred.max())) + 1)]
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, yv, t in ((axes[0], ytrue, "истинный класс (тест)"), (axes[1], ypred, "предсказанный класс (тест)")):
                uniq = sorted(set(int(v) for v in yv))
                colors = _class_colors(len(uniq))
                for i, c in enumerate(uniq):
                    mask = yv == c
                    name = labs[c] if c < len(labs) else str(c)
                    ax.scatter(arr[mask, 0], arr[mask, 1], s=18, color=colors[i], alpha=0.65, label=str(name))
                ax.set_title(t); ax.set_xlabel("PCA1"); ax.set_ylabel("PCA2"); ax.grid(alpha=0.25); ax.set_axisbelow(True)
                if ax is axes[0]:
                    ax.legend(fontsize=7, markerscale=1.1, loc="best")
            fig.suptitle(f"Шаг 6 · классификация: «{rows[best_i]['name']}» — где путает классы (PCA 2D, тест)", y=1.02)
            fig.tight_layout()
            out["clf_pca"] = _png_bytes(fig)
    except Exception:
        pass
    return out


def analysis_charts(info: dict, results: list[dict], best_i: int | None) -> dict:
    """Графики «по факту шага 6» из НАСТОЯЩИХ результатов обучения (не демо-картинки):
    - clustering -> PCA(2): трейн, цвет = кластер (лучшая модель; если обе — KMeans и GMM рядом);
    - regression   -> «факт vs предсказание» + «остатки vs предсказание» лучшей модели (тест);
    - classification -> PCA(2) теста: истинный класс vs предсказанный класс (где модель путает).
    Возвращает dict {clust_pca | resid | clf_pca: plotly Figure | None}. Любая ошибка -> None: UI не падает."""
    task = (info or {}).get("task", "classification")
    out = {"clust_pca": None, "resid": None, "clf_pca": None, "task": task}
    if not results or best_i is None:
        return out
    if task == "clustering":
        out["clust_pca"] = _clust_pca_fig(info, results, best_i)
    elif task == "regression":
        out["resid"] = _reg_resid_fig(info, results, best_i)
    else:
        out["clf_pca"] = _clf_pca_fig(info, results, best_i)
    return out