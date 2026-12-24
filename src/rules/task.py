"""Открытые тип задачи (по целевой переменной) и выбор кандидатов. НЕ чёрный ящик: студент и
преподаватель видят, почему выбраны именно эти модели. Детерминировано, без LLM (LLM только
объясняет, учитель).
"""
from dataclasses import dataclass, field

@dataclass
class Candidate:
    name: str
    factory: str  # имя класса sklearn, строка — чтобы не тащить sklearn в rules
    kwargs: dict = field(default_factory=dict)
    why: str = ""  # причина выбора — показывается студенту
    hp: dict = field(default_factory=dict)  # патч гиперпараметров, который реально перебирался (шаг 9)

def detect_task(df: "pd.DataFrame", target_col: str | None) -> tuple[str, str]:
    """Вернуть (тип, объяснение). Классификация: цель категориальная (object/bool) или числовая
    с <=15 уникальными. Регрессия: числовая цель с >15 уникальными. Кластеризация: цели нет."""
    if target_col is None or target_col not in df.columns:
        return "clustering", "Целевая переменная не выбрана -> кластеризация ."
    y = df[target_col].dropna()
    if y.dtype == object or y.dtype == bool or y.nunique() <= 15:
        return "classification", "Цель категориальная (или <=15 уникальных значений) -> классификация."
    return "regression", "Цель числовая с >15 уникальными значениями -> регрессия ."

def imbalance_ratio(y: "pd.Series") -> float:
    counts = y.value_counts()
    if len(counts) < 2:
        return 1.0
    return float(counts.max() / counts.min())

def select_candidates(task: str, ratio: float, n_features: int, mode: str = "pupil") -> list[Candidate]:
    """Таблица + расширение «Наставник» (6–8 моделей, фиксированная сетка, контур/С4). Порядок
    фиксирован -> воспроизводимость выбора лучшей.
    mode='mentor' добавляет модели 4–8 (GradientBoosting, ExtraTrees, AdaBoost, KNN, SVC) с теми же
    Мультикласс (>2 классов) — те же модели: sklearn сам переключается на multinomial/one-vs-rest."""
    pupil_cls = [
        ("LogisticRegression · классификатор", "LogisticRegression", {"max_iter": 1000, "random_state": 42},
         "Линейная граница между классами; быстрый интерпретируемый базовый бенчмарк для сравнения с лесом/бустингом."),
        ("RandomForest · классификатор", "RandomForestClassifier",
         {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
         "Ансамбль деревьев-классификаторов: ловит нелинейные связи (tenure x Contract x MonthlyCharges)."),
        ("HistGradientBoosting · классификатор", "HistGradientBoostingClassifier",
         {"random_state": 42, "max_iter": 100, "early_stopping": False, "verbose": 0},
         "Градиентный бустинг-классификатор — сильный бенчмарк; сравниваем с лесом «кто и почему»."),
    ]
    if task == "classification":
        multi_note = " Мультикласс (>2 классов): LR — multinomial, RF/HGB — сами кодируют классы."
        if ratio > 1.5:
            why_base = f"Дисбаланс {ratio:.1f}:1 > 1.5:1 -> class_weight='balanced' (иначе модель «не видит» малый класс)."
            base = [Candidate(n, f, {**kw, "class_weight": "balanced"}, why_base + w + multi_note)
                    for n, f, kw, w in pupil_cls]
        else:
            why_bal = f"Дисбаланс {ratio:.1f}:1 <= 1.5:1 -> обычный порог 0.5, без reweighting."
            base = [Candidate(n, f, kw, why_bal + w) for n, f, kw, w in pupil_cls]
        if mode != "mentor":
            return base
        extra = [
            ("GradientBoosting · классификатор", "GradientBoostingClassifier",
             {"n_estimators": 120, "random_state": 42, "max_depth": 4},
             "Ещё один бустинг (на этот раз sklearn, не HistGradientBoosting): честное сравнение двух бустингов между собой."),
            ("ExtraTrees · классификатор", "ExtraTreesClassifier",
             {"n_estimators": 120, "random_state": 42, "n_jobs": -1,
              "class_weight": "balanced" if ratio > 1.5 else None},
             "Ансамбль с полностью случайными разбиениями — дешевле RF, часто не хуже; смотрим, где RF выигрывает за счёт «полностью случайных» разбиений."),
            ("AdaBoost · классификатор", "AdaBoostClassifier",
             {"n_estimators": 120, "random_state": 42, "learning_rate": 0.8},
             "Бустинг над «слабыми» пнями (depth=1): если выигрывает у RF — сигнал, что связь простая, почти линейная."),
            ("KNN · классификатор", "KNeighborsClassifier", {"n_neighbors": 9},
             "k ближайших соседей (k=9): без обучения вообще. Если он на уровне RF — «сложная модель не нужна» (главный урок Наставника)."),
            ("SVC · классификатор", "SVC", {"random_state": 42, "probability": True, "max_iter": 1000},
             "Метод опорных векторов с RBF-ядром: нелинейная граница без ансамбля. Медленнее на 3k строк — поэтому в «Ученике» его нет."),
        ]
        return [c for c in base if c.factory not in {e[1] for e in extra}] + [
            Candidate(n, f, {k: v for k, v in kw.items() if v is not None}, w)
            for n, f, kw, w in extra]
    if task == "regression":
        base = [
            ("Ridge · регрессор", "Ridge", {"random_state": 42},
             "Регрессия (цель числовая, >15 уникальных): Ridge — линейный регрессор с L2-регуляризацией; ожидаемая величина, не класс."),
            ("RandomForest · регрессор", "RandomForestRegressor",
             {"n_estimators": 120, "random_state": 42, "n_jobs": -1},
             "Регрессор: ансамбль деревьев предсказывает число (MedInc x OceanProx x AveRooms)."),
            ("HistGradientBoosting · регрессор", "HistGradientBoostingRegressor",
             {"random_state": 42, "max_iter": 100, "early_stopping": False, "verbose": 0},
             "Регрессор: градиентный бустинг предсказывает непрерывное значение — сильный бенчмарк."),
        ]
        if mode != "mentor":
            return [Candidate(*c) for c in base]
        extra = [
            ("GradientBoosting · регрессор", "GradientBoostingRegressor",
             {"n_estimators": 120, "random_state": 42, "max_depth": 4},
             "Второй бустинг (sklearn): сравниваем с HistGradientBoosting — кто и почему."),
            ("ExtraTrees · регрессор", "ExtraTreesRegressor",
             {"n_estimators": 120, "random_state": 42, "n_jobs": -1},
             "Случайный лес со случайными разбиениями — дешёвый сильный бенчмарк."),
            ("AdaBoost · регрессор", "AdaBoostRegressor",
             {"n_estimators": 120, "random_state": 42, "learning_rate": 0.8},
             "Бустинг над пнями: если выигрывает у RF — связь простая."),
            ("KNN · регрессор", "KNeighborsRegressor", {"n_neighbors": 9},
             "k ближайших соседей (k=9) для чисел: без обучения. «Сложная модель не нужна?»"),
            ("SVR · регрессор", "SVR", {"max_iter": 1000},
             "Метод опорных векторов для регрессии (RBF): нелинейная регрессия без ансамбля."),
        ]
        return [Candidate(n, f, kw, w) for n, f, kw, w in base] + [
            Candidate(n, f, kw, w) for n, f, kw, w in extra]
    if task == "clustering":
        return [Candidate("KMeans(k по silhouette 2..6) · кластеризатор", "KMeans",
                          {"n_clusters": 3, "random_state": 42, "n_init": "auto"},
                          "Кластеризация (цели нет): KMeans — жёсткие кластеры. k по silhouette 2..6 в обучении "
                          "(показано «почему k=…» на шаге 6); GMM — мягкие кластеры."),
                Candidate("GMM(cov='full') · кластеризатор", "GaussianMixture",
                          {"n_components": 3, "random_state": 42},
                          "Кластеризация: GaussianMixture — мягкие кластеры (вероятности принадлежности), ковариация full.")]
    return [Candidate("KMeans(k по silhouette) · кластеризатор", "KMeans",
                      {"n_clusters": 3, "random_state": 42, "n_init": "auto"},
                      "Кластеризация: k по silhouette 2..6 в обучении.")]

# --- простая сетка гиперпараметров «Наставника» — ШАГ 9 -------
# Сетка фиксированная и открытая (контур): порядок вариантов фиксирован -> воспроизводимость.
# Раньше применялась сразу в train_evaluate (потому «20 вариантов» без шага); теперь вынесена в
# отдельный «Шаг 9 · Сетка Наставника» (app.py, expander): студент видит сетку и таблицу результатов.
# pipeline.train_evaluate: random_state ставится только моделям с таким параметром (KNN/SVR не падают).
_GRID = {
    "LogisticRegression": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "Ridge": [{"alpha": 1.0}, {"alpha": 10.0}],
    "RandomForestClassifier": [{"n_estimators": 100, "max_depth": 8}, {"n_estimators": 200, "max_depth": 8},
                               {"n_estimators": 100, "max_depth": None}, {"n_estimators": 200, "max_depth": None}],
    "RandomForestRegressor": [{"n_estimators": 100, "max_depth": 8}, {"n_estimators": 200, "max_depth": 8},
                              {"n_estimators": 200, "max_depth": None}],
    "HistGradientBoostingClassifier": [{"max_iter": 100, "learning_rate": 0.05}, {"max_iter": 200, "learning_rate": 0.05},
                                       {"max_iter": 100, "learning_rate": 0.1}],
    "HistGradientBoostingRegressor": [{"max_iter": 100, "learning_rate": 0.05}, {"max_iter": 200, "learning_rate": 0.05}],
    "GradientBoostingClassifier": [{"n_estimators": 120, "max_depth": 3}, {"n_estimators": 200, "max_depth": 4}],
    "GradientBoostingRegressor": [{"n_estimators": 120, "max_depth": 3}, {"n_estimators": 200, "max_depth": 4}],
    "ExtraTreesClassifier": [{"n_estimators": 120}, {"n_estimators": 200}],
    "ExtraTreesRegressor": [{"n_estimators": 120}, {"n_estimators": 200}],
    "AdaBoostClassifier": [{"n_estimators": 120, "learning_rate": 0.8}, {"n_estimators": 200, "learning_rate": 0.5}],
    "AdaBoostRegressor": [{"n_estimators": 120, "learning_rate": 0.8}, {"n_estimators": 200, "learning_rate": 0.5}],
    "KNeighborsClassifier": [{"n_neighbors": 5}, {"n_neighbors": 9}],
    "KNeighborsRegressor": [{"n_neighbors": 5}, {"n_neighbors": 9}],
    "SVC": [{"C": 0.1}, {"C": 1.0}],
    "SVR": [{"C": 0.1}, {"C": 1.0}],
}

def grid_for(factory: str) -> list[dict]:
    """Варианты сетки для одной фабрики (для «подбора лучшей модели» шага 9)."""
    return [dict(hp) for hp in _GRID.get(factory, [])]

def grid_summary() -> dict:
    """Человекочитаемое «что менялось» по каждой фабрике — показывается на шаге 9."""
    out = {}
    for factory, variants in _GRID.items():
        parts = []
        for hp in variants:
            parts.append(" · ".join(f"{k} {v}" for k, v in hp.items()))
        out[factory] = " | ".join(parts)
    return out

def param_study(factory: str, base_kwargs: dict) -> list:
    """Перебор гиперпараметров ОДНОЙ (лучшей) модели — шаг 9 Наставника. Из _GRID для фабрики берутся
    варианты патча (только меняющиеся параметры); каждый вариант = базовые kwargs кандидата + патч.
    Имя варианта — сами значения («C=0.1», «n_estimators=200 · max_depth=None»). hp = патч (для колонки
    «перебиралось» и графиков по параметрам). Если у фабрики нет открытой сетки — пустой список."""
    out = []
    for hp in _GRID.get(factory, []):
        merged = dict(base_kwargs)
        merged.update(hp)
        label = " · ".join(f"{k}={v}" for k, v in hp.items()) or factory
        out.append(Candidate(label, factory, merged, f"Перебор шага 9 для {factory}: {label}.", hp=dict(hp)))
    return out

def mentor_variants(cands: list) -> list:
    """Развернуть базовый список кандидатов Наставника в простую сетку гиперпараметров (фиксированную,
    открытую). Для каждой модели из сетки _GRID — 2–4 варианта (основа kwargs кандидата + вариант сетки).
    Имена «имя · hp i», why с фактическими гиперпараметрами. Кластеризация — без вариантов.
    Порядок фиксирован -> воспроизводимость; лучше/хуже по той же compare_best() (f1 → r2 → silhouette).
    (Шаг 9 UI теперь перебирает только лучшую модель — param_study(); список оставлен для справки.)"""
    out = []
    for c in cands or []:
        grid = _GRID.get(c.factory)
        if not grid:
            out.append(c)
            continue
        base_kwargs = dict(c.kwargs)
        for i, hp in enumerate(grid):
            merged = dict(base_kwargs)
            merged.update(hp)
            hp_txt = ", ".join(f"{k}={v}" for k, v in hp.items())
            out.append(Candidate(f"{c.name} · hp{i + 1}", c.factory, merged,
                                 f"{c.why} Вариант сетки Наставника: {hp_txt}.", hp=dict(hp)))
    return out