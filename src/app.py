"""ML-Лаборант — Streamlit-интерфейс + тонкий оркестратор шагов (контур).

загрузка (демо churn_demo или свой CSV) -> профиль (1) -> EDA (2) -> предобработка (3)
-> выбор моделей по открытым (4) -> train/evaluate (5, метрики + confusion
matrix) -> вопрос самопроверки С2 -> predict_export (7, predictions.csv) -> журнал
сессии (CSV, без строк данных). «Наставник» (6-8 моделей, feature importance),
«Преподаватель» (assignment.yaml, журнал группы), export_notebook(), LLM-вызов, URL-датасет
— режимы «Ученик»/«Наставник»/«Преподаватель».
"""

import os
import random
import re
import time
import uuid

import numpy as np
import pandas as pd
import streamlit as st

from agents import qa  # вопросно-ответный слой: структурный шаблон (none, офлайн) + GigaChat; без строк данных
from agents.llm import ask as llm_ask
from agents.reporter import log_step  # журнал сессии (CSV, только агрегаты)

from tools import pipeline as P
from tools.pipeline import load_source
from rules.task import Candidate, detect_task, grid_for, grid_summary, imbalance_ratio, mentor_variants, param_study, select_candidates
from agents.teacher import explain
from agents import reflect as RF  # «Разбор по горячим следам»: вопросы ПОСЛЕ шага, по факту артефакта, без угадывания
from agents import report_html as RH  # HTML-отчёт сессии (агрегаты, без строк данных)
from datasets.demo_data import DEMOS, demo_choices

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)  # корень проекта ml-labo
DEFAULT_SEED = 42


def _tz_suffix() -> str:
    try:
        import time
        off = -time.timezone if not time.daylight else -time.altzone
        tzn = time.tzname[0] if (time.tzname and time.tzname[0]) else "UTC"
        if off == 0:
            tzn = "UTC"
        return " (" + tzn + ")"
    except Exception:
        return " (UTC)"


def _upload_ok(up) -> tuple:
    """Проверка загружаемого файла: CSV или Excel (.xlsx/.xls), размер <= 50 МБ, имя есть.
    Возвращает (ok: bool, kind_or_msg: str) — kind 'csv'/'excel' либо текст ошибки."""
    if up is None:
        return False, "Файл не выбран."
    name = str(getattr(up, "name", "") or "").lower()
    size = getattr(up, "size", 0) or 0
    if size > 50 * 1024 * 1024:
        return False, f"Слишком большой файл: {size / 1e6:.1f} МБ > 50 МБ (контур)."
    if name.endswith((".xlsx", ".xls")):
        return True, "excel"
    if name.endswith(".csv"):
        return True, "csv"
    return False, f"Формат не поддерживается: \"{getattr(up, 'name', '')}\". Загрузите CSV или Excel (.xlsx/.xls)."


_TEST_SHORT_DEFAULTS = [
    {"q": "Какая модель лучшая (раунд 1)?", "expected": "Random Forest"},
    {"q": "Какая главная метрика?", "expected": "f1"},
    {"q": "Какая цель?", "expected": "Churn"},
    {"q": "Какой дисбаланс?", "expected": "3:1"},
    {"q": "Сколько фич?", "expected": "10"},
]
_TEST_MC_DEFAULTS = [
    {"q": "Что такое f1-мера?", "options": ["A) точность", "B) гармоническое среднее precision и recall", "C) доля ошибок"], "correct": 1},
    {"q": "Зачем OneHot-кодирование?", "options": ["A) масштабирование", "B) перевод категорий в 0/1", "C) удаление пропусков"], "correct": 1},
    {"q": "Что измеряет silhouette?", "options": ["A) точность", "B) качество кластеризации", "C) корреляцию"], "correct": 1},
    {"q": "Зачем class_weight='balanced'?", "options": ["A) ускорить обучение", "B) учесть дисбаланс классов", "C) уменьшить фичи"], "correct": 1},
    {"q": "Что такое confusion matrix?", "options": ["A) матрица корреляций", "B) таблица факт vs предсказание", "C) график важности"], "correct": 1},
]


def _end_dot(txt: str) -> str:


    """Фидбек/эталон не должен обрываться на полуслове: гарантируем точку в конце."""
    tx = (txt or "").strip()
    if not tx:
        return tx
    if tx[-1] == ".":
        return tx
    return tx.rstrip(" \t:\u2014\u2013-") + "."

def _top_assoc_str() -> str:
    """Топ связей из фактической матрицы ассоциации сессии (конкретика, не общий текст)."""
    s = st.session_state
    ax = s.assoc or {}
    mat = ax.get("matrix")
    if mat is None or getattr(mat, "empty", True):
        return "матрица связи ещё не построена (шаг 2c)"
    cols = list(mat.columns)
    target = s.target
    if target == "— нет цели —":
        target = None
    try:
        if target and target in cols:
            row = mat[target]
            items = []
            for c in cols:
                if c == target:
                    continue
                try:
                    v = row[c]
                    if pd.notna(v):
                        items.append((c, float(v)))
                except Exception:
                    continue
            items.sort(key=lambda x: -x[1])
            top = items[:4]
            if top:
                return "; ".join(f"{c} ↔ {target}: {v:.2f}" for c, v in top)
            return "заметных связей с целью не нашлось (значения в матрице есть, но все NaN)"
        pairs = []
        idx = mat.index  # атрибут, не метод
        for i, ci in enumerate(cols):
            for cj in cols[i + 1:]:
                try:
                    if ci in idx and cj in mat.columns and pd.notna(mat.at[ci, cj]):
                        pairs.append(((ci, cj), float(mat.at[ci, cj])))
                except Exception:
                    continue
        pairs.sort(key=lambda x: -x[1])
        top = pairs[:4]
        if top:
            return "; ".join(f"{a} ↔ {b}: {v:.2f}" for (a, b), v in top)
        return "матрица построена, но заметных пар не нашлось (возможно, все значения NaN)"
    except Exception as e:
        return f"матрица связи построена, но не удалось прочитать топ-связи ({e})"

def gctx(step: str) -> dict:
    """Агрегированный контекст ДАННЫХ сессии для объяснений (имена колонок, числа метрик,
    кандидаты, фичи). Строк датасета не содержит. Фрагменты, не числа — безопасная подстановка."""
    s = st.session_state
    pr = s.profile_res or {}
    pre = s.preproc or {}
    out = {"rows": pr.get("rows", 0), "cols": pr.get("cols", 0), "num": pr.get("num", 0), "cat": pr.get("cat", 0),
           "missing_pct": pr.get("missing_pct", 0.0), "ratio": float(pr.get("imbalance") or 1.0),
           "leak": pr.get("leak") or "", "col": pr.get("leak") or "", "target": s.target or ""}
    out["shape_info"] = (f"{pr.get('rows', '?')} строк × {pr.get('cols', '?')} колонок "
                         f"({pr.get('num', '?')} чисел, {pr.get('cat', '?')} категорий), пропуски {pr.get('missing_pct', '?')}%") if pr else "профиль ещё не построен"
    ti = []
    if s.target:
        ti.append(f"цель «{s.target}»")
    task_now = pre.get("task")
    if pr.get("imbalance") and task_now == "classification":
        ti.append(f"дисбаланс {float(pr['imbalance']):.1f}:1")
    out["target_info"] = (": " + ", ".join(ti)) if ti else ""
    out["top_assoc"] = _top_assoc_str()
    out["n_features"] = pre.get("n_features") or 0
    out["dropped"] = ", ".join(pre.get("dropped_cat") or []) or "нет"
    classes = pre.get("classes")
    out["classes_info"] = ", ".join(map(str, classes)) if classes else "—"
    cands = s.get("candidates") or []
    out["cand_info"] = ", ".join(c.name for c in cands) or "— (нажмите шаг 4)"
    res = s.results or []
    bi = s.best_i
    best = res[bi] if res and bi is not None else None
    out["best"] = best["name"] if best else "—"
    out["why_best"] = best.get("why") or "" if best else ""
    task = pre.get("task", "classification")
    if best:
        m = best.get("metrics") or {}
        if task == "regression":
            out["metrics_info"] = f"R2={m.get('r2')}, MAE={m.get('mae')} (в единицах цели)"
            out["metric_info"] = f"R2={m.get('r2')}"
        elif task == "clustering":
            out["metrics_info"] = f"silhouette={m.get('silhouette')} (−1..1, чем выше — тем плотнее и раздельнее кластеры)"
            out["metric_info"] = f"silhouette={m.get('silhouette')}"
        else:
            pos = (pre.get("classes") or ["Yes", "No"])[1] if len(pre.get("classes") or []) > 1 else "1"
            out["metrics_info"] = (f"accuracy={m.get('accuracy')}, f1={m.get('f1')}, precision={m.get('precision')}, "
                                   f"recall={m.get('recall')} (положительный класс «{pos}»)")
            out["metric_info"] = f"f1={m.get('f1')}"
    else:
        out["metrics_info"] = "метрики появятся после шага 5"
        out["metric_info"] = "—"
    pdf = s.pred_df
    out["n_rows"] = len(pdf) if pdf is not None else 0
    if task == "regression":
        out["out_info"] = "предсказанные числа (колонка value, не класс)"
    elif task == "clustering":
        out["out_info"] = "номера кластеров (колонка cluster, без меток и без proba)"
    else:
        out["out_info"] = "вероятность и класс (колонки id/proba/class)"
    return out

# --- session state -----------------------------------------------------------

def init_state():
    """Инициализация сессии: sid, режим «Ученик», пустые df/цель/профиль/предобработка/результаты/
    журнал/контекст помощника. Вызывается один раз на вкладку (st.session_state.init_state не бывает)."""
    s = st.session_state
    if "sid" not in s:
        s.sid = uuid.uuid4().hex[:8]
        s.mode = "Ученик"
        s.name_group = ""
        s.case = None
        s.source = "Демо: churn_demo (синтетика, seed=42)"
        s.df = None
        s.target = None
        s.test_df = None
        s.profile_res = None
        s.fig_target = None
        s.fig_corr = None
        s.preproc = None
        s.results = None
        s.best_i = None
        s.pred_df = None
        s.hist_col = None
        s.eda_extras = None  # Шаг 2b: scatter/box + список числовых признаков
        s.assoc = None       # Шаг 2c: матрица связи (числа |r| / категории V / η)
        s.q_step = None
        s.q_answer = None
        s.journal = []          # строки CSV-текста журнала (для скачивания)
        s.done = set()       # выполненные шаги
        s.reflect_done = set()   # шаги, по которым разбор записан (гейт следующего шага)
        s.reflect_results = {}   # шаг -> {ok, feedback, how, answer} (ответ студента остаётся на странице)
        s.warnings = []
        s._uploaded_name = None   # guard авто-загрузки «своего датасета» (не перезагружать тот же файл)
        s._png_ctx = None         # Шаг 2: посчитанные агрегаты для PNG-кнопок (dist/corr/assoc/scatter)
        s.agent_mode = False      # режим «Агент (auto)»: LLM принимает ограниченные решения в пределах открытых наборов
        s.agent_next = None       # кэш агентного решения «какой шаг дальше» (dict _decide_next_step)
        s.agent_charts_choice = None     # агентный выбор графиков EDA (подмножество _ACTIVE_CHARTS)
        s.agent_metric_focus = None  # агентный выбор главной метрики (_OPEN_METRICS)
        s.agent_verdict = None    # агентный вердикт по качеству (шаг 6)
        s.agent_explanations = {} # ключ шага -> LLM-пояснение «что сделали и зачем» (мемоизируется)
        s._agent_target_decided = False  # агент уже выбрал цель (шаг 0) — не перебирать
        s.agent_blocked = set()      # шаги, вернувшие False в автопилоте (не повторять на этом рендере)
        s.agent_charts_choice = None     # мемо: агентный выбор графиков EDA (один на датасет)
        s.agent_preproc_mode_choice = None  # мемо: режим предобработки {pupil, mentor}
        s.agent_metric_choice = None     # мемо: фокус-метрика из _OPEN_METRICS
        # --- Правая панель: вопросно-ответная система с LLM ---
        s.chat_history = []       # [{"role": "user"|"assistant", "text": "..."}]
        s.qa_panel_mode = "Чат по датасету" # "Чат по датасету" | "Тест по работе"
        s.test_questions = []     # [{"q": "...", "a": "", "score": None, "feedback": ""}]
        s.test_mc_questions = []  # [{"q": "...", "options": ["A","B","C"], "correct": 1, "choice": None, "score": None, "feedback": ""}]
        s.test_phase = "idle" # "idle" | "asking" | "grading" | "done"
        s._rep_include_chat = False   # « История чата в отчёт»
        s._rep_include_test = False   # « Тест (полностью) в отчёт»
        s._report_html = None         # готовый HTML отчёта (кнопка «Собрать/Скачать» — только в левом меню)
        s.test_round = 0          # счётчик тестов в сессии (для разнообразия вопросов)
        s.test_start_time = None  # time.time() когда тест начался (таймер 5 мин)
        s.test_results = []       # последние результаты: [{"ts": "...", "total": int, "max": int, "detail": [...]}]
        s.test_csv = "" # CSV-строка результатов (для скачивания)

def log(sid, mode, step, params=None, metrics=None, warning=""):
    try:
        path = log_step(sid, mode, step, params=params, metrics=metrics, warning=warning)
    except Exception:
        path = None
    try:
        line = open(path, encoding="utf-8").read().splitlines()[-1] if path else f"{step},{warning}"
    except Exception:
        line = f"{step},{warning}"
    try:
        st.session_state.journal.append(line)
    except Exception:
        pass
    return path

def reset():
    st.session_state.clear()
    init_state()

# --- сайдбар -----------------------------------------------------------------

def _clear_downstream():
    """Смена целевой переменной -> разбор ниже по шагам устаревает (цель/задача другие)."""
    s = st.session_state
    s.profile_res = s.preproc = s.results = s.best_i = s.pred_df = s.assoc = None
    s.eda_extras = s.fig_target = s.fig_corr = s.hist_col = s.scatter_x = s.scatter_y = None
    s.analysis_charts = None
    s.done = {k for k in s.done if k == "load"}
    s._png_ctx = None
    # мемоизированные агентные решения устаревают при смене цели (другие факты) — сбрасываем в дефолт, НЕ pop:
    # так сессии не падают с KeyError на голых чтениях s.agent_* / s._agent_target_decided в main()
    s.agent_charts_choice = None
    s.agent_preproc_mode_choice = None
    s.agent_metric_choice = None
    s.agent_target_choice = None
    s.agent_autopilot_log = None
    s.agent_blocked = set()
    s.agent_explanations = {}
    s.agent_verdict = None
    s._agent_target_decided = False

def _clear_reflect(s):
    """Смена датасета/цели делает разборы устаревшими (факты другие) — переспросить."""
    s.reflect_done = set(); s.reflect_results = {}
def _apply_load(s, df, source_label: str, task_label: str):
    """Единый «что очистить после загрузки источника» (демо и свой файл — один путь).
    Плюс s.case — какой датасет сейчас открыт (для надписи-заголовка, зависит от датасета)."""
    s.df = df
    s.done = set(); _clear_reflect(s)
    s.profile_res = s.preproc = s.results = s.best_i = s.pred_df = None
    s.analysis_charts = None
    s.scatter_x = s.scatter_y = s.hist_col = s.assoc = s._png_ctx = None
    s.case = source_label if source_label in DEMOS else ("csv" if source_label == "csv" else "own")
    log(s.sid, s.mode, "load", {"source": source_label, "rows": df.shape[0], "cols": df.shape[1], "task": task_label})

def _scenario_title():
    """Заголовок страницы зависит от датасета: отток / цены жилья / сегменты / свой файл."""
    s = st.session_state
    case = s.get("case") or ""
    meta = DEMOS.get(case, {})
    task = meta.get("task", "")
    if task == "regression":
        return "Сценарий С2 · Цены на жильё (учебный контур: цены жилья)"
    if task == "clustering":
        return "Сценарий С3 · Сегменты клиентов (учебный контур: сегменты, без цели)"
    if case in DEMOS:
        return "Сценарий С1 · Отток клиентов (учебный контур: отток)"
    if case in ("csv", "own"):
        return "Свой датасет" + (f"· цель «{s.target}»" if s.target else " · цель не выбрана (шаг 0)")
    return "Сценарий С1 · Отток клиентов (учебный контур: отток, цены жилья, сегменты)"

def sidebar():
    """Сайдбар «только необходимое»: источник → цель, код варианта, ИИ-помощник (ключ всегда на
    странице, localhost подставляется сам), демо-кнопки, загрузка теста, «Начать заново»."""
    s = st.session_state
    st.sidebar.title("ИИ-помощник «Машинное обучение»")
    # --- Режим: «Ученик» (детерминированный) или «Агент (auto)» (LLM принимает ограниченные решения) ---
    # «Наставник»/«Преподаватель» из интерфейса убраны (недостижимы) — остаётся «Ученик» + новый агентный режим.
    s.mode = st.sidebar.selectbox(
        "Режим",
        ["Ученик", "Агент"],
        index=0,
        key="mode_select",
        help="Ученик — детерминированный пайплайн (правила). Агент — LLM принимает ограниченные решения "
             "(каких кандидатов оставить, какой шаг дальше) ТОЛЬКО в пределах открытых наборов, с журналом "
             "agent_decision; без ключа — фолбэк на правила (поведение как в «Ученике»).")
    s.agent_mode = (s.mode in ("Агент", "Агент (auto)"))
    if s.agent_mode:
        # Автопилот в «Агент (auto)» включён ВСЕГДА (без чекбокса-выключателя и без текста в сайдбаре)
        s.agent_autopilot = True
    else:
        s.agent_autopilot = False
    s.name_group = st.sidebar.text_input("Имя / группа", value=s.name_group or "")

    # --- ИИ-помощник: только необходимое. Ключ всегда на странице (localhost подставляется сам). ---
    # Единственный источник ключа — то, что пользователь ввёл в форме (session_state).
    # ENV/secrets/opencode.jsonc больше НЕ используются: при деплое ключ не должен жить в репозитории.
    s._qa_backend_choice = "gigachat" if st.session_state.get("qa_gigachat_key") else "none"
    s._qa_key_stash = str(st.session_state.get("qa_gigachat_key") or s.get("_qa_key_stash") or "").strip()  # ключ переживает скрытие поля во время теста
    _qa_key_default = st.session_state.get("qa_gigachat_key") or ""
    st.sidebar.markdown("**ИИ-помощник**")
    if s.test_phase == "asking":
        st.sidebar.info("Идёт тест — ИИ-помощник временно недоступен (чат закрыт). Ключ сохранён — вернётся после теста.")
    # поле ключа рендерим всегда (даже во время теста), чтобы значение session_state не «отваливалось»
    _key_disabled = (s.test_phase == "asking")
    st.sidebar.text_input("Ключ GigaChat", type="password", key="qa_gigachat_key", disabled=_key_disabled)
    _gh_model = os.environ.get("QA_GIGACHAT_MODEL") or os.environ.get("QA_MODEL") or "GigaChat/GigaChat-4-708B-A41"
    st.sidebar.caption(f"(GigaChat-4-708B-A41 · foundation-models.api.cloud.ru/v1)")

    # единственный источник правды: результат реальной проверки (кнопка) — тем же _qa_call, что чат/разбор/тест.
    _k_now = str(st.session_state.get("qa_gigachat_key") or s.get("_qa_key_stash") or "").strip()
    if s.test_phase != "asking":
        # текст ключа изменился с последней проверки → вердикт сбрасывается (надо перепроверять)
        if getattr(s, "_qa_checked_key", None) != _k_now:
            s._qa_conn_ok = None
            s._qa_checked_key = None
        if st.sidebar.button("Проверить", key="qa_check_conn", help="Проверить подключение к GigaChat (cloud.ru) — реальный запрос тем же путём, что вопрос в чате и разбор"):
            s._qa_checked_key = _k_now
            _res = _qa_call(s, "ping?", {"mode": s.mode or "Ученик"}, max_tokens=8, timeout=40.0, _key_override=_k_now)
            ok = str(_res.get("backend", "")).lower() == "gigachat" and bool((_res.get("answer") or "").strip())
            s._qa_conn_ok = ok
            _why = ""
            if not ok:
                _a = _res.get("answer") or ""
                _why = " " + _a.strip() if _a.strip() else " ключ не задан или GigaChat не отвечает"
            s._qa_conn_msg = " Подключение к GigaChat (cloud.ru) работает" if ok else ("Проверка не прошла:" + _why)
    if getattr(s, "_qa_conn_ok", None) is True:
        st.sidebar.success("Подключено к GigaChat (cloud.ru)")
    elif getattr(s, "_qa_conn_ok", None) is False:
        st.sidebar.error(s._qa_conn_msg or "Проверка не прошла: ключ не задан или GigaChat не отвечает")
    elif _k_now:
        st.sidebar.warning("Ключ введён, но проверка не выполнялась — нажмите «Проверить»")
    else:
        st.sidebar.warning("Ключ GigaChat не задан — ИИ-помощник не отвечает")

    # --- Свой датасет ---
    st.sidebar.subheader("Свой датасет")
    up = st.sidebar.file_uploader("CSV/XLSX — задача определится по цели", type=["csv", "xlsx"], key="upload_own")
    if up is not None and not _upload_ok(up)[0]:
        st.sidebar.error(_upload_ok(up)[1])
    elif up is not None and up.name != s.get("_uploaded_name"):
        try:
            dfu = P.load_source("csv", up)
            s.target = "Churn" if "Churn" in dfu.columns else None  # авто-цель, если есть; иначе «нет цели»
            s._uploaded_name = up.name
            _apply_load(s, dfu, "csv", "авто по цели")
            st.sidebar.success(f"Свой файл ({_upload_ok(up)[1]}): {dfu.shape[0]} строк x {dfu.shape[1]} колонок. "
                               f"Цель можно сменить на шаге 0 (ниже, в основном окне) — без хождения по меню.")
        except Exception as e:
            st.sidebar.error(f"Не удалось прочитать файл: {e}")

    # --- Готовые примеры (демо) -------------------------------------------------
    st.sidebar.markdown("**Демонстрационные датасеты**")

    def _load_demo(key):
        if not key or key not in DEMOS:
            return
        meta = DEMOS[key]
        _apply_load(s, P.load_source(key), key, meta["task"])
        s.target = meta["target"]  # None у кластеризации/тест-CSV → путь «нет цели» (ИИ-определение задачи)
        if s.agent_mode:
            if "agent_autopilot" not in s:
                s.agent_autopilot = True
            s.agent_autopilot_log = _agent_autopilot(s)  # сразу гоним достижимые шаги после загрузки
        st.sidebar.success(f"{meta['note']}. {s.df.shape[0]} строк x {s.df.shape[1]} колонок. Цель — шаг 0 (сменить можно там же).")

    demo_list = demo_choices()
    demo_label = {k: v for k, v in demo_list}
    demo_keys = [k for k, _ in demo_list]
    demo_default = demo_keys[0] if demo_keys else None
    s.setdefault("demo_all", demo_default)
    st.sidebar.selectbox("Все случаи учебного контура (4)",
                         options=demo_keys, format_func=lambda k: demo_label.get(k, k),
                         index=demo_keys.index(s.demo_all) if s.demo_all in demo_keys else 0,
                         key="demo_all", label_visibility="collapsed",
                         on_change=lambda: _load_demo(st.session_state.get("demo_all")))

    # тестовые данные для предсказания (шаг 7)
    test_up = st.sidebar.file_uploader("Тест для предсказания (CSV/XLSX; те же фичи, без цели)", type=["csv", "xlsx"], key="upload_test")
    if test_up is not None and not _upload_ok(test_up)[0]:
        st.sidebar.error(_upload_ok(test_up)[1])
    elif test_up is not None and test_up.name != s.get("_test_uploaded_name"):
        try:
            s._test_uploaded_name = test_up.name
            s.test_df = P.load_source("csv", test_up)
            st.sidebar.success(f"Тест ({_upload_ok(test_up)[1]}) загружен сразу после выбора: {s.test_df.shape[0]} строк, {s.test_df.shape[1]} колонок.")
        except Exception as e:
            st.sidebar.error(f"Не удалось прочитать файл: {e}")

    # --- Отчёт сессии (.html) — только здесь, в левом меню ---
    st.sidebar.markdown("**Отчёт сессии (.html)**")
    s._rep_include_chat = st.sidebar.checkbox("История чата с ИИ в отчёт", value=bool(s._rep_include_chat), key="rep_include_chat")
    s._rep_include_test = st.sidebar.checkbox("Тест полностью (вопросы/ответы/результат) в отчёт", value=bool(s._rep_include_test), key="rep_include_test")
    if st.sidebar.button("Собрать отчёт (.html)", key="rep_build_sidebar"):
        try:
            s._report_html = _html_report(s, s.target)
            st.sidebar.success("Отчёт собран — скачайте ниже (кнопка остаётся после перерисовки).")
        except Exception as e:
            st.sidebar.error(f"Отчёт: {repr(e)}")
    if s.get("_report_html"):
        st.sidebar.download_button("Скачать отчёт (.html)", s._report_html.encode("utf-8"), file_name=f"{s.sid}_report.html",
                                   mime="text/html", key="report_html_sidebar")

    if st.sidebar.button("Начать заново"):
        reset()
        st.rerun()

# --- QA-слой (подписи убраны: ни  ни бэкенда в тексте) -----------------

def _qa_backend_choice(s):
    """'gigachat' если ключ введён на странице (session_state), иначе 'none'. ENV/secrets/opencode НЕ используются."""
    v = str(getattr(s, "_qa_backend_choice", "") or "")
    if v:
        return v.lower()
    return "gigachat" if st.session_state.get("qa_gigachat_key") else "none"

def _reflect_llm_key(s):
    """Ключ GigaChat для разбора: ТОЛЬКО то, что введено в сайдбаре (session_state). ENV/secrets/opencode не используются."""
    sk = str(st.session_state.get("qa_gigachat_key") or "").strip()
    return sk


def _qa_creds(s):
    """Единый источник учётки GigaChat: ТОЛЬКО поле сайдбара (session_state). base/model — как раньше.
    base: QA_BASE_URL/QA_GIGACHAT_URL → foundation-models default; model: QA_GIGACHAT_MODEL/QA_MODEL → GigaChat-4-708B-A41."""
    out = {"backend": _qa_backend_choice(s), "base": None, "key": None, "model": None}
    key = str(st.session_state.get("qa_gigachat_key") or s.get("_qa_key_stash") or "").strip()
    out["key"] = key or ""
    out["base"] = os.environ.get("QA_BASE_URL") or os.environ.get("QA_GIGACHAT_URL") or "https://foundation-models.api.cloud.ru/v1"
    out["model"] = os.environ.get("QA_GIGACHAT_MODEL") or os.environ.get("QA_MODEL") or "GigaChat/GigaChat-4-708B-A41"
    return out

def _qa_call(s, question, ctx=None, max_tokens=700, timeout=120.0, _key_override=None):
    """Единый вызов LLM: ключ берётся ТОЛЬКО из st.session_state["qa_gigachat_key"] (форма на странице).
    _key_override — если передан, используется вместо session_state (для кнопки «Проверить»).
    Env/secrets/opencode НЕ используются."""
    key = str(_key_override if _key_override is not None else st.session_state.get("qa_gigachat_key") or s.get("_qa_key_stash") or "").strip()
    backend = "gigachat" if key else "none"
    base = os.environ.get("QA_BASE_URL") or os.environ.get("QA_GIGACHAT_URL") or "https://foundation-models.api.cloud.ru/v1"
    model = os.environ.get("QA_GIGACHAT_MODEL") or os.environ.get("QA_MODEL") or "GigaChat/GigaChat-4-708B-A41"
    try:
        return qa.answer(str(question or "").strip(), ctx if ctx is not None else _qa_common(s),
                         backend=backend, base=base, key=key, model=model, max_tokens=max_tokens, timeout=timeout)
    except Exception as e:
        return {"answer": "Помощник временно недоступен — структурный шаблон контура ("+ str(e) + ").",
                "backend": "none", "requested": backend, "has_backend": False, "model": model or "", "q_len": 0, "a_len": 0}


def _qa_overrides(s):
    out = {"base": None, "key": None, "model": None}
    if _qa_backend_choice(s) == "gigachat":
        key = st.session_state.get("qa_gigachat_key") or s.get("_qa_key_stash") or ""
    out["key"] = key or ""
    return out

def _blk(kind, title, body=""):
    """Блоки прежнего дизайна: нативные st.info (синий, структурный шаблон), st.warning (жёлтый, пауза/вспомогательное),
    st.success (зелёный, нейронка). user — фиолетовый, но та же плашка (полная скруглённая, как у st.info), только фон чуть другим оттенком."""
    text = ""
    if title:
        text = "**" + title + "**"
    if body:
        text = (text + " \n" + body) if text else body
    if kind == "algo":
        if text:
            st.info(text)
    elif kind == "aux":
        if text:
            st.warning(text)
    elif kind == "llm":
        if text:
            st.success(text)
    else:  # user — как синяя плашка st.info, только фиолетовый оттенок фона
        bg, bd = "rgba(124,58,237,.14)", "rgba(124,58,237,.4)"
        out = ('<div style="background:' + bg + ';border:1px solid ' + bd
               + ';border-radius:8px;padding:10px 14px;margin:8px 0;font-size:14.5px;line-height:1.5">')
        if title:
            out += '<b style="color:#6d28d8">' + title + '</b>'
        if body:
            out += '<div style="margin-top:6px;white-space:pre-wrap;overflow-wrap:anywhere">' + body + '</div>'
        out += "</div>"
        st.markdown(out, unsafe_allow_html=True)


def _step_gate(s, step: str):
    """Пауза (жёлтая): следующий шаг не существует до записи разбора текущего (сам шаг не блокируется).
    В агентном режиме (auto) паузы нет — агент не обязан писать разборы, чтобы продвигаться (решения принимает сам)."""
    if s.agent_mode:
        return
    _blk("aux", f"Сначала запишите разбор шага «{RF.reflect_step_label(step)}» — кнопка следующего шага появится после «Записать разбор».")


def _prev_ok(s, prev: str) -> bool:
    """Секция следующего шага открывается, когда предыдущий шаг выполнен.
    Ученик: нужен ещё записанный разбор (педагогический гейт). Агент: разбор не обязателен — агент продвигается сам."""
    if prev not in (s.done or set()):
        return False
    if s.agent_mode:
        return True
    return prev in (getattr(s, "reflect_done", None) or set())


def _next_step_for(s) -> str | None:
    """Какой шаг предложить следующим (баннер/кнопка агента).
    Оба режима: только ДОСТИЖИМЫЕ по данным шаги (_step_ready) — агент не предлагает шаг без артефактов.
    Ученик -> первый достижимый из AGENT_STEPS (линейный порядок среди готовых).
    Агент -> кандидат из кэша s.agent_next['chosen'][0] если он в ready, иначе первый готовый (фолбэк)."""
    ready = [st for st in AGENT_STEPS if st not in (s.done or set()) and _step_ready(s, st)]
    if not ready:
        return None
    if s.agent_mode:
        an = s.get("agent_next")
        if isinstance(an, dict) and an.get("chosen") and an["chosen"][0] in ready:
            return an["chosen"][0]
    return ready[0]


# --- Агентный режим (auto): LLM принимает ограниченные решения в пределах открытых наборов ---
# Открытый набор шагов контура (ключи s.done). Агент может лишь выбирать СЛЕДУЮЩИЙ шаг из ещё не
# выполненных в этом наборе; выдумывать новые шаги нельзя (принцип «не чёрный ящик», как в rules/task.py).
AGENT_STEPS = ["profile", "eda", "preprocess()", "select", "evaluate", "compare", "predict"]

def _agent_call(s, question: str, ctx: dict | None = None, max_tokens: int = 200, timeout: float = 25.0) -> dict | None:
    """Живой вызов LLM для АГЕНТНОГО решения (режим «Агент (auto)»).
    Возвращает ответ бэкенда ТОЛЬКО если реально ответил gigachat/openai/ollama и есть непустой ответ;
    иначе None — вызывающий код ДЕТЕРМИНИРОВАННО фолбэчится (поведение как в «Ученике»).
    Строки датасета не отправляются: ctx — только агрегаты (gctx/_qa_common).
    Быстрый путь без ключа: сразу None (без сети) — поэтому «без ключа» режим мгновенный, не медленный."""
    try:
        cr = _qa_creds(s)
        if not cr.get("key"):
            return None
        res = _qa_call(s, question, ctx=ctx or gctx("select"), max_tokens=max_tokens, timeout=timeout)
        if str(res.get("backend", "")).lower() in ("gigachat", "openai", "ollama") and bool(res.get("has_backend")) and (res.get("answer") or "").strip():
            return res
        return None
    except Exception:
        return None

def _agent_decision(s, point: str, options: list, question: str, parse: callable, ctx: dict | None = None,
                    max_tokens: int = 200) -> dict:
    """Единый след агентного решения: вызывает LLM (если ключ есть), парсит результат парсером,
    валидирует выбор против ОТКРЫТОГО набора options; при любом сбое/невалидном выборе — фолбэк на options.
    Возвращает decision dict {point, options, chosen, reason, source(llm|rules), fallback_used(bool), reproducible(bool)}
    и пишет журнал «agent_decision» (только агрегаты/имена/числа — без строк данных)."""
    if not isinstance(options, list):
        options = list(options or [])
    chosen = list(options)
    reason = ""
    source = "rules"
    fallback_used = True
    res = _agent_call(s, question, ctx=ctx, max_tokens=max_tokens) if s.agent_mode else None
    if res is not None:
        try:
            parsed, pr = parse((res.get("answer") or "").strip(), options)
            parsed = [p for p in parsed if p in options]  # только из открытого набора
            if parsed:
                chosen = parsed
                reason = (pr or "").strip()
                source = "llm"
                fallback_used = False
        except Exception:
            pass
    decision = {"point": point, "options": [str(o) for o in options], "chosen": [str(o) for o in chosen],
                "reason": reason, "source": source, "fallback_used": fallback_used,
                "reproducible": bool(fallback_used or source == "rules")}
    try:
        log(s.sid, s.mode, "agent_decision", decision)
    except Exception:
        pass
    return decision

def _auto_shortlist(s, cands) -> list:
    """#1 Агентное решение: LLM убирает до 2 кандидатов ТОЛЬКО из открытого списка имён моделей.
    Возвращает новый список Candidate (при фолбэке — исходный). След — agent_decision (пишется в _agent_decision)."""
    if not cands:
        return cands
    names = [c.name for c in cands]
    def _parse(ans: str, opts: list) -> tuple:
        drop = []
        m = re.search(r"DROP:\s*(.*?)(?:\||$)", ans or "", re.IGNORECASE)
        if m:
            raw = m.group(1).strip()
            drop = [n.strip() for n in raw.split(",") if n.strip() in opts]
        # chosen = ОСТАВШИЕСЯ (принадлежат открытому набору) — семантика _agent_decision.chosen
        kept = [n for n in opts if n not in set(drop)]
        reason = ""
        rm = re.search(r"ПРИЧИНА:\s*(.+)", ans or "", re.IGNORECASE)
        if rm:
            reason = rm.group(1).strip()
        return kept, reason
    question = ("Ты — агент учебного ML-контура. Открытый список кандидатов (других моделей не существует): "
                + ", ".join(names) + ". ")
    question += ("Верни имена моделей из этого списка, которые стоит УБРАТЬ (до 2), через запятую. "
                 "Формат строго: «DROP: имя1, имя2 | ПРИЧИНА: текст». Если убирать некого — «DROP: » (пусто). "
                 "Не выдумывай модели, которых нет в списке.")
    dec = _agent_decision(s, "shortlist", names, question, _parse)
    chosen = set(dec.get("chosen") or [])
    return [c for c in cands if c.name in chosen] if chosen else cands

def _decide_next_step(s) -> dict:
    """#2 Агентное решение: какой шаг контура выполнить СЛЕДУЮЩИМ. Выбирается ровно один из ещё не
    выполненных шагов AGENT_STEPS (открытый набор; выдумать новый нельзя). Фолбэк — первый оставшийся
    (линейный порядок «Ученика»). След — agent_decision (пишется внутри _agent_decision)."""
    remaining = [st for st in AGENT_STEPS if st not in (s.done or set())]
    if not remaining:
        return {"point": "next_step", "options": [], "chosen": [], "reason": "все шаги контура выполнены",
                "source": "rules", "fallback_used": True, "reproducible": True}
    def _parse(ans: str, opts: list) -> tuple:
        found = [o for o in opts if o in (ans or "")]
        return (found[:1] if found else []), ""
    question = ("Ты — агент учебного ML-контура. Уже выполнены шаги: "
                + (", ".join(sorted(s.done or set())) if s.done else "ни один")
                + ". Доступные следующие шаги (выбери РОВНО ОДИН из этого списка, других не существует): "
                + ", ".join(remaining) + ". ")
    question += ("Какой шаг выполнить следующим и почему (факт из артефакта последнего шага)? "
                 "Отвечай в формате: «ШАГ: <имя из списка> | ПРИЧИНА: <одно предложение>».")
    dec = _agent_decision(s, "next_step", remaining, question, _parse, max_tokens=200)
    # нормализуем: ровно один выбранный шаг; при фолбэке/невалидном — первый оставшийся (линейный порядок)
    chosen = dec.get("chosen") or []
    if dec.get("source") != "llm" or len(chosen) != 1:
        chosen = [remaining[0]]
        dec["chosen"] = chosen
        dec["source"] = "rules"
        dec["fallback_used"] = True
        dec["reproducible"] = True
        if not dec.get("reason"):
            dec["reason"] = "фолбэк на линейный порядок контура (первый оставшийся шаг)"
    return dec


# --- Этап 3-lite: диспетчер выполнения шагов агента ---------------------------
# Каждый шаг = вызываемая функция (s) -> (ok: bool, msg: str). Данные-предусловия проверяются
# ДО запуска (агент не может «выполнить» шаг, для которого ещё нет данных — только ЮExercise среди
# готовых). Это и есть честная граница агентности: агент выбирает и запускает среди достижимых
# шагов, не выдумывая шаги и не ломая данные (принцип «не чёрный ящик»).
def _step_ready(s, key: str) -> bool:
    done = s.done or set()
    if key == "profile":
        return s.df is not None
    if key == "eda":
        return "profile" in done
    if key == "preprocess()":
        return "eda" in done and s.df is not None
    if key == "select":
        return "preprocess()" in done and s.preproc is not None
    if key == "evaluate":
        return "select" in done and (s.preproc or {}).get("X_train") is not None
    if key == "compare":
        return "evaluate" in done and s.results is not None
    if key == "predict":
        return "compare" in done and s.results is not None and s.test_df is not None and s.best_i is not None
    return False


def _do_profile(s) -> tuple:
    target = None if s.target == "— нет цели —" else s.target
    s.profile_res = P.profile_df(s.df, target)
    log(s.sid, s.mode, "profile", {"rows": s.profile_res["rows"], "cols": s.profile_res["cols"],
                                   "missing": s.profile_res["missing"], "imbalance": s.profile_res["imbalance"],
                                   "leak": s.profile_res["leak"]}, warning=s.profile_res.get("stop_reason") or "")
    _agent_explain_once(s, "profile")
    return True, "шаг 1 (профиль) выполнен агентом"


def _do_eda(s) -> tuple:
    target = None if s.target == "— нет цели —" else s.target
    s.fig_target, s.fig_corr = P.eda_figs(s.df, target)
    s.eda_extras = P.eda_extras(s.df, target)
    s.assoc = P.eda_assoc_matrix(s.df, target)
    s.corr = s.df.select_dtypes(include="number").corr() if target and target in s.df.columns else None
    if s.agent_mode:
        s.agent_charts_choice = _agent_choose_eda_charts(s)  # агент решает какие графики (открытый набор)
    log(s.sid, s.mode, "eda", {"target": target or "—"})
    _agent_explain_once(s, "eda")
    return True, "шаг 2 (EDA) выполнен агентом"


def _do_preprocess(s) -> tuple:
    target = None if s.target == "— нет цели —" else s.target
    mode = "pupil"
    if s.agent_mode:
        mode = _agent_choose_preproc_mode(s)  # агент решает режим предобработки {pupil, mentor}
    s.preproc = P.preprocess(s.df, target, DEFAULT_SEED, mode=mode)
    task_why = s.preproc.get("task_why", "")
    log(s.sid, s.mode, "preprocess()", {"n_features": s.preproc.get("n_features"), "dropped": len(s.preproc.get("dropped_cat") or []), "mode": mode},
        warning="; ".join(s.preproc.get("warnings") or []))
    _agent_explain_once(s, "preprocess()")
    return True, f"шаг 3 (предобработка, задача {s.preproc.get('task')}) выполнен агентом"


def _do_select(s) -> tuple:
    target = None if s.target == "— нет цели —" else s.target
    task, task_why = detect_task(s.df, target)
    y = s.df[target].dropna() if target else None
    ratio = imbalance_ratio(y) if y is not None else 1.0
    s.imb = ratio
    s.candidates = select_candidates(task, ratio, s.preproc["n_features"] if s.preproc else 0,
                                     "mentor" if s.mode == "Наставник" else "pupil")
    if s.agent_mode:
        s.candidates = _auto_shortlist(s, s.candidates)  # #1 агентное решение (уже было)
    log(s.sid, s.mode, "select", {"task": task, "imbalance": round(ratio, 2), "n": len(s.candidates)})
    _agent_explain_once(s, "select")
    return True, f"шаг 4 (выбор моделей: {len(s.candidates)} кандидатов) выполнен агентом"


def _do_evaluate(s) -> tuple:
    if (s.preproc or {}).get("X_train") is None:
        return False, "шаг 5 недоступен — нет предобработки (X_train)"
    s.results = P.train_evaluate(s.preproc, DEFAULT_SEED)
    s.best_i = P.compare_best(s.results)
    if s.agent_mode:
        s.agent_metric_focus = _agent_metric_focus(s)  # агент решает главную метрику (открытый набор)
    log(s.sid, s.mode, "evaluate", {"n": len(s.results) if s.results else 0, "metric_focus": s.get("agent_metric_focus")})
    _agent_explain_once(s, "evaluate")
    return True, "шаг 5 (обучение и оценка) выполнен агентом"


def _do_compare(s) -> tuple:
    if s.results is None:
        return False, "шаг 6 недоступен — нет результатов обучения"
    if s.best_i is None:
        s.best_i = P.compare_best(s.results)
    s.done.add("compare")
    s.analysis_charts = P.analysis_charts(s.preproc, s.results, s.best_i)
    task_disp = (s.preproc or {}).get("task", "classification")
    metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task_disp, s.agent_metric_focus if s.agent_mode else "f1")
    log(s.sid, s.mode, "compare", {"best": s.results[s.best_i]["name"], metric_key: s.results[s.best_i]["metrics"].get(metric_key, 0)})
    if s.agent_mode:
        _agent_quality_verdict(s)  # агент пишет вердикт «что нашли и что дальше» (guard — один раз)
    _agent_explain_once(s, "compare")
    return True, "шаг 6 (сравнение, лучшая модель) выполнен агентом"


def _do_predict(s) -> tuple:
    if s.test_df is None:
        return False, "шаг 7 недоступен — нет тестового CSV (сайдбар)"
    if s.results is None or s.best_i is None:
        return False, "шаг 7 недоступен — нет результатов/лучшей модели"
    s.pred_df = P.predict_new(s.test_df, s.preproc, s.results[s.best_i]["model"])
    log(s.sid, s.mode, "predict_export", {"rows": int(s.pred_df.shape[0])})
    _agent_explain_once(s, "predict")
    return True, "шаг 7 (предсказание, predictions.csv) выполнен агентом"


_AGENT_ACTIONS = {
    "profile": _do_profile, "eda": _do_eda, "preprocess()": _do_preprocess, "select": _do_select,
    "evaluate": _do_evaluate, "compare": _do_compare, "predict": _do_predict,
}


def _agent_step_brief(s, key: str, ok: bool, msg: str) -> str:
    """Короткое «что нашлось» после выполненного шага (агентный режим) — факты артефакта, без вопросов.
    Это ответ на «какой ответ правильный непонятно»: показываем, что шаг дал, а не спрашиваем разбор."""
    if not ok:
        return msg
    if key == "profile" and isinstance(s.get("profile_res"), dict):
        r = s["profile_res"]
        stop = f" · стоп: {r['stop_reason']}" if r.get("stop") else ""
        return f"шаг 1 (профиль): {r.get('rows')} строк × {r.get('cols')} колонок, пропусков {r.get('missing')}, утечка {r.get('leak') or 'нет'}{stop}"
    if key == "eda":
        return f"шаг 2 (EDA): цель «{s.target or '—'}», распределения/корреляции/матрица связи посчитаны"
    if key == "preprocess()" and isinstance(s.get("preproc"), dict):
        p = s["preproc"]
        return f"шаг 3 (предобработка): задача {p.get('task')}, фич {p.get('n_features')} · OneHot ≤15 · StandardScaler · 70/30 · seed=42"
    if key == "select":
        return f"шаг 4 (выбор моделей): кандидатов {len(s.get('candidates') or [])}" + (
            " · шортлист через живой LLM" if s.agent_mode else " · правила (pupil-список)")
    if key == "evaluate":
        n = len(s.get("results") or [])
        return f"шаг 5 (обучение): обучено/оценено {n} моделей на одном тесте"
    if key == "compare":
        best = s.results[s.best_i]["name"] if isinstance(s.get("results"), list) and s.get("best_i") is not None else "—"
        return f"шаг 6 (сравнение): лучшая «{best}»"
    if key == "predict" and getattr(s, "pred_df", None) is not None:
        return f"шаг 7 (предсказание): predictions.csv, {s.pred_df.shape[0]} строк"
    return msg


def _agent_autopilot(s, max_steps: int = 12) -> list:
    """Агент (auto) сам проходит контур: выполняет достижимые шаги по порядку (с LLM-выбором «что дальше»
    из AGENT_STEPS, фолбэк линейный среди готовых) до упора/первой ошибки. Вызывается при каждом рендере
    баннера, когда включён автопилот — цепочка продвигается сама, без кнопок. Возвращает [(key, ok, brief)].
    Повторно НЕ гоняет шаги, которые уже вернули False (s.agent_blocked) — иначе каждый рендер спамил бы
    предупреждение «недоступен» и зря дёргал контур (это и ощущалось как «медленно»)."""
    if not s.agent_mode or s.df is None:
        return []
    if "agent_blocked" not in s:
        s.agent_blocked = set()
    out = []
    for _ in range(max_steps):
        nxt = _next_step_for(s)
        if not nxt or nxt in s.agent_blocked or nxt in s.done:
            break
        if not _step_ready(s, nxt):
            s.agent_blocked.add(nxt)  # недоступен сейчас — на этом рендере не повторяем (нет спама «недоступен»)
            break
        ok, msg = _agent_run_step(s, nxt)
        out.append((nxt, ok, _agent_step_brief(s, nxt, ok, msg)))
        if not ok:
            s.agent_blocked.add(nxt)  # упавший шаг не повторяем каждым рендером (и быстрее, и без спама)
            break
    return out


# --- Этап 5: сами АГЕНТНЫЕ РЕШЕНИЯ по шагам (все — в пределах открытых наборов, фолбэк детерминирован) ---
_ACTIVE_CHARTS = ["dist", "corr", "assoc", "scatter", "box"]
_OPEN_METRICS = ["f1", "accuracy", "silhouette", "r2", "mae"]


def _agent_pick_target(s) -> str:
    """Агент решает ЦЕЛЬ (шаг 0): выбирает колонку df из ОТКРЫТОГО набора df.columns
    (в ctx — только имена колонок, типы, value_counts top-3 → агрегаты, строки данных наружу не идут).
    ЖЁСТКО: никогда не берёт id-шум (id/index/unnamed/почти-уникальная колонка), не переопределяет
    уже выбранную пользователем валидную цель, и НЕ использует фолбэк «все колонки» из _agent_decision
    как выбор (это был баг: первый столбец «Id» уходил в цель → «графики под другую задачу»).
    Фолбэк — детерминированное правило: name-hints → бинарная числовая → первая не-id числовая → первая не-id."""
    cols = list(s.df.columns) if s.df is not None else []
    if not cols:
        return s.target if s.target not in ("", None) else "— нет цели —"
    # пользователь уже выбрал валидную цель → агент её не трогает
    if s.target in cols:
        return s.target

    def _idish(c):
        nm = str(c).lower().replace("_", "").replace("-", "").replace(" ", "")
        if nm in ("id", "idx", "index", "unnamed0", "unnamed", "no", "row", "rownum"):
            return True
        try:
            nu = int(s.df[c].nunique(dropna=True))
            if nu == len(s.df) and s.df[c].dtype.kind in "iufcb":
                return True
        except Exception:
            pass
        return False

    cands = [c for c in cols if not _idish(c)]
    if not cands:
        cands = cols
    hints = ["target", "label", "class", "churn", "price", "saleprice", "outcome", "ответ", "цель",
             "диагноз", "результат", "группа", "labelenc"]
    for h in hints:
        hit = [c for c in cands if h in str(c).lower()]
        if hit:
            return hit[0]
    try:
        for c in cands:
            nu = int(s.df[c].nunique(dropna=True))
            if 2 <= nu <= 12 and s.df[c].dtype.kind in "iufcb":
                return c
    except Exception:
        pass
    for c in cands:
        if s.df[c].dtype.kind in "iufc":
            return c
    return cands[0]


def _agent_rule_sentence(s, key: str) -> str:
    """Детерминированное «что сделали и зачем» — показывается ВСЕГДА (даже без ключа), вместо пустой строки."""
    if key == "profile" and isinstance(s.get("profile_res"), dict):
        r = s["profile_res"]
        stop = f" стоп-сигнал: {r['stop_reason']}." if r.get("stop") else ""
        return (f"Сделали профилирование: {r.get('rows')} строк × {r.get('cols')} колонок, пропусков {r.get('missing')}, "
                f"дисбаланс {r.get('imbalance')}, утечка {r.get('leak') or 'нет'}.{stop} Зачем: увидеть размер, пропуски и стоп-сигналы до EDA — "
                f"они решают, чистить данные или менять цель/выборку.")
    if key == "eda":
        return (f"Сделали EDA по цели «{s.target or '—'}»: распределения, корреляции с целью, матрица связи. "
                f"Зачем: найти, что связано с целью и где утечка/мультиколлинеарность, до выбора моделей.")
    if key == "preprocess()" and isinstance(s.get("preproc"), dict):
        p = s["preproc"]
        return (f"Сделали предобработку: задача {p.get('task')}, фич {p.get('n_features')} "
                f"(OneHot ≤15 · StandardScaler · 70/30 · seed=42). Зачем: модели едят числа, не текст; "
                f"сплит 70/30 и seed фиксированы — результат воспроизводим (инвариант контура).")
    if key == "select":
        n = len(s.get("candidates") or [])
        who = "агент сократил до" if (s.agent_mode and n < 5) else "выбрано"
        return (f"Сделали выбор моделей: {who} {n} кандидатов под задачу {(s.preproc or {}).get('task', '—')} из открытого пула. "
                f"Зачем: сравнивать только осмысленные для задачи модели, не весь список сразу.")
    if key == "evaluate":
        n = len(s.get("results") or [])
        mf = s.get("agent_metric_focus") or "f1"
        return (f"Сделали обучение и оценку: {n} моделей на одном тесте (70/30), фокус-метрика «{mf}». "
                f"Зачем: одинаковый тест у всех — сравнение честное, «лучшая» определяется по метрике задачи.")
    if key == "compare":
        best = s.results[s.best_i]["name"] if isinstance(s.get("results"), list) and s.get("best_i") is not None else "—"
        return (f"Сделали сравнение: лучшая «{best}» по метрике задачи на одном тесте. Зачем: выбрать одну модель для предсказания; "
                f"дальше — тестовый CSV и шаг 7 (иначе сравнение остаётся итогом).")
    if key == "predict" and getattr(s, "pred_df", None) is not None:
        return f"Сделали предсказание: predictions.csv ({s.pred_df.shape[0]} строк). Зачем: применить лучшую модель к новым строкам без цели."
    return f"Шаг «{key}» выполнен агентом: артефакт посчитан, дальше — следующий достижимый шаг контура."


def _agent_explain_step(s, key: str) -> str:
    """Пояснение по шагу (Этап 5): LLM пишет 1–2 предложения «что сделали и зачем», если ключ есть;
    БЕЗ ключа — детерминированное правило (_agent_rule_sentence), НИКОГДА не пустая строка
    (иначе «пояснение по каждому шагу» пропадало без ключа — то самое «обман»). Один раз на ключ."""
    ex = s.get("agent_explanations") or {}
    if "agent_explanations" not in s:
        s.agent_explanations = {}
    # ученик пояснения не показывает и LLM не дёргает (пустой ранний выход — и быстрее, и «ученик не решает»)
    if not s.agent_mode:
        return ""
    # пустое/пробельное значение (от старого дубля/краша) НЕ считается «уже объяснено» — пересчитываем
    if key in ex and str(ex.get(key) or "").strip():
        return ex.get(key, "")
    text = ""
    if s.agent_mode:
        facts = {"step": key}
        if key == "profile" and isinstance(s.get("profile_res"), dict):
            facts = {"step": key, **{k: s.profile_res.get(k) for k in ("rows", "cols", "missing", "imbalance", "leak")}}
        elif key == "eda":
            facts = {"step": key, "target": getattr(s, "target", None)}
        elif key == "preprocess()" and isinstance(s.get("preproc"), dict):
            facts = {"step": key, "task": s.preproc.get("task"), "n_features": s.preproc.get("n_features")}
        elif key == "select":
            facts = {"step": key, "n": len(s.get("candidates") or []), "task": (s.preproc or {}).get("task")}
        elif key == "evaluate":
            facts = {"step": key, "n_results": len(s.get("results") or []), "metric_focus": s.get("agent_metric_focus") or "f1"}
        elif key == "compare":
            facts = {"step": key, "best": (s.results[s.best_i]["name"] if isinstance(s.get("results"), list) and s.get("best_i") is not None else "—")}
        elif key == "predict":
            facts = {"step": key, "rows": int(getattr(s, "pred_df", None).shape[0]) if getattr(s, "pred_df", None) is not None else 0}
        try:
            res = _agent_call(s, f"По фактам шага «{key}» (только агрегаты) напиши 1–2 предложения: что сделали и зачем. Без строк данных.",
                              ctx=facts, max_tokens=160)
            text = (res or {}).get("answer", "").strip() if isinstance(res, dict) else ""
        except Exception:
            text = ""
    if text:
        s.agent_explanations[key] = text
    else:
        s.agent_explanations[key] = _agent_rule_sentence(s, key)
    return s.agent_explanations[key]


def _agent_explain_once(s, key: str) -> str:
    """Разовая обёртка над _agent_explain_step (сам мемоизирует по ключу)."""
    return _agent_explain_step(s, key)


def _agent_choose_eda_charts(s) -> list:
    """Агент решает КАКИЕ ГРАФИКИ строить (шаг 2): подмножество открытого набора
    {dist, corr, assoc, scatter, box}. Без ключа — весь стандартный набор (как у ученика, фолбэк детерминирован).
    В ctx — агрегаты (цель числовая?, |corr| топ). Строки данных не идут."""
    if not s.agent_mode:
        return list(_ACTIVE_CHARTS)
    if s.get("agent_charts_choice") is not None:
        return s.agent_charts_choice  # мемо: один LLM-выбор графиков на датасет (рендер EDA их просто фильтрует)
    facts = {"target": getattr(s, "target", None) or "—",
             "target_numeric": bool(s.df is not None and s.target and s.target in s.df.columns
                                    and s.df[s.target].dtype.kind in "iufcb")}
    try:
        num = s.df.select_dtypes(include="number").columns if s.df is not None else []
        topc = [c for c in num if c != s.target][:4]
        facts["corr_hint"] = [{"col": c, "abs_r": round(float(abs(s.corr.loc[c, s.target])), 2)
                               if s.corr is not None and s.target in (s.corr.columns if hasattr(s.corr, "columns") else []) else None}
                              for c in topc]
    except Exception:
        facts["corr_hint"] = []

    def _parse(ans: str, opts: list) -> tuple:
        m = re.search(r"ГРАФИКИ:\s*(.*?)(?:\||$)", ans or "", re.IGNORECASE)
        names = [n.strip().lower() for n in (m.group(1) if m else "").replace(",", " ").split()] if m else []
        kept = [o for o in opts if o in names][:4]
        reason = ""
        rm = re.search(r"ПРИЧИНА:\s*(.+)", ans or "", re.IGNORECASE)
        if rm:
            reason = rm.group(1).strip()
        return kept, reason
    question = ("Ты — агент учебного ML-контура. Выбери какие графики EDA построить из ОТКРЫТОГО набора "
                "(других графиков не существует): " + ", ".join(_ACTIVE_CHARTS) + ". ")
    question += ("Формат строго: «ГРАФИКИ: dist assoc | ПРИЧИНА: текст». Можно 1–4. Без причины всё равно верни список.")
    dec = _agent_decision(s, "eda_charts", list(_ACTIVE_CHARTS), question, _parse, ctx=facts, max_tokens=160)
    kept = [c for c in dec.get("chosen", []) if c in _ACTIVE_CHARTS]
    s.agent_charts_choice = kept if kept else list(_ACTIVE_CHARTS)
    return s.agent_charts_choice


def _agent_choose_preproc_mode(s) -> str:
    """Агент решает КАК предобрабатывать (шаг 3): mode из открытого {pupil, mentor}
    (влияет на пул кандидатов шага 4). Фолбэк pupil (как у ученика)."""
    modes = ["pupil", "mentor"]
    if s.get("agent_preproc_mode_choice") in modes:
        return s.agent_preproc_mode_choice  # мемо: одно решение на датасет
    facts = {"n_features": (s.preproc or {}).get("n_features"), "task_hint": (s.preproc or {}).get("task")}

    def _parse(ans: str, opts: list) -> tuple:
        m = re.search(r"РЕЖИМ:\s*(pupil|mentor)\b", ans or "", re.IGNORECASE)
        pick = m.group(1).lower() if m else ""
        reason = ""
        rm = re.search(r"ПРИЧИНА:\s*(.+)", ans or "", re.IGNORECASE)
        if rm:
            reason = rm.group(1).strip()
        return [pick] if pick in opts else [], reason
    question = ("Ты — агент учебного ML-контура. Выбери режим предобработки из ОТКРЫТОГО набора: pupil, mentor "
                "(других нет). Формат строго: «РЕЖИМ: pupil | ПРИЧИНА: текст».")
    dec = _agent_decision(s, "preproc_mode", modes, question, _parse, ctx=facts, max_tokens=120)
    pick = dec["chosen"][0] if dec.get("chosen") and dec["chosen"][0] in modes else "pupil"
    s.agent_preproc_mode_choice = pick
    return pick


def _agent_metric_focus(s) -> str:
    """Агент решает метрику фокуса (шаг 5/6): из открытого _OPEN_METRICS. Фолбэк по типу задачи."""
    task = (s.preproc or {}).get("task", "classification")
    fallback = {"clustering": "silhouette", "regression": "r2"}.get(task, "f1")
    if s.get("agent_metric_choice") in _OPEN_METRICS:
        return s.agent_metric_choice  # мемо: одно решение на датасет
    facts = {"task": task, "candidates": [c.name for c in (s.candidates or [])[:6]],
             "results_names": [r.get("name") for r in (s.results or [])[:6]]}

    def _parse(ans: str, opts: list) -> tuple:
        m = re.search(r"МЕТРИКА:\s*([a-z0-9_]+)\b", ans or "", re.IGNORECASE)
        pick = (m.group(1).lower() if m else "").strip()
        reason = ""
        rm = re.search(r"ПРИЧИНА:\s*(.+)", ans or "", re.IGNORECASE)
        if rm:
            reason = rm.group(1).strip()
        return [pick] if pick in opts else [], reason
    dec = _agent_decision(s, "metric_focus", list(_OPEN_METRICS),
                          ("Ты — агент учебного ML-контура. Выбери ОДНУ главную метрику задачи из открытого набора: "
                           + ", ".join(_OPEN_METRICS) + ". Формат строго: «МЕТРИКА: f1 | ПРИЧИНА: текст»."),
                          _parse, ctx=facts, max_tokens=120)
    pick = dec["chosen"][0] if dec.get("chosen") and dec["chosen"][0] in _OPEN_METRICS else None
    s.agent_metric_choice = pick or fallback
    return s.agent_metric_choice


def _agent_quality_verdict(s, once_key="_agent_verdict_done") -> str:
    """Агент пишет ВЕРДИКТ по качеству (шаг 6): «что нашли и что дальше» — короткий текст (LLM),
    фолбэк — правило. Один раз за сессию (guard). Строки данных не идут (только агрегаты/имена)."""
    if s.get(once_key):
        return s.get("agent_verdict") or ""
    s[once_key] = True
    facts = {"task": (s.preproc or {}).get("task", "classification"),
             "best": (s.results[s.best_i]["name"] if isinstance(s.get("results"), list) and s.get("best_i") is not None else "—"),
             "n_results": len(s.results or [])}
    res = _agent_call(s, "По фактном (только агрегаты): задача, лучшая модель, сколько моделей. Напиши 2–3 предложения: "
                        "что это значит и что делать дальше (переобучить / смотреть стоп-сигнал / оставить). Без строк данных.",
                      ctx=facts, max_tokens=200) if s.agent_mode else None
    text = (res or {}).get("answer", "").strip() if isinstance(res, dict) else ""
    reason = text or ("Правило: лучшая модель выбрана по главной метрике задачи; дальше — тест с порогом 0.5 "
                       "и проверка стоп-сигналов шага 1, если они были.")
    if text:
        s.agent_verdict = text
    else:
        s.agent_verdict = reason
    try:
        log(s.sid, s.mode, "agent_decision", {"point": "quality_verdict", "source": "llm" if text else "rules"})
    except Exception:
        pass
    return s.agent_verdict


def _agent_run_step(s, key: str) -> tuple:
    """Запускает шаг контура по ключу (Этап 3-lite). Возвращает (ok, msg). Не крашит: любая
    ошибка превращается в (False, ...). Запись в s.done происходит ТОЛЬКО при ok (и по правилам
    отдельных _do_*; compare добавляет done внутри, остальные — через этот хелпер при ok)."""
    fn = _AGENT_ACTIONS.get(key)
    if fn is None:
        return False, f"нет действия для шага «{key}»"
    if not _step_ready(s, key):
        ready = [k for k in AGENT_STEPS if _step_ready(s, k)]
        return False, (f"шаг «{key}» ещё не готов по данным (нужны предыдущие артефакты). "
                       f"Готовые сейчас: {ready or '—'}")
    try:
        ok, msg = fn(s)
        if ok and key != "compare":
            s.done.add(key)
        log(s.sid, s.mode, "agent_exec", {"step": key, "ok": int(ok), "n_done": len(s.done or set())})
        return ok, msg
    except Exception as e:
        return False, f"шаг «{key}» упал: {repr(e)}"


def _reflect_eval_llm(s, step: str, txt: str):
    """Один живой прогон оценки разбора нейронкой: промпт + _qa_call + разбор ответа.
    Возвращает (res_obj, res). Ничего не пишет в session_state — «Записать разбор» и «Ещё раз» используют это."""
    facts = _reflect_facts(s)
    q = RF.reflect_for(step, facts)
    cr = _qa_creds(s)
    prompt = (f"Оцени разбор студента по шагу «{RF.reflect_step_label(step)}». Сделай ТРИ не пересекающиеся части.\n"
              f"1) Первым словом ответа — «верно» или «не совсем». Разбор из 1–2 слов без факта артефакта — «не совсем».\n"
              f"2) Затем «Не названо: …» — ТОЛЬКО список того, что студент НЕ назвал или назвал неверно, через запятую, 1–2 предложения, БЕЗ значений, БЕЗ эталона, БЕЗ пересказа артефакта, БЕЗ «почему». Точка в конце, ничего больше.\n"
              f"3) Полный правильный ответ на тот же вопрос (фактические значения из артефакта: {q.get('artifact_hint') or 'факты шага на экране'} + что это значит для следующего шага), 3–5 предложений. Это эталон.\n"
              f"В самом конце ответа — блок «Эталон:» с частью 3 дословно. Часть 3 НЕ пиши нигде, кроме «Эталон:»; часть 2 и часть 3 не должны иметь ни одного общего предложения/значения.\n"
              f"Вопрос был: {q['text']}\nРазбор студента: {txt}")
    res = _qa_call(s, prompt, ctx=_qa_common(s), max_tokens=1200, timeout=150.0) if cr["key"] else {"answer": "", "backend": "none", "has_backend": False, "model": "", "q_len": 0, "a_len": 0}
    real = str(res.get("backend") or "").lower() in ("gigachat", "openai", "ollama") and bool(res.get("has_backend"))
    ans = (res.get("answer") or "").strip()
    if real and ans:
        verdict = "верно" if ans.lower().startswith("верно") else ("не совсем" if ans.lower().startswith("не совсем") else None)
        how, fb = "", ans
        if "эталон:" in ans.lower():
            head, _, tail = ans.partition("Эталон:") if "Эталон:" in ans else ans.partition("эталон:")
            how, fb = tail.strip(), head.strip()

        def _scrub(t: str) -> str:
            """Убираем служебную пометку «(нейронка)» из заголовков ответа LLM (в UI её больше нет)."""
            return t.replace("(нейронка)", "").replace("нейронка", "").strip()

        fb = _scrub(fb)
        how = _scrub(how)
        for mk in ("как нужно было ответить", "как нужно было ответить:", "как нужно было ответить"):
            idx = fb.lower().find(mk)
            if idx >= 0:
                fb = fb[:idx].strip()
                break
        for v in ("верно", "не совсем"):
            if fb.lower().startswith(v):
                fb = fb[len(v):].strip("\u2013—:.").strip()
                break
        how = how.strip()
        for mk in ("как нужно было ответить:", "как нужно было ответить", "эталон:", "эталон"):
            if how.lower().startswith(mk):
                how = how[len(mk):].strip(":—\u2013.").strip()
                break
        ok = True if verdict == "верно" else (False if verdict == "не совсем" else None)
        res_obj = {"ok": ok, "feedback": fb, "how": how, "answer_source": "llm"}
    else:
        reason = ("Ключ GigaChat не задан (env QA_GIGACHAT_KEY / QA_KEY / сайдбар «Ключ GigaChat») — оценку и эталон пишет только нейронка, локального текста тут не бывает."
                  if not cr["key"] else
                  "Нейронка не ответила: живой запрос не прошёл (сеть/таймаут/модель недоступна) — оценка и эталон не подставляются, их пишет только нейронка.")
        res_obj = {"ok": None, "feedback": reason, "how": "", "answer_source": "none"}
    return res_obj, res


def _reflect_commit(s, step: str, txt: str, res_obj: dict, res: dict):
    """Сохраняет результат разбора (текст студента + оценка нейронки) и пишет журнал.
    В рамках одного запуска датасета текст разбора не переписывается — сюда приходит прежний текст."""
    s.reflect_results[step] = {"ok": res_obj.get("ok"), "feedback": res_obj.get("feedback"), "how": res_obj.get("how"),
                               "answer": txt, "answer_source": res_obj.get("answer_source")}
    s.reflect_done.add(step)
    log(s.sid, s.mode, f"reflect:{step}", {"ok": int(res_obj.get("ok") is True), "concrete": int(bool(res_obj.get("concrete"))),
                                           "follow": int(bool(res_obj.get("follow"))), "words": len(txt.split()),
                                           "source": res_obj.get("answer_source"),
                                           "backend": str(res.get("backend", ""))[:16], "has_backend": bool(res.get("has_backend"))})


def _reflect_block(s, step: str):
    """Разбор по горячим следам (формат 1): открытый вопрос ПО ФАКТУ артефакта, без ответа в формулировке.
    После записи:  Ваш разбор (ответ остаётся на странице) →  Оценка ответа →  Как нужно было ответить (только из LLM).
    Маршрута «Куда дальше?» нет. Следующий шаг открывается сам после записи разбора.
    «Ещё раз» заново прогоняет разбор через нейронку (оценка + эталон), но НЕ даёт переписывать текст разбора
    в рамках одного запуска датасета — текст остаётся прежним, уходит только живой запрос."""
    if s.agent_mode:
        # Агент (auto) пишет разборы сам и продвигается без них — вопросы «Запишите разбор» не показываем,
        # чтобы не приставать к пользователю «какой ответ правильный» (факты шага — в брифе автопилота).
        return
    if step not in RF.REFLECT_STEPS or step not in s.done:
        return
    if step in s.reflect_done:
        res = s.reflect_results.get(step) or {}
        ans_txt = (res.get("answer") or "(без текста)").replace("\n", " \n")
        fb_txt = _end_dot((res.get("feedback") or "").replace("\n", " \n"))
        how_txt = _end_dot((res.get("how") or "").replace("\n", " \n"))
        src = res.get("answer_source")
        verb = " верно" if res.get("ok") else ("не совсем" if res.get("ok") is False else "нейронка не ответила")
        _blk("user", f"Ваш разбор шага «{RF.reflect_step_label(step)}»:", ans_txt)
        if src == "llm" and fb_txt:
            for v in ("верно", "не совсем"):
                if fb_txt.lower().startswith(v):
                    fb_txt = fb_txt[len(v):].strip("\u2013—:.").strip()
                    break
            _blk("llm", f"Оценка ответа: {verb}", fb_txt)
        else:
            _blk("aux", "Оценка ответа: нейронка не ответила",
                 fb_txt or "Оценку и «Не названо: …» пишет только нейронка — сейчас она не ответила (нет ключа GigaChat / сеть / таймаут / модель недоступна), локальный текст сюда не подставляется.")
        if how_txt and src == "llm":
            _blk("llm", "Как нужно было ответить:", how_txt)
        else:
            _blk("aux", "", "Эталонный ответ («как нужно было ответить») пишет только нейронка — сейчас она не ответила (нет ключа GigaChat/сеть/таймаут), эталон не подставляется.")
        # «Ещё раз»: заново прогнать разбор через нейронку. Активна только если нейронка не дала ответа
        # (answer_source != "llm"). Переписывать текст разбора в рамках одного запуска датасета нельзя —
        # заново уходит только живой запрос, текст остаётся прежним.
        can_retry = src != "llm"
        if st.button("Ещё раз", key=f"reflect_retry_{step}", disabled=(not can_retry),
                     help="Заново прогнать разбор через нейронку (оценка и эталон). Активна, только если нейронка не ответила. Текст разбора остаётся прежним — переписывать его в рамках одного запуска датасета нельзя."):
            stored = (res.get("answer") or "").strip()
            if not stored:
                st.warning("Текста разбора нет — «Ещё раз» нечего переоценивать.")
            else:
                with st.spinner("Нейронка переоценивает разбор…"):
                    nres_obj, nres = _reflect_eval_llm(s, step, stored)
                _reflect_commit(s, step, stored, nres_obj, nres)
                st.rerun()
        if can_retry:
            st.caption("Нейронка не ответила — «Ещё раз» попробует получить оценку и эталон заново.")
        else:
            st.caption("Нейронка ответила — разбор закрыт, «Ещё раз» недоступна.")
        return
    q = RF.reflect_for(step, _reflect_facts(s))
    st.markdown(f"**Разбор шага «{RF.reflect_step_label(step)}».** {q['text']}")
    txt = st.text_area("Ваш разбор (факт из артефакта шага + что это значит для следующего шага)", key=f"reflect_{step}",
                       height=120, placeholder="")
    if st.button("Записать разбор", key=f"reflect_go_{step}"):
        if not txt.strip():
            st.warning("Разбор пустой — напишите хотя бы один факт и последствие.")
        else:
            res_obj, res = _reflect_eval_llm(s, step, txt)
            _reflect_commit(s, step, txt, res_obj, res)
            st.rerun()
def _top_corr_lines(s, target, n=4):
    """Самые сильные числовые корреляции С ЦЕЛЬЮ (значение, знак). Только если цель в числовой матрице корреляций. Только агрегаты."""
    df = getattr(s, "df", None)
    if df is None or not target or target not in df.columns:
        return []
    try:
        num = df.select_dtypes(include="number").columns
        if target not in num:
            return []  # цель не числовая → в матрице корреляций её нет → не пишем связи с целью
        cols = [c for c in num if c != target]
        if len(cols) < 2:
            return []
        ser = df[cols].corrwith(df[target]).dropna()
        ser = ser.reindex(ser.abs().sort_values(ascending=False).index)[:n]
        return [f"{c}: {v:+.2f}" for c, v in ser.items()]
    except Exception:
        return []


def _top_corr_pairs(s, target=None, n=6):
    """Самые сильные корреляции между ЛЮБЫМИ двумя числовыми признаками (пары, |r|).
    Пары с целевой (если она есть в матрице) исключаются — они отдельной строкой «с целью», без дубля."""
    df = getattr(s, "df", None)
    if df is None:
        return []
    try:
        cols = list(df.select_dtypes(include="number").columns)
        if len(cols) < 2:
            return []
        cmat = df[cols].corr().abs()
        t = target if target in cols else None
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                if t and (a == t or b == t):
                    continue
                v = float(cmat.at[a, b])
                if pd.notna(v):
                    pairs.append((f"{a} ↔ {b}", v))
        pairs.sort(key=lambda x: -x[1])
        return [f"{p}: {v:.2f}" for p, v in pairs[:n]]
    except Exception:
        return []


def _top_assoc_lines(s, target, n=5):
    """Самые сильные связи матрицы (|r|/V/η, шкала 0..1) с целью — только если цель есть в колонках матрицы."""
    ax = getattr(s, "assoc", None) or {}
    mat = ax.get("matrix") if isinstance(ax, dict) else None
    if mat is None or getattr(mat, "empty", True) or not target or target not in mat.columns:
        return []
    try:
        row = mat[target]
        items = [(c, float(v)) for c, v in row.items() if c != target and pd.notna(v)]
        items.sort(key=lambda x: -abs(x[1]))
        return [f"{c}: {abs(v):.2f}" for c, v in items[:n]]
    except Exception:
        return []


def _top_assoc_pairs(s, target=None, n=8):
    """Самые сильные связи матрицы между ЛЮБЫМИ двумя признаками (|r|/V/η, шкала 0..1).
    Пары с целевой (если она есть в колонках матрицы) исключаются — они отдельной строкой «с целью», без дубля."""
    ax = getattr(s, "assoc", None) or {}
    mat = ax.get("matrix") if isinstance(ax, dict) else None
    if mat is None or getattr(mat, "empty", True):
        return []
    try:
        cols = list(mat.columns)
        t = target if target in cols else None
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                if t and (a == t or b == t):
                    continue
                v = float(mat.at[a, b]) if a in mat.index and b in mat.columns else float("nan")
                if pd.notna(v):
                    pairs.append((f"{a} ↔ {b}", abs(v)))
        pairs.sort(key=lambda x: -x[1])
        return [f"{p}: {v:.2f}" for p, v in pairs[:n]]
    except Exception:
        return []

def _reflect_facts(s) -> dict:
    """Факты сессии для разбора (только агрегаты: имена, числа, предупреждения — без строк данных)."""
    pre = s.preproc or {}
    prof = s.profile_res or {}
    ax = s.assoc or {}
    mat = ax.get("matrix") if isinstance(ax, dict) else None
    assoc_top = ""
    try:
        if mat is not None and not getattr(mat, "empty", True):
            cols = list(mat.columns)
            tgt = s.target
            if tgt and tgt in cols:
                row = mat[tgt]
                items = [(c, float(row[c])) for c in cols if c != tgt and pd.notna(row[c])]
                items.sort(key=lambda x: -x[1])
                assoc_top = "; ".join(f"{c} ↔ {tgt}: {v:.2f}" for c, v in items[:4]) or "заметных связей с целью не нашлось"
    except Exception:
        assoc_top = ""
    facts = {
        "rows": prof.get("rows"), "cols": prof.get("cols"), "imbalance": prof.get("imbalance"),
        "missing_pct": prof.get("missing"), "leak": prof.get("leak"), "dropped_cat": pre.get("dropped_cat"),
        "target": s.target, "assoc_top": assoc_top, "num_cols": pre.get("num_cols"),
        "n_features": pre.get("n_features"), "classes": pre.get("classes"),
        "candidates": [c.name for c in (s.candidates or [])] if s.get("candidates") else [],
        "best_name": (s.results[s.best_i]["name"] if s.results and s.best_i is not None else None),
        "why_best": (P.k_explain(s.results, s.best_i) if s.results and s.best_i is not None else ""),
        "metrics_info": {r["name"]: r.get("metrics") for r in (s.results or [])},
    }
    return facts


def _strip_opt(o: str) -> str:
    """Убирает ведущую букву варианта («A) », «б) ») из подписи опции теста (для экрана и отчёта;
    в хранилище буквы остаются — по ним работает перемешивание/проверка)."""
    import re
    return re.sub(r"^[A-CА-Ва-в]\s*[).]\s*", "", o).strip()


def _test_answered_now(s):
    """Живой счёт отвеченных вопросов теста: читаем значения прямо из session_state виджетов
    (ключи test_a_<i>_<round> / test_mc_<i>_<round>), а не из копий q["a"]/mq["choice"].
    Копии в s.test_questions обновляются только ВНУТРИ цикла рендера виджетов позже в этом же
    прогоне → при прямом чтении dict счёт отставал на один rerun: «отвечено 1/10» держалось,
    когда первый ответ уже стерли/пусто. Плюс защита от None и пробелов."""
    n = 0
    for i in range(len(getattr(s, "test_questions", None) or [])):
        v = st.session_state.get(f"test_a_{i}_{s.test_round}")
        if isinstance(v, str) and v.strip():
            n += 1
    for i in range(len(getattr(s, "test_mc_questions", None) or [])):
        v = st.session_state.get(f"test_mc_{i}_{s.test_round}")
        if v is not None and str(v).strip():
            n += 1
    return n


def _clear_test_widget_keys():
    """Сносим «хвосты» виджетов теста прошлых раундов из session_state (ключи test_a_*/test_mc_*).
    «Пройти заново»/«Начать тест» чистят списки вопросов, но не ключи виджетов — при повторном
    использовании ключа старое значение вернулось бы в новый раунд."""
    for k in list(st.session_state.keys()):
        if k == "test_mc_questions":
            continue
        if k.startswith("test_a_") or k.startswith("test_mc_"):
            del st.session_state[k]


def _qa_common(s):
    """Всё, что видит пользователь на шагах 0-9 (только агрегаты: имена/типы/счётчики/метрики/тексты)."""
    pre = getattr(s, "preproc", None) or {}
    prof = getattr(s, "profile_res", None) or {}
    dtype_rows = []
    df = getattr(s, "df", None)
    if df is not None:
        try:
            dtype_rows = [{"колонка": str(c), "тип": str(df[c].dtype),
                           "уникальных": int(df[c].nunique(dropna=True)), "пропусков": int(df[c].isna().sum())}
                          for c in df.columns]
        except Exception:
            dtype_rows = []
    tcounts = None
    tgt = s.target if s.target not in (None, "— нет цели —") else None
    if df is not None and tgt and tgt in df.columns:
        try:
            tcounts = {str(k): int(v) for k, v in df[tgt].value_counts(dropna=False).items()}
        except Exception:
            tcounts = None
    ax = getattr(s, "assoc", None) or {}
    mat = ax.get("matrix") if isinstance(ax, dict) else None
    assoc_top = ""
    try:
        if mat is not None and not getattr(mat, "empty", True):
            cols = list(mat.columns)
            if tgt and tgt in cols:
                row = mat[tgt]
                items = [(c, float(row[c])) for c in cols if c != tgt and pd.notna(row[c])]
                items.sort(key=lambda x: -x[1])
                assoc_top = "; ".join(f"{c} ↔ {tgt}: {v:.2f}" for c, v in items[:4]) or "заметных связей с целью не нашлось"
    except Exception:
        assoc_top = ""
    done = [k for k in (getattr(s, "done", None) or [])][:12]
    rows = getattr(s, "results", None) or []
    bi = s.best_i if getattr(s, "best_i", None) is not None else None
    ktxt = ""
    feat_imp = None
    try:
        if rows and bi is not None and 0 <= bi < len(rows):
            ktxt = P.k_explain(rows, bi) or ""
            m = rows[bi].get("model")
            if m is not None and hasattr(m, "feature_importances_"):
                fns = pre.get("feature_names") or []
                if fns:
                    imp = pd.Series(m.feature_importances_, index=fns).sort_values()
                    feat_imp = [(str(i), float(v)) for i, v in imp.tail(12).items()]
    except Exception:
        ktxt, feat_imp = "", None
    src = getattr(s, "case", "") or ""
    return qa.build_qa_context(
        pre, rows, bi, profile=prof, warnings=(getattr(s, "warnings", None) or []),
        feat_imp=feat_imp, k_explain=ktxt, dtype_rows=dtype_rows,
        cat_cols=pre.get("cat_cols") or pre.get("dropped_cat"), classes=pre.get("classes"),
        n_features=pre.get("n_features"), dropped_cat=pre.get("dropped_cat"),
        target_counts=tcounts, assoc_top=assoc_top, profile_lines=prof.get("lines") if isinstance(prof, dict) else None,
        done_steps=done, source_label=src, mode=getattr(s, "mode", "Ученик"),
        study_rows=getattr(s, "study_results", None) or [])

def _qa_context_ds(s):
    """Сайдбар «Спроси про датасет»: то же, что видит пользователь (только агрегаты)."""
    return _qa_common(s)

def _qa_context_step6(s):
    """Контекст карточки шага 6: результаты сессии + всё, что видит пользователь (агрегаты)."""
    return _qa_common(s)

def _qa_context_step9(s):
    """Контекст карточки шага 9: перебор гиперпараметров лучшей модели + общее состояние."""
    return _qa_common(s)

def _qa_ask(s, kind: str):
    """Колбэк кнопки «Спросить»: вопрос уходит выбранному ответчику (GigaChat, если ключ есть и отвечает);
    фолбэк — структурный шаблон. Журнал — только агрегаты (текст вопроса/ответа не пишется)."""
    qkey = {"ds": "qa_ds_q", "step6": "qa_step6_q", "step9": "qa_step9_q"}.get(kind, "qa_ds_q")
    ak = {"ds": "_qa_ds_answer", "step6": "_qa_step6_answer", "step9": "_qa_step9_answer"}[kind]
    ctx_fn = {"ds": _qa_context_ds, "step6": _qa_context_step6, "step9": _qa_context_step9}[kind]
    ctx = ctx_fn(s)
    question = st.session_state.get(qkey, "")
    s[ak] = None
    res = _qa_call(s, str(question or "").strip(), ctx=ctx, max_tokens=700, timeout=120.0)
    s[ak] = res
    try:
        log(s.sid, s.mode, "qa_llm",
            {"kind": kind, "backend": res.get("backend"), "requested": res.get("requested"),
             "has_backend": bool(res.get("has_backend")), "q_len": int(res.get("q_len", 0)),
             "a_len": int(res.get("a_len", 0)), "model": str(res.get("model", ""))[:32]})
    except Exception:
        pass

def _qa_render(res):
    """Только ответ, без подписей."""
    if not res:
        return
    st.success(res.get("answer") or "(пустой ответ)")

def _html_report(s, target):
    """Собирает контекст и вызывает RH.build_report — паспорт, EDA (агрегаты+графики), предобработка,
    кандидаты, метрики/лучшая/CM/важность, разборы (ваш ответ → оценка нейронки → эталон нейронки),
    опционально история чата и тест полностью (флаги s._rep_include_chat / s._rep_include_test). Без журнала."""
    prof = s.profile_res or {}
    pre = s.preproc or {}
    corr = (s.corr) if hasattr(s, "corr") else None
    assoc = s.assoc or {}
    counts = (prof.get("counts") or (prof.get("target_counts") or {})) if isinstance(prof, dict) else {}
    if not counts and target and getattr(s, "df", None) is not None and target in s.df.columns:
        try:
            counts = {str(k): int(v) for k, v in s.df[target].value_counts(dropna=False).items()}
        except Exception:
            counts = {}
    try:
        import pandas as _pd
        _corr_d = corr if (isinstance(corr, _pd.DataFrame)) else None
        _assoc_d = assoc.get("matrix") if isinstance(assoc, dict) else (assoc if isinstance(assoc, _pd.DataFrame) else None)
    except Exception:
        _corr_d, _assoc_d = None, None
    png = getattr(s, "_png_ctx", None) or {}
    if not isinstance(png, dict):
        png = {}
    # --- EDA-графики в отчёт ГАРАНТИРОВАННО (цветные, matplotlib Agg): если шаг 2 не выполнялся в UI
    #    (агентный режим гонит контур без сайдбар-кнопок → s._png_ctx/фигуры не заполняются), досчитываем
    #    из агрегатов/df прямо здесь. Любая ошибка по одному графику -> None (отчёт не падает).
    def _b(kind, **kw):
        try:
            return P._png_from_agg(kind, **kw)
        except Exception:
            return None
    _ed = getattr(s, "eda_extras", None) or {}
    _png_dist = png.get("png_dist") or _b("dist", counts=counts) if counts else None
    if getattr(s, "df", None) is not None and target and target in s.df.columns:
        try:
            if _corr_d is None:
                _nc = [c for c in s.df.select_dtypes(include="number").columns if c != target]
                if len(_nc) >= 2:
                    _corr_d = s.df[_nc].corr()
        except Exception:
            pass
        try:
            if _assoc_d is None:
                _a = P.eda_assoc_matrix(s.df, target)
                _assoc_d = _a.get("matrix") if isinstance(_a, dict) else None
        except Exception:
            pass
        try:
            if not png.get("png_scatter") and s.scatter_x and s.scatter_y:
                _png_scatter = P.chart_png("scatter", df=s.df, target=target, x=s.scatter_x, y=s.scatter_y)
            else:
                _png_scatter = png.get("png_scatter")
        except Exception:
            _png_scatter = png.get("png_scatter")
        try:
            if not png.get("png_box"):
                _nb = [c for c in s.df.select_dtypes(include="number").columns if c != target]
                _png_box = P.chart_png("box", df=s.df, target=target, col=_nb[0]) if _nb else None
            else:
                _png_box = png.get("png_box")
        except Exception:
            _png_box = png.get("png_box")
    else:
        _png_scatter = png.get("png_scatter")
        _png_box = png.get("png_box")
    _png_corr = png.get("png_corr") or _b("corr", corr=_corr_d) if _corr_d is not None else None
    _png_assoc = png.get("png_assoc") or _b("assoc", assoc=_assoc_d) if _assoc_d is not None else None
    ctx = {
        "sid": getattr(s, "sid", "") or "—", "mode": getattr(s, "mode", "Ученик"), "case": getattr(s, "case", "демо"),
        "student_name": getattr(s, "name_group", "") or "",
        "target": target or "—", "task": pre.get("task", "classification"),
        "profile_lines": prof.get("lines") if isinstance(prof, dict) else None,
        "stop_reason": prof.get("stop_reason") if isinstance(prof, dict) else "",
        "counts": counts if counts else None,
        "corr": _corr_d, "assoc": _assoc_d,
        "png_dist": _png_dist,
        "png_corr": _png_corr,
        "png_assoc": _png_assoc,
        "png_scatter": _png_scatter,
        "png_box": _png_box,
        "preproc": {"task": pre.get("task"), "n_features": pre.get("n_features"), "num_cols_count": pre.get("num_cols_count"),
                    "dummy_count": pre.get("dummy_count"), "dropped_cat": pre.get("dropped_cat"), "classes": pre.get("classes"),
                    "warnings": getattr(s, "warnings", None) or []},
        "candidates": [{"name": c.name if hasattr(c, "name") else str(c), "why": getattr(c, "why", "") or ""} for c in (s.candidates or [])] if s.get("candidates") else [],
        "results": [{"name": r.get("name"), "metrics": r.get("metrics") or {}, "sec": r.get("sec")} for r in (s.results or [])],
        "best_i": s.best_i if getattr(s, "best_i", None) is not None else None,
        "png_cm": png.get("png_cm") if isinstance(png, dict) else None,
        "png_imp": png.get("png_imp") if isinstance(png, dict) else None,
        "reflect_results": getattr(s, "reflect_results", {}) or {},
        "study_rows": [{"step": k, "step_label": RF.reflect_step_label(k), "answer": (v or {}).get("answer") or "", "how": (v or {}).get("how") or ""}
                       for k, v in (getattr(s, "reflect_results", {}) or {}).items()],
    }
    if s._rep_include_chat:
        ctx["chat_history"] = list(getattr(s, "chat_history", []) or [])
    if s._rep_include_test:
        t = {"questions": [], "mc_questions": [], "total": None, "max_score": None}
        for q in (getattr(s, "test_questions", []) or []):
            t["questions"].append({"q": q.get("q") or "", "a": q.get("a") or ""})
        for m in (getattr(s, "test_mc_questions", []) or []):
            t["mc_questions"].append({"q": m.get("q") or "", "options": list(m.get("options") or []),
                                      "correct": m.get("correct"), "choice": m.get("choice"), "score": m.get("score")})
        if getattr(s, "test_results", None):
            last = s.test_results[-1] if isinstance(s.test_results, list) and s.test_results else None
            if isinstance(last, dict):
                t["total"], t["max_score"] = last.get("total"), last.get("max")
        ctx["test"] = t
    #  Шаг 6 · графики анализа по типу задачи (в ЦВЕТЕ) -> в отчёт.
    #  Основной путь — analysis_charts_png (matplotlib Agg, БЕЗ kaleido, гарантированно цветной);
    #  plotly-фигуры из сессии — запасной путь (fig_png требует kaleido).
    _ac = s.get("analysis_charts") if isinstance(s.get("analysis_charts"), dict) else None
    if _ac is None and getattr(s, "preproc", None) and getattr(s, "results", None):
        try:
            _bi = s.best_i if getattr(s, "best_i", None) is not None else (P.compare_best(s.results) if s.results else None)
            _cand = P.analysis_charts(s.preproc, s.results, _bi)
            if isinstance(_cand, dict):
                _ac = _cand
                s.analysis_charts = _cand
        except Exception:
            _ac = None
    _ac_pngs = {}
    if getattr(s, "preproc", None) and getattr(s, "results", None):
        try:
            _bi = s.best_i if getattr(s, "best_i", None) is not None else (P.compare_best(s.results) if s.results else None)
            _ac_pngs = P.analysis_charts_png(s.preproc, s.results, _bi)
        except Exception:
            _ac_pngs = {}
    def _ac_png(fig):
        try:
            if fig is None:
                return None
            return P.fig_png(fig)
        except Exception:
            return None
    _task_pre = pre.get("task", "classification")
    ctx["ac_clust_pca"] = _ac_pngs.get("clust_pca") if (_ac_pngs and _ac_pngs.get("clust_pca")) else (_ac_png(_ac.get("clust_pca")) if (_ac and _task_pre == "clustering") else None)
    ctx["ac_resid"] = _ac_pngs.get("resid") if (_ac_pngs and _ac_pngs.get("resid")) else (_ac_png(_ac.get("resid")) if (_ac and _task_pre == "regression") else None)
    ctx["ac_clf_pca"] = _ac_pngs.get("clf_pca") if (_ac_pngs and _ac_pngs.get("clf_pca")) else (_ac_png(_ac.get("clf_pca")) if (_ac and _task_pre == "classification") else None)
    return RH.build_report(ctx)


def _qa_panel_context(s):
    """Контекст для правой панели: агрегаты сессии + история диалога (для чата)."""
    ctx = _qa_common(s)
    if s.chat_history:
        ctx["chat_history"] = s.chat_history[-10:]
    return ctx

def _qa_chat_panel(s):
    """Режим «Чат по датасету»: многоходовый диалог с LLM, контекст сессии + история.
    Недоступен, пока идёт тест (s.test_phase == "asking")."""
    if s.test_phase == "asking":
        st.info("Идёт тест — чат временно недоступен. Завершите тест (кнопка «Проверить ответы» или таймер 5 мин), чтобы вернуться в чат.")
        return
    st.markdown("**Чат по датасету**")
    st.caption("Вопросы про данные и шаги — LLM видит контекст сессии и историю диалога.")

    for msg in s.chat_history:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.write(msg["text"])

    q = st.chat_input("Ваш вопрос про датасет…", key="qa_chat_input")
    if q:
        s.chat_history.append({"role": "user", "text": q})
        ctx = _qa_panel_context(s)
        ov = _qa_overrides(s)
        try:
            res = qa.answer(q, ctx, backend=_qa_backend_choice(s),
                            base=ov["base"], key=ov["key"], model=ov["model"], max_tokens=700, timeout=25.0)
        except Exception as e:
            res = {"answer": f"Помощник временно недоступен — структурный шаблон контура ({e}).",
                   "backend": "none", "has_backend": False}
        s.chat_history.append({"role": "assistant", "text": res.get("answer") or "(пустой ответ)"})
        try:
            log(s.sid, s.mode, "qa_panel_chat",
                {"backend": res.get("backend"), "has_backend": bool(res.get("has_backend")),
                 "q_len": len(q), "a_len": len(res.get("answer") or "")})
        except Exception:
            pass
        st.rerun()

    if s.chat_history:
        if st.button("Очистить чат", key="qa_chat_clear"):
            s.chat_history = []
            st.rerun()

def _parse_llm_questions(text: str) -> list[dict]:
    """Извлекает вопросы и ожидаемые короткие ответы из ответа LLM.
    Формат: 1. Вопрос? → ответ: X / ответ: 42 / ответ: logistic regression
    Возвращает [{"q": "...", "expected": "..."}, ...]."""
    import re
    out = []
    lines = text.splitlines() if text else []
    current_q = None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # строка-вопрос: начинается с цифры
        m = re.match(r"^(\d+)[\.\)\:\-]\s*(.+)", s)
        if m:
            if current_q:
                out.append(current_q)
            q_text = m.group(2).strip()
            # ответ может быть на той же строке: «1. Вопрос? → ответ: X»
            same_line_ans = ""
            m_ans = re.search(r"→\s*ответ\s*[:\-→]?\s*(.+)", q_text, re.IGNORECASE)
            if m_ans:
                same_line_ans = m_ans.group(1).strip().rstrip(".").strip()
            # убираем trailing "? → ответ: ..." из текста вопроса
            q_clean = re.sub(r"\s*[\?\:]?\s*→\s*.*", "", q_text).strip().rstrip("?")
            current_q = {"q": q_clean, "expected": same_line_ans}
        elif current_q is not None and "ответ" in s.lower():
            m_a = re.search(r"ответ\s*[:\-→]?\s*(.+)", s, re.IGNORECASE)
            if m_a:
                current_q["expected"] = m_a.group(1).strip().rstrip(".").strip()
    if current_q:
        out.append(current_q)
    # фолбэк: если LLM не дал ожидаемых ответов — просто вопросы
    if not out and text:
        qs = [text.strip()]
        out = [{"q": q, "expected": ""} for q in qs[:5]]
    return out[:5]

def _parse_llm_grades(text: str, n: int) -> list[tuple[int, str]]:
    """Извлекает оценки (0-5) и конкретный фидбек из ответа LLM.
    Возвращает [(score, specific_feedback), ...]."""
    import re
    results = []
    for i in range(n):
        score = 0
        # Ищем оценку рядом с номером вопроса
        patterns = [
            rf"{i+1}[\.\)\:]\s*.*?(\d+)\s*/\s*5",
            rf"{i+1}[\.\)\:]\s*.*?(\d+)\s*из\s*5",
            rf"оценка\s*[:\-]?\s*(\d+)",
            rf"балл\s*[:\-]?\s*(\d+)",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                try:
                    sc = int(m.group(1))
                    if 0 <= sc <= 5:
                        score = sc
                        break
                except ValueError:
                    pass
        # Конкретный фидбек: ищем текст после номера вопроса, до следующего номера
        fb = f"Оценка {score}/5."
        block_match = re.search(rf"{i+1}[\.\)\:]\s*(.*?)(?=\n\s*\d+[\.\)\:]|\Z)", text, re.IGNORECASE | re.DOTALL)
        if block_match:
            block = block_match.group(1).strip()
            # убираем саму оценку из блока, оставляем фидбек
            fb_clean = re.sub(r"[\d/\\]+", "", block).strip().rstrip(".")
            if fb_clean and len(fb_clean) > 5:
                fb = fb_clean[:300]
        results.append((score, fb))
    while len(results) < n:
        results.append((0, "Не оценено."))
    return results[:n]

def _parse_llm_mc_questions(text: str) -> list[dict]:
    """Извлекает MCQ-вопросы (теория) из ответа LLM — ТЕРПИМАЯ К ФОРМАТУ.
    Принимает нумерацию 1-10 (не только 6-10), «Вопрос N», варианты «A) x»/«A. x»/«A x»/«x)»,
    маркер ответа «ответ: B»/«→ ответ: B»/«Ответ B». Возвращает до 5 вопросов."""
    import re
    out = []
    lines = text.splitlines() if text else []
    current = None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # начало нового вопроса: «6. Вопрос?», «Вопрос 6: ...», «6) ...»
        m_num = re.match(r"^(\d{1,2})[\.\)\:\-]\s*(.+)", s)
        m_v = re.match(r"^Вопрос\s*(\d{1,2})[\.\)\:\-]?\s*(.+)", s, re.IGNORECASE)
        if m_num and int(m_num.group(1)) >= 1:
            if current:
                out.append(current)
            current = {"q": m_num.group(2).strip().rstrip("?"), "options": [], "correct": 0}
        elif m_v and int(m_v.group(1)) >= 1:
            if current:
                out.append(current)
            current = {"q": m_v.group(2).strip().rstrip("?"), "options": [], "correct": 0}
        elif current is not None:
            mo = re.match(r"^([A-D])[\.\)\:\-]?\s*(.+)", s)
            if mo:
                current["options"].append(f"{mo.group(1)}) {mo.group(2).strip()}")
            ma = re.search(r"ответ\s*[:\-]?\s*([A-D])", s, re.IGNORECASE)
            if ma:
                current["correct"] = ord(ma.group(1).upper()) - ord("A")
    if current:
        out.append(current)
    # отбрасываем «короткие» вопросы без вариантов (они относятся к части 1, а не к MCQ)
    with_opts = [it for it in out if len(it.get("options") or []) >= 2]
    out = with_opts if with_opts else out
    # нормализуем: у вопроса без вариантов дадим заглушку; правильный индекс в пределах списка
    for item in out:
        if not item.get("options"):
            item["options"] = ["A) вариант 1", "B) вариант 2", "C) вариант 3"]
            item["correct"] = 1
        elif not (0 <= item.get("correct", 0) < len(item["options"])):
            item["correct"] = max(0, min(item.get("correct", 0), len(item["options"]) - 1))
    return out[:5]
def _shuffle_mc_options(mcqs):

    """Перемешивает варианты A/B/C у MCQ и корректирует индекс правильного ответа.
    Детерминированно (seed по содержимому вариантов — одинаковый набор даёт одинаковый порядок
    в раунде, не зависит от глобального random-состояния; «reproducibility»-инвариант не трогаем)."""
    out = []
    for m in mcqs:
        opts = list(m.get("options") or [])
        if not opts:
            out.append({**m, "options": ["A) вариант 1", "B) вариант 2", "C) вариант 3"], "correct": 1})
            continue
        correct_letter = opts[m.get("correct", 0)][0] if m.get("correct", 0) < len(opts) else opts[0][0]
        seed = sum(ord(c) for c in "".join(opts)) + len(opts)
        rnd = random.Random(seed)
        rnd.shuffle(opts)
        new_correct = next((i for i, o in enumerate(opts) if o.startswith(correct_letter + ")")), 0)
        out.append({**m, "options": opts, "correct": new_correct})
    return out

def _qa_test_panel(s):
    """Режим «Тест по работе»: 5 коротких + 5 MCQ. Таймер 5 мин, прогресс-бар,
    перемешанные варианты, новые вопросы каждый раунд, CSV-результат, блок в блокнот.
    Открывается только после прохождения 6 шагов в «Работе с данными» (профиль→…→сравнение)."""
    # Устойчивость к отсутствующим ключам сессии (иначе KeyError в ветках asking/grading/done).
    if not isinstance(getattr(s, "test_questions", None), list):
        s.test_questions = []
    if not isinstance(getattr(s, "test_mc_questions", None), list):
        s.test_mc_questions = []
    if getattr(s, "test_phase", None) not in ("idle", "asking", "grading", "done"):
        s.test_phase = "idle"
    if not isinstance(getattr(s, "test_results", None), list):
        s.test_results = []
    if getattr(s, "test_round", None) is None:
        s.test_round = 0
    if getattr(s, "test_start_time", None) is None:
        s.test_start_time = None

    _need = {"profile", "eda", "preprocess()", "select", "evaluate", "compare"}
    _done = set(getattr(s, "done", None) or [])
    if not _need.issubset(_done):
        _blk("aux", "Тест откроется после прохождения всех 6 шагов в «Работе с данными»: "
                   "профиль, EDA, предобработка, выбор моделей, обучение и оценка, сравнение.")
        return
    st.markdown("**Тест по выполненной работе**")
    st.caption("5 вопросов по вашей сессии (1–3 слова/число) + 5 теоретических MCQ (определения, алгоритмы). Время: 5 мин.")

    # Автопроверка по таймеру (5 мин = 300 с)
    timer_expired = False
    if s.test_phase == "asking" and s.test_start_time is not None:
        elapsed = time.time() - s.test_start_time
        if elapsed >= 300:
            timer_expired = True

    if s.test_phase == "idle":
        if s.get("_test_form_error"):
            st.error(s._test_form_error)
        if st.button("Начать тест", key="test_start", type="primary"):
            # снимок предыдущего состояния — при ошибке формирования возвращаем всё как было
            s._test_form_error = ""  # сбрасываем сообщение об ошибке предыдущей попытки
            _prev_round = s.test_round
            _prev_qs = list(getattr(s, "test_questions", None) or [])
            _prev_mcqs = [dict(m) for m in (getattr(s, "test_mc_questions", None) or [])]
            _prev_start = s.test_start_time
            s._qa_key_stash = str(st.session_state.get("qa_gigachat_key") or "").strip()  # ключ переживает тест
            s.test_round += 1
            s.test_start_time = time.time()
            try:
                ctx = _qa_common(s)
                prompt = (
                    f"Сгенерируй вопросы для раунда {s.test_round} теста по выполненной работе (контекст сессии ниже). "
                    "Вопросы должны быть ДРУГИМИ, чем в предыдущих раундах — другие формулировки и другие аспекты.\n\n"
                    "ЧАСТЬ 1 — 5 вопросов с коротким фактическим ответом (1–3 слова или число). "
                    "Формат: 1. Вопрос? → ответ: <ожидаемый ответ>\n... 5. Вопрос? → ответ: <ожидаемый ответ>\n\n"
                    "ЧАСТЬ 2 — 5 теоретических вопросов (определения, алгоритмы, метрики) с вариантами A/B/C и одним правильным. "
                    "Формат:\n6. Вопрос?\n   A) вариант\n   B) вариант\n   C) вариант\n   → ответ: B\n... 10. ...\n\n"
                    "Не задавай открытые вопросы. Каждый короткий ответ — однозначен по контексту."
                )
                with st.spinner("ИИ готовит вопросы…"):
                    qs, mcqs = [], []
                    try:
                        ov = _qa_overrides(s)
                        res = qa.answer(prompt, ctx, backend=_qa_backend_choice(s),
                                        base=ov["base"], key=ov["key"], model=ov["model"], max_tokens=1200, timeout=25.0)
                        ans = res.get("answer", "")
                        qs = _parse_llm_questions(ans)
                        mcqs = _parse_llm_mc_questions(ans)
                    except Exception as e:
                        # LLM недоступен (нет ключа/сеть/модель не отвечает) — не ломаем тест и не «штрафуем»
                        # попытку: ниже вопросы всегда добираются из встроенного пула (5+5).
                        try:
                            log(s.sid, s.mode, "qa_panel_test_llm_unavailable", {"err": repr(e)[:120], "round": s.test_round})
                        except Exception:
                            pass
                    # перемешиваем варианты (детерминированно; правильно def _shuffle_mc_options на месте)
                    mcqs = _shuffle_mc_options(mcqs)
                # ВСЕГДА ровно 10 вопросов: если LLM вернул меньше/недоступен — дополняем встроенными пулами (по датасету + теория)
                qs = qs if isinstance(qs, list) else []
                mcqs = mcqs if isinstance(mcqs, list) else []
                if len(qs) < 5:
                    qs = qs + _TEST_SHORT_DEFAULTS[len(qs):5]
                if len(mcqs) < 5:
                    mcqs = mcqs + _TEST_MC_DEFAULTS[len(mcqs):5]
                qs = qs[:5]
                mcqs = mcqs[:5]
                s.test_questions = [{"q": q["q"], "expected": q.get("expected", ""), "a": "", "score": None, "feedback": ""}
                                    for q in qs]
                s.test_mc_questions = [{"q": m["q"], "options": m["options"], "correct": m["correct"],
                                       "choice": None, "score": None, "feedback": ""} for m in mcqs]
                s.test_phase = "asking"
                _clear_test_widget_keys()
                try:
                    log(s.sid, s.mode, "qa_panel_test_start", {"n_short": len(qs), "n_mc": len(mcqs), "round": s.test_round})
                except Exception:
                    pass
                st.rerun()
            except Exception as e:
                # ошибка формирования — попытка НЕ засчитана: возвращаем всё как было (можно нажать снова)
                s.test_round = _prev_round
                s.test_questions = _prev_qs
                s.test_mc_questions = _prev_mcqs
                s.test_start_time = _prev_start
                s.test_phase = "idle"
                s._test_form_error = ("Не удалось сформировать вопросы теста (сеть/ключ/модель недоступны) - попытка не засчитана, "
                         "всё возвращено как было. Нажмите «Начать тест» снова. (" + repr(e)[:150] + ")")
                st.error(s._test_form_error)
                try:
                    log(s.sid, s.mode, "qa_panel_test_start_failed", {"err": repr(e)[:200]})
                except Exception:
                    pass
                st.rerun()
    elif s.test_phase == "asking":
        if not s.test_questions and not s.test_mc_questions:
            s.test_phase = "idle"
            st.rerun()

        # Таймер + прогресс
        total_q = len(s.test_questions) + len(s.test_mc_questions)
        answered = _test_answered_now(s)
        if s.test_start_time is not None:
            elapsed = max(0, time.time() - s.test_start_time)
            remain = max(0, 300 - elapsed)
            mins, secs = divmod(int(remain), 60)
            st.caption(f"Осталось: **{mins}:{secs:02d}** · отвечено {answered}/{total_q}")
            st.progress(min(answered / max(total_q, 1), 1.0), text=f"{answered}/{total_q} отвечено · {mins}:{secs:02d} осталось")
            if elapsed >= 300:
                st.warning("Время вышло — автопроверка с теми ответами, что успели.")
                timer_expired = True
        else:
            st.progress(min(answered / max(total_q, 1), 1.0), text=f"{answered}/{total_q} отвечено")

        # Автопереход к проверке по таймеру
        if timer_expired:
            s.test_phase = "grading"
            st.rerun()

        if s.test_questions:
            st.markdown("**Часть 1 · По вашей сессии (1–3 слова или число):**")
            for i, q in enumerate(s.test_questions):
                st.markdown(f"{i+1}. {q['q']}")
                q["a"] = st.text_input(f"Ваш ответ {i+1}", key=f"test_a_{i}_{s.test_round}", placeholder="1–3 слова или число…",
                                       label_visibility="collapsed", disabled=(s.test_phase != "asking"))

        if s.test_mc_questions:
            st.markdown("**Часть 2 · Теория (определения, алгоритмы):**")
            for i, mq in enumerate(s.test_mc_questions):
                st.markdown(f"{i+6}. {mq['q']}")
                mq["options"] = [_strip_opt(o) for o in mq["options"]]
                mq["choice"] = st.radio(f"Вариант {i+6}", options=mq["options"], key=f"test_mc_{i}_{s.test_round}",
                                        index=None, label_visibility="collapsed", disabled=(s.test_phase != "asking"))

        if s.test_phase == "asking" and st.button("Проверить ответы", key="test_grade", type="primary"):
            s.test_phase = "grading"
            st.rerun()

    elif s.test_phase == "grading":
        # Часть 1: LLM-оценка коротких ответов
        if s.test_questions:
            ctx = _qa_common(s)
            qa_pairs = "\n".join(
                f"{i+1}. Вопрос: {q['q']}\n   Ожидаемый ответ: {q.get('expected') or '(не задан)'}\n   Ответ пользователя: {q['a'] or '(пусто)'}"
                for i, q in enumerate(s.test_questions))
            prompt = (
                "Оцени каждый ответ от 0 до 5 баллов. Правила:\n"
                "- если ответ пользователя совпадает по смыслу с ожидаемым (1–3 слова/число, не дословно) — оценка 5, фидбек: «верно»\n"
                "- если частично — 2–3, фидбек: одно короткое предложение, что именно не так (НЕ называй правильный ответ)\n"
                "- если мимо или пусто — 0–1, фидбек: одно короткое предложение, что не так (НЕ называй правильный ответ)\n"
                "- фидбек всегда на русском, коротко, конкретно про этот ответ.\n\n"
                f"{qa_pairs}\n\n"
                "Формат: 1. Оценка: X/5. Фидбек: <текст>. 2. Оценка: X/5. Фидбек: <текст>. ..."
            )
            with st.spinner("ИИ проверяет короткие ответы…"):
                try:
                    ov = _qa_overrides(s)
                    res = qa.answer(prompt, ctx, backend=_qa_backend_choice(s),
                                    base=ov["base"], key=ov["key"], model=ov["model"], max_tokens=700, timeout=25.0)
                    grades = _parse_llm_grades(res.get("answer", ""), len(s.test_questions))
                except Exception:
                    grades = [(0, "Проверка недоступна — структурный шаблон.")] * len(s.test_questions)
            for i, (sc, fb) in enumerate(grades):
                s.test_questions[i]["score"] = sc
                s.test_questions[i]["feedback"] = fb

        # Часть 2: детерминированная проверка MCQ
        for i, mq in enumerate(s.test_mc_questions):
            if mq["choice"] is not None:
                chosen_idx = None
                for idx, opt in enumerate(mq["options"]):
                    if opt == mq["choice"]:
                        chosen_idx = idx
                        break
                if chosen_idx is not None and chosen_idx == mq["correct"]:
                    mq["score"] = 5
                    mq["feedback"] = "верно"
                else:
                    mq["score"] = 0
                    mq["feedback"] = "неверно — выбран не тот вариант"
            else:
                mq["score"] = 0
                mq["feedback"] = "ответ не выбран"

        # CSV результатов
        rows = []
        for q in s.test_questions:
            rows.append({"часть": "сессия", "вопрос": q["q"], "ваш_ответ": q["a"], "ожидаемый": q.get("expected", ""),
                         "балл": q["score"] or 0, "фидбек": _end_dot(q["feedback"])})
        for mq in s.test_mc_questions:
            rows.append({"часть": "теория", "вопрос": mq["q"], "ваш_ответ": mq["choice"] or "", "ожидаемый": "",
                         "балл": mq["score"] or 0, "фидбек": _end_dot(mq["feedback"])})
        import csv as _csv, io as _io
        buf = _io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=["часть", "вопрос", "ваш_ответ", "ожидаемый", "балл", "фидбек"])
        w.writeheader()
        w.writerows(rows)
        s.test_csv = buf.getvalue()

        # История
        total = sum(q["score"] or 0 for q in s.test_questions) + sum(mq["score"] or 0 for mq in s.test_mc_questions)
        max_score = 5 * (len(s.test_questions) + len(s.test_mc_questions))
        s.test_results.append({"ts": time.strftime("%H:%M:%S") + _tz_suffix(), "total": total, "max": max_score,
                               "detail": [{"q": q["q"], "sc": q["score"]} for q in s.test_questions] +
                                         [{"q": mq["q"], "sc": mq["score"]} for mq in s.test_mc_questions]})
        if len(s.test_results) > 5:
            s.test_results = s.test_results[-5:]

        s.test_phase = "done"
        try:
            log(s.sid, s.mode, "qa_panel_test_grade", {"scores": [r["балл"] for r in rows], "total": total})
        except Exception:
            pass
        st.rerun()

    elif s.test_phase == "done":
        st.markdown("**Результаты теста:**")
        total = 0
        max_score = 0

        if s.test_questions:
            st.markdown("**Часть 1 · По вашей сессии:**")
            for i, q in enumerate(s.test_questions):
                st.markdown(f"{i+1}. {q['q']}")
                st.caption(f"Ответ: _{q['a'] or '(пусто)'}_")
                sc = q["score"] or 0
                total += sc
                max_score += 5
                fb = q["feedback"] or f"Оценка {sc}/5."
                st.success(f"**{sc}/5** — {fb}")

        if s.test_mc_questions:
            st.markdown("**Часть 2 · Теория:**")
            for i, mq in enumerate(s.test_mc_questions):
                st.markdown(f"{i+6}. {mq['q']}")
                chosen = mq["choice"] or "—"
                st.caption(f"Выбрано: _{chosen}_")
                sc = mq["score"] or 0
                total += sc
                max_score += 5
                fb = mq["feedback"] or ""
                st.success(f"**{sc}/5** — {fb}")

        st.success(f"**Итог: {total}/{max_score}**")

        # CSV-скачивание
        if s.test_csv:
            st.download_button("Скачать результаты теста (CSV)", s.test_csv.encode("utf-8"),
                               file_name=f"{s.sid}_test_round{s.test_round}.csv", mime="text/csv", key="test_csv_dl")

        # История тестов
        if s.test_results:
            with st.expander("История тестов (последние 5)", expanded=False):
                for r in s.test_results:
                    st.caption(f"{r['ts']} — {r['total']}/{r['max']}")

        if st.button("Пройти тест заново (новые вопросы)", key="test_restart"):
            s.test_phase = "idle"
            s.test_questions = []
            s.test_mc_questions = []
            s.test_start_time = None
            s.test_csv = ""
            _clear_test_widget_keys()
            st.rerun()

    # Если тест идёт — чат недоступен (показываем заглушку в режиме «Чат»)
    if s.test_phase == "asking":
        st.info("Идёт тест — чат временно недоступен. Завершите тест (кнопка «Проверить» или таймер), чтобы вернуться в чат.")

def _qa_panel(s):
    """Правая панель: вопросно-ответная система с LLM. Два режима — чат по датасету и тест по работе.
    Во время теста (test_phase == "asking") чат недоступен — заглушка внутри _qa_chat_panel."""
    st.markdown("---")
    s.qa_panel_mode = st.selectbox("Режим", ["Чат по датасету", "Тест по работе"], key="qa_panel_mode_select")
    if s.qa_panel_mode == "Чат по датасету":
        _qa_chat_panel(s)
    else:
        _qa_test_panel(s)

def _about_panel():
    """Раздел «Об агенте»: открывается на начальной страничке. Простыми словами для не-программиста:
    зачем это всё, что тут делают, как пройти от начала до конца."""
    st.header("О помощнике")
    st.caption("Это учебный помощник по машинному обучению. Он ведёт вас по шагам от таблицы с данными "
               "до готового предсказания — и на каждом шаге простыми словами объясняет, что произошло и зачем.")

    st.markdown("### Зачем это всё")
    st.markdown(
        "У вас есть таблица с данными — например, список клиентов: возраст, стаж, сумма покупок, "
        "ушёл/остался. Вы хотите, чтобы компьютер **сам научился** по этим данным отвечать на вопрос: "
        "«уйдёт этот клиент или нет?» (или «какая будет цена?», или «на какие группы разделить людей?»).\n\n"
        "Машинное обучение — это когда компьютер не получает готовых правил «вручную», а сам находит "
        "закономерности в ваших данных. Помощник **проведёт вас за руку** по всему пути: "
        "посмотрит на данные → уберёт мусор → подберёт способ → обучит → проверит → выдаст результат. "
        "И после каждого шага коротко объяснит: что видно и что это значит дальше."
    )
    st.markdown(
        "- **После каждого шага** — короткий разбор «по горячим следам»: что видно в результате и что делать дальше.\n"
        "- **Готовый результат можно скачать**: предсказания (`predictions.csv`), отчёт (`.html`), журнал сессии.\n"
        "- **Вопросы по данным и шагам** — вкладка «Чат с ИИ»: с ключом GigaChat отвечает живая нейросеть, без ключа — структурный шаблон.\n"
        "- **Самопроверка** — вкладка «Тест»: 5 коротких вопросов по вашей работе + 5 по теории (открывается после 6 шагов).\n"
        "- **Подробно про каждый шаг** — вкладка «Теория»: идея, что происходит, на что смотреть, частые ошибки (открыта всегда)."
    )

    st.markdown("### Режим «Агент»")
    st.markdown(
        "В режиме **«Агент»** (слева, «Режим») помощник сам ведёт контур: загружены данные → сам проходит достижимые шаги "
        "(паспорт → EDA → предобработка → выбор моделей → обучение → сравнение), без кнопок. **Автопилот всегда включён**.\n\n"
        "- **Пояснение после каждого шага** — «что сделали и зачем», всегда видно; с ключом короче (LLM), без ключа — правила как в «Ученике».\n"
        "- **Решения — только в пределах открытых наборов**: цель, графики EDA, предобработка, "
        "фокус-метрика, сколько кандидатов, вердикт. Без ключа — детерминированно и быстро.\n"
        )

    st.markdown("### Что тут можно сделать")
    st.markdown(
        "- **Классификация** — предсказать **класс**: уйдёт клиент или нет, спам или не спам. "
        "Результат — «кто к какому классу относится».\n"
        "- **Регрессия** — предсказать **число**: цену, сумму, количество.\n"
        "- **Кластеризация** — **разбить на группы**, когда заранее неизвестно, какие они. "
        "Например: «на какие 3 сегмента похожи мои клиенты?»."
    )
    st.markdown(
        "Путь для всех трёх **один и тот же**: посмотреть данные → убрать мусор → выбрать способ → "
        "обучить → сравнить → взять лучшую → предсказать на новых данных. Меняются только модели и метрики."
    )

    st.markdown("### Инструкция")
    st.markdown(
        "- **Слева** выберите готовый пример или загрузите свой CSV/XLSX.\n"
        "- **Шаг 0** — выберите, **что предсказываем** (целевую колонку). Тип задачи определится сам.\n"
        "- **Шаги 1–2** — паспорт данных и осмотр: чего не хватает, что с чем связано, где «красные флаги».\n"
        "- **Шаг 3** — предобработка: превратить текст в числа, привести к одному масштабу, разбить на «обучение» и «проверку».\n"
        "- **Шаг 4** — какие модели подходят под вашу задачу (у каждой — почему именно она).\n"
        "- **Шаг 5** — обучение и оценка: насколько хорошо модель выучила.\n"
        "- **Шаг 6** — сравнение моделей и выбор лучшей.\n"
        "- **Шаг 7** — загрузите тестовый CSV (те же колонки, без цели) и скачайте `predictions.csv`."
    )
    st.markdown("### Инструкция: вкладки")
    st.markdown(
        "Вверху страницы — вкладки. Вот что в какой делать:"
    )
    st.markdown(
        "- **«Чат с ИИ»** — спрашивайте что угодно про ваши данные и шаги: «почему тут пропуски?», "
        "«что значит f1?», «что смотреть на шаге 5?». С ключом GigaChat ответит живая нейросеть, "
        "без ключа — структурный шаблон с подсказками по вашему контуру.\n"
        "- **«Тест»** — самопроверка: 5 коротких вопросов по вашей работе (1–3 слова или число) "
        "и 5 по теории. Открывается после 6 пройденных шагов, таймер 5 минут. Можно пройти заново — вопросы будут новые.\n"
        "- **«Теория»** — подробно про каждый шаг: идея, что происходит, как это работает «на пальцах», "
        "на что смотреть и где обычно ошибаются. Читать можно в любой момент — до, во время и после прохождения. "
        "Там же — шпаргалка по метрикам (accuracy, precision, recall, f1, R2, MAE, silhouette)."
    )
    st.info("Дальше — вкладка «Работа с данными»: выберите источник слева.")
    st.caption("Разработчик: Горбачева Зоя Евгеньевна, старший преподаватель кафедры информатики "
               "Алтайского государственного университета.")


def _theory_charts():
    """Маленькие сюжетные графики для раздела «Теория» (внутрь текста). Возвращает dict figure-ок.
    Каждый график строится в своём try: если один не построился (нет plotly/numpy/старая версия) —
    он просто не рисуется, остальные показываются, раздел не падает."""
    def _make(fn):
        try:
            return fn()
        except Exception:
            return None
    out = {}
    try:
        import numpy as _np
        import plotly.express as _px
    except Exception:
        return None

    # Шаг 0 — дисбаланс цели и «всегда Нет» (baseline)
    out["imb"] = _make(lambda: _px.bar(
        x=["Остался (Нет)", "Ушёл (Да)"],
        y=[2190, 810],
        title="Шаг 0 · дисбаланс цели (~2.7:1)",
        color=["Остался (Нет)", "Ушёл (Да)"],
        color_discrete_sequence=["#9aa7b8", "#d9534f"],
    ))
    if out.get("imb"):
        out["imb"].update_layout(margin=dict(l=10, r=10, t=32, b=10), showlegend=False)

    # Шаг 0 — «всегда Нет» даёт 73% accuracy, но recall=0
    out["baseline"] = _make(lambda: _px.bar(
        x=["«всегда Нет» (baseline)", "модель с recall>0"],
        y=[73, 0],
        title="Шаг 0 · accuracy «всегда Нет» vs пойманные ушедшие",
        color_discrete_sequence=["#d9534f"],
    ))
    if out.get("baseline"):
        out["baseline"].update_layout(margin=dict(l=10, r=10, t=36, b=10), yaxis=dict(range=[0, 100]), showlegend=False)

    # Шаг 2 — корреляции: пример heatmap (числовые признаки × цель)
    _corr = _np.array([[1.00, 0.12, -0.41, 0.62],
                       [0.12, 1.00, 0.05, -0.08],
                       [-0.41, 0.05, 1.00, -0.53],
                       [0.62, -0.08, -0.53, 1.00]])
    out["corr"] = _make(lambda: _px.imshow(_corr, x=["возраст", "тенure", "сумма", "отток (цель)"],
                             y=["возраст", "тенure", "сумма", "отток (цель)"],
                             text_auto=True, aspect="auto",
                             title="Шаг 2 · корреляции с целью (|r| — сила связи)",
                             color_continuous_scale=["#4a7bb7", "#ffffff", "#d9534f"]))
    if out.get("corr"):
        out["corr"].update_layout(margin=dict(l=10, r=10, t=36, b=10))

    # Шаг 3 — масштабирование: до/после StandardScaler
    out["scale"] = _make(lambda: _px.bar(
        x=["до: среднее", "до: SD", "после: среднее", "после: SD"],
        y=[58.3, 22.1, 0.0, 1.0],
        title="Шаг 3 · StandardScaler: среднее → 0, SD → 1",
        color_discrete_sequence=["#4a7bb7"],
    ))
    if out.get("scale"):
        out["scale"].update_layout(margin=dict(l=10, r=10, t=36, b=10), yaxis=dict(range=[0, 60]), showlegend=False)

    # Шаг 4 — семейства моделей по типу задачи
    out["fam"] = _make(lambda: _px.bar(
        x=["классификация", "регрессия", "кластеризация"],
        y=[3, 3, 2],
        title="Шаг 4 · сколько кандидатов в списке по типу задачи",
        color_discrete_sequence=["#2e8b57"],
    ))
    if out.get("fam"):
        out["fam"].update_layout(margin=dict(l=10, r=10, t=36, b=10), showlegend=False)

    # Шаг 5 — confusion matrix (главное на шаге 5)
    _cm = _np.array([[218, 22], [31, 149]])
    out["cm"] = _make(lambda: _px.imshow(_cm, x=["Нет", "Да"], y=["Нет", "Да"], text_auto=True, aspect="auto",
                           title="Шаг 5 · confusion matrix (тест)",
                           color_continuous_scale=["#f2f2f2", "#d9534f"]))
    if out.get("cm"):
        out["cm"].update_layout(margin=dict(l=10, r=10, t=36, b=10))

    # Шаг 5 — precision/recall trade-off (порог двигает FN/FP в противофазе)
    out["pr"] = _make(lambda: _px.line(
        x=[0.2, 0.4, 0.5, 0.6, 0.8],
        y=[0.92, 0.84, 0.79, 0.70, 0.48],
        title="Шаг 5 · поднял порог → FP ↓, но FN ↑ (trade-off)",
        labels={"x": "порог", "y": "recall (пойманные ушедшие)"},
    ))
    if out.get("pr"):
        out["pr"].update_layout(margin=dict(l=10, r=10, t=36, b=10))

    # Шаг 6 — отрыв лучшей модели от второй (f1)
    out["cmp"] = _make(lambda: _px.bar(
        x=["LogReg", "RandomForest", "лучшая (RF)"],
        y=[0.71, 0.83, 0.83],
        title="Шаг 6 · f1 на одном тесте: отрыв ≈0.12 — уже сигнал",
        color_discrete_sequence=["#4a7bb7"],
    ))
    if out.get("cmp"):
        out["cmp"].update_layout(margin=dict(l=10, r=10, t=36, b=10), yaxis=dict(range=[0, 1.0]), showlegend=False)

    # Шаг 6 — переобучение: трейн vs тест
    out["overfit"] = _make(lambda: _px.bar(
        x=["f1 на трейне", "f1 на тесте"],
        y=[0.99, 0.62],
        title="Шаг 6 · разрыв трейн/тест = переобучение",
        color_discrete_sequence=["#d9534f"],
    ))
    if out.get("overfit"):
        out["overfit"].update_layout(margin=dict(l=10, r=10, t=36, b=10), yaxis=dict(range=[0, 1.05]), showlegend=False)

    # Шаг 7 — предсказание: вероятность «ушёл» (proba важнее class)
    def _proba_fig():
        _x = _np.concatenate([_np.random.beta(2, 5, 2190), _np.random.beta(5, 2, 810)])
        return _px.histogram(x=_x, title="Шаг 7 · распределение proba «ушёл» (порог 0.5 → class)")
    out["proba"] = _make(_proba_fig)
    if out.get("proba"):
        out["proba"].update_layout(margin=dict(l=10, r=10, t=36, b=10), showlegend=False)

    return out


def _theory_panel():
    """Раздел «Теория»: подробно по каждому шагу контура — идея, что происходит, интуиция,
    на что обращать внимание, частые ошибки. Плюс графики прямо в тексте (не «скучно»)."""
    st.header("Теория по шагам")
    st.caption("Одна схема для всех типов задач (классификация / регрессия / кластеризация): "
               "профиль → EDA → предобработка → выбор моделей → обучение и оценка → сравнение → предсказание. "
               "Различаются только модели и метрики. У каждого шага ниже — идея, что тут происходит, "
               "как это работает «на пальцах», куда смотреть и где обычно ошибаются.")
    _ch = _theory_charts()

    st.markdown("### Шаг 0 · Целевая переменная и тип задачи")
    st.markdown("**Идея.** Первый вопрос любой задачи — «что предсказываем» и «какой это тип». От ответа зависит всё дальше: семейство моделей, метрика, даже то, нужна ли вообще цель.")
    st.markdown("**Что происходит.** Выбираем колонку-цель; по ней детерминированно определяется тип задачи:")
    st.markdown("- **Классификация** — цель категориальная/бинарная («ушёл/остался», «спам/не спам»). Предсказываем, к какому классу объект.")
    st.markdown("- **Регрессия** — цель числовая и у неё больше 15 уникальных значений (цена жилья, сумма). Предсказываем число.")
    st.markdown("- **Кластеризация** — цели нет вовсе. Никто не говорит «как правильно»; сами разбиваем объекты на похожие группы (сегменты клиентов). Групп не знаем заранее.")
    st.markdown("**Интуиция про дисбаланс.** Если «да» в цели всего ~27%, то тупое правило «всегда отвечай Нет» уже даёт ~73% accuracy — и при этом не находит ни одного ушедшего клиента. Поэтому при дисбалансе главная метрика не accuracy, а f1/recall для положительного класса. Модель «всегда Нет» — это baseline, с которым сравниваем, а не результат.")
    if _ch and _ch.get("imb"):
        st.plotly_chart(_ch["imb"], use_container_width=True)
        st.caption("«Всегда Нет» даёт 2190/3000 ≈ 73% accuracy и ловит 0 ушедших (recall=0). "
                   "Дисбаланс и есть причина, почему при дисбалансе главная f1/recall класса «ушёл», а не accuracy.")
    if _ch and _ch.get("baseline"):
        st.plotly_chart(_ch["baseline"], use_container_width=True)
        st.caption("Высокая accuracy у baseline — не работа модели: пойманных ушедших ноль.")
    st.markdown("**На что смотреть.** Долю классов в цели; есть ли вообще осмысленный «положительный» класс; не выбрали ли целью колонку, которая почти однозначно её выдаёт (утечка: id заказа внутри цены, признак, заполняемый после события, счётчик, который является следствием ответа). Утечку убрать до шага 1.")
    st.markdown("**Частая ошибка.** Выбрать целью «удобный» признак, посчитанный из будущего («число покупок за следующий месяц», «сумма возвратов» после факта оттока). Модель выучит не закономерность, а само следствие — на новых данных «точность» испарится.")

    st.markdown("### Шаг 1 · Профилирование: паспорт и стоп-сигналы")
    st.markdown("**Идея.** Прежде чем что-то строить, понять, с чем работаем: сколько данных, какого типа, чего не хватает и есть ли «стоп-сигналы», с которыми идти дальше бессмысленно. Это дешёвый шаг, который экономит часы на шагах 5-6.")
    st.markdown("**Что происходит.** Паспорт: строки × колонки, сколько числовых/категориальных, % пропусков по таблице, дисбаланс цели. Плюс стоп-сигналы:")
    st.markdown("- **Утечка цели** — признак, который «сливает» ответ (почти идеальная связь с целью). Модель на нём будет идеальной на бумаге и бесполезной на новых данных — это худший вид ошибки, он не виден в метрике.")
    st.markdown("- **Сильный дисбаланс** — один класс подавляет другой: accuracy обманывает, нужна поправка (class_weight='balanced', другая метрика).")
    st.markdown("- **Слишком мало данных** — на паре сотен строк «обучение» в основном шумит; выводы о «лучшей модели» ненадёжны.")
    st.markdown("**На что смотреть.** Где именно пропуски — в ключевой колонке или в мусорной (пропуск в «тенуре» у новых клиентов — ожидаемо, в «сумме контракта» — тревожно). Доля пропусков: >30-40% в важной колонке — сигнал, а не «само заполнится». Не является ли колонка почти id (уникальных значений ≈ число строк) — такой «почти id» уйдёт на шаге 3 как шум, но лучше знать о нём сразу.")
    st.markdown("**Частая ошибка.** Прокликать «всё ок» и пойти дальше, не заметив утечку. Она аукнется не «ошибкой», а «слишком хорошей» моделью на шаге 5 — и это коварнее: ошибка не ругается, а хвалит.")

    st.markdown("### Шаг 2 · EDA: распределение, корреляции, матрица связи")
    st.markdown("**Идея.** Посмотреть на данные глазами до формул: как ведёт себя цель, что с чем связано, где выбросы и потенциальная утечка. EDA отвечает не «какая модель лучше», а «что тут вообще происходит и что с данными сделать».")
    st.markdown("**Что происходит.**")
    st.markdown("- **Распределение цели** — сразу виден дисбаланс классов (почему f1, а не accuracy) и скошенность: у регрессии длинный хвост → MAE устойчивее к выбросам, чем MSE-подобные метрики.")
    st.markdown("- **Корреляции (числовые, |r|)** — самые сильные связи признаков с целью (кандидаты в главные предикторы — смотри их потом в feature importance на шаге 5-6) и признаков между собой. Два признака с |r|≈1 (коллинеарность) — у линейных моделей вес «размазывается» между ними и становится нестабильным.")
    st.markdown("- **Матрица связи (V / η для категорий)** — ради неё EDA и не сводится к одной heatmap по числам. Корреляция Пирсона видит только линейные связи чисел. Матрица связи ловит ещё и категориальные зависимости (пол / регион / тариф → отток), которые числовая корреляция просто не видит. Категорий больше 15 — id-шум отбрасывается до матрицы.")
    if _ch and _ch.get("corr"):
        st.plotly_chart(_ch["corr"], use_container_width=True)
        st.caption("Пример: у «суммы» с целью |r|=0.62 — сильный предиктор (смотри его потом в feature importance, шаг 5-6). "
                   "Два признака с |r|≈1 между собой — коллинеарность: у линейных моделей вес «размазывается» и нестабилен.")
    st.markdown("- **Гистограмма / scatter / box по выбору** — выбросы (box), монотонность, разделение классов по одному признаку (scatter/box с цветом по цели — если классы почти не пересекаются, признак сильный).")
    st.markdown("**На что смотреть.** Признак, по которому классы почти не пересекаются (сильный предиктор — проверьте потом в «почему лучшая»); выбросы, которые утянут регрессию (MAE vs R2 подскажут); сильная корреляция двух признаков между собой (коллинеарность — повод не тащить оба в линейную модель); «подозрительно идеальная» связь признака с целью (это утечка, вернулась с шага 1).")
    st.markdown("**Частая ошибка.** Искать «одну цифру-ответ». EDA не даёт ответа — он даёт вопросы: что выкинуть, что преобразовать, где дисбаланс, что масштабировать. Пропустить его «ради скорости» — значит решать проблемы на шаге 5, где они дороже.")

    st.markdown("### Шаг 3 · Предобработка")
    st.markdown("**Идея.** Привести разнородные данные к виду, который модели вообще способны переварить: категории → числа, разные масштабы → общий масштаб, и честно разделить на обучение/тест, чтобы не подсмотреть ответ.")
    st.markdown("**Что происходит.**")
    st.markdown("- **OneHot-кодирование** категорий ≤15 (drop_first — чтобы не плодить линейно-зависимую колонку: если категорий 3, хватит 2 дамми). Категории >15 значений отбрасываются как «почти id» — они не обобщаются, только шумят и раздувают фичи.")
    st.markdown("- **StandardScaler** на числовые: каждая фича → среднее 0, SD 1. Масштаб критичен для Ridge/Lasso (штраф по величине коэффициента — без масштаба «большие» коэффициенты просто от масштаба, а не от важности), для KMeans (расстояния в исходных единицах) и для сопоставимости коэффициентов. Деревья (RF/HGBR) к масштабу равнодушны — им не мешает и не помогает, потому единое правило не ломает их.")
    if _ch and _ch.get("scale"):
        st.plotly_chart(_ch["scale"], use_container_width=True)
        st.caption("До: среднее 58.3, SD 22.1. После: среднее 0, SD 1. Сам вид данных не меняется — меняется только единица измерения; "
                   "для Ridge/Lasso/KMeans это принципиально, для деревьев — без разницы.")
    st.markdown("- **Разбиение 70/30, stratify, seed=42.** Порядок принципиален: сначала делим, потом масштабируем — статистика (среднее/SD) считается по трейну и применяется к тесту. Если сначала масштабировать весь датасет — мы «подсмотрели» среднее теста, т.е. утечка. Stratify сохраняет долю классов в тесте равной трейну (при дисбалансе иначе в тесте может почти не оказаться положительного класса). seed=42 → тот же CSV даёт тот же результат: воспроизводимость.")
    st.markdown("**На что смотреть.** Сколько фич стало после кодирования (num + дамми): с 14 до 200 на 3000 строк — ждите переобучения. Какие колонки отброшены (>15 категорий — ожидаемо; но если отброшена важная колонка с 16 категориями — это сигнал, а не шум). Были ли предупреждения. Не «восстановилась» ли утечка, которую убрали на шаге 1 (её колонка не должна попасть в фичи).")
    st.markdown("**Частые ошибки.** Масштабировать весь датасет до разбиения (утечка статистикой теста — самая частая и самая невидимая); кодировать категории>15 «чтобы не терять данные» (получите шум и переобучение на id); забыть drop_first и получить линейную зависимость между дамми-одной категории (сумма строки дамми = 1 → вырожденная матрица); не stratify при дисбалансе.")

    st.markdown("### Шаг 4 · Выбор моделей под тип задачи")
    st.markdown("**Идея.** Не «лучшая модель вообще», а список кандидатов, осмысленных именно для этого типа задачи и этих данных. Сначала обоснованный выбор, потом обучение. Это защищает от бессмысленной метрики.")
    st.markdown("**Что происходит.** Семейство жёстко по типу задачи: классификацию учат только классификаторы, регрессию — только регрессоры, кластеризацию — только кластеризаторы. Чужое семейство не «пробуется на удачу», а пропускается с пометкой в журнал (не обучается) — иначе получили бы метрику, которую не с чем сравнить: accuracy у регрессора или R2 у классификатора не имеют смысла.")
    st.markdown("**«Почему» у каждого кандидата — правило, а не вкус:**")
    st.markdown("- дисбаланс классов >1.5:1 → логистическая регрессия и RandomForest с `class_weight='balanced'` — цена ошибки двух классов выравнивается, иначе модель «ленится» и угадывает мажоритарный класс;")
    st.markdown("- мало фич (после шага 3 их немного) → в списке и линейные (LogReg/Ridge) как быстрый понятный baseline, с которым сравниваем деревья;")
    st.markdown("- кластеризация → авто-k по silhouette в диапазоне 2..6, потом сравнение KMeans/GMM (разные формы кластеров — сферические vs вытянутые/разной дисперсии);")
    st.markdown("- у каждого кандидата в UI написано «почему именно он» — это проверяемое обоснование, а не «так принято». Это и есть ответ на «а почему не X?» из журнала.")
    if _ch and _ch.get("fam"):
        st.plotly_chart(_ch["fam"], use_container_width=True)
        st.caption("Список кандидатов детерминированный: классификация — 3, регрессия — 3, кластеризация — 2. "
                   "Чужое семейство не «пробуется на удачу», а пропускается с пометкой в журнал — иначе была бы метрика, с которой нечего сравнивать.")
    st.markdown("**На что смотреть.** Соответствует ли список типу задачи; есть ли «почему» у каждого; не пропущена ли модель, которую «должны были взять» — если да, правило отбора сработало (дисбаланс/семейство), читай «почему» в журнале, а не «добавляй руками».")
    st.markdown("**Частая ошибка.** Вручную «добавить вот эту модель» поверх списка. Список детерминированный и обоснованный; ручное добавление ломает воспроизводимость шага 6 («почему именно эта стала лучшей?» — а она не из списка).")

    st.markdown("### Шаг 5 · Обучение и оценка")
    st.markdown("**Идея.** Обучить кандидатов на трейне и честно оценить на отложенном тесте. Оценка — не «цифра для галочки», а ответ «насколько модель реально работает и на чём именно ошибается».")
    st.markdown("**Метрики — по типу задачи, и это принципиально (у каждого типа своя «главная»):**")
    st.markdown("- **классификация**: accuracy/precision/recall/f1 + confusion matrix. При дисбалансе главная f1 (гармоническое среднее precision и recall) для положительного класса; accuracy — ловушка (см. шаг 0).")
    st.markdown("- **регрессия**: R2 — доля объяснённой дисперсии (1 — идеально; 0 — «не лучше среднего по трейну»; <0 — хуже среднего, бывает на тесте при переобучении); MAE — средняя |ошибка| в единицах цели («на сколько в среднем промахиваемся в деньгах»).")
    st.markdown("- **кластеризация**: silhouette от −1 до 1 — насколько каждый объект ближе к своему кластеру, чем к чужим. Цели нет → точности нет; silhouette и есть честная мера «получились ли вообще группы». 0.5+ — хорошо; ~0 — «всё в одной куче»; <0 — объекты попали не в свой кластер.")
    st.markdown("**Как читать confusion matrix (главное на этом шаге).** Строка = факт, столбец = предсказание. (Нет,Да)=FN — ушедших назвали «остался» (пропустили отток); (Да,Нет)=FP — «остался» назвали «ушёл» (ложная тревога). Это не две независимые ошибки, а одна с trade-off: поднял порог → FP падает, FN растёт. Что дороже — зависит от задачи: в оттоке FN дороже (не удержали клиента, молча), в спаме FP дороже (положили важное письмо в спам). Поэтому «лучшая метрика» одна не бывает — f1 усредняет, но решение «какой порог» остаётся за задачей.")
    if _ch and _ch.get("cm"):
        st.plotly_chart(_ch["cm"], use_container_width=True)
        st.caption("Строка = факт, столбец = предсказание. (Нет,Да)=22 — ушедших назвали «остался» (FN, отток пропустили). "
                   "(Да,Нет)=31 — «остался» назвали «ушёл» (FP, ложная тревога). Выбор порога двигает 22 и 31 в противофазе: ↓FP → ↑FN.")
    if _ch and _ch.get("pr"):
        st.plotly_chart(_ch["pr"], use_container_width=True)
        st.caption("Один и тот же классификатор, разный порог. Поднял порог — ложных тревог меньше, но и пойманных ушедших меньше. "
                   "Что дороже (FN или FP) — решает задача, а не метрика.")
    st.markdown("**На что смотреть.** Значение главной метрики задачи; в confusion matrix — какая из двух «плохих» клеток больше и соответствует ли это цене ошибки задачи; не «слишком ли красиво» (0.99 на шаге 5 при шаге 1 без стоп-сигналов — почти наверняка утечка, вернулась через фичу); сравнить с baseline «всегда средний класс» (~73% при дисбалансе 3:1): если модель не бьёт baseline — она не «хорошо», а «не нужна».")
    st.markdown("**Частые ошибки.** Радоваться accuracy 0.93 при дисбалансе 3:1 (это «всегда Нет», а не модель); смотреть только итоговую цифру и не открыть confusion matrix — там весь смысл шага 5; не сравнить с baseline — тогда «модель» вообще неотличима от правила «всегда мажоритарный».")

    st.markdown("### Шаг 6 · Сравнение и лучшая модель")
    st.markdown("**Идея.** Одна модель — не выбор. Сравниваем кандидатов по главной метрике на одном и том же тесте и берём лучшую — с обоснованием, а не «которая больше понравилась». Сравнение честно только при общем тесте и общем seed.")
    st.markdown("**Что происходит.** Таблица метрик всех моделей, лучшая по главной метрике (f1 / R2 / silhouette), пометка «почему она лучшая». Порядок кандидатов фиксирован — на том же CSV выбор воспроизводим: при равенстве метрики выигрывает более простая/более ранняя по фиксированному порядку, а не «случайная победа». Поэтому «лучшая» — свойство (данные, тип задачи, фиксированный список), а не жеребьёвка.")
    st.markdown("**На что смотреть.** Отрыв лучшей от второй: 0.02 по f1 на 3000 строк — скорее шум, чем победа (разница в пределах разброса), 0.1+ — уже сигнал. Не переобучилась ли: если на трейне f1=0.99, а на тесте 0.62 — модель выучила трейн, а не закономерность (если видно обе — смотрите разрыв; если в UI только тест — то сам тестовый 0.62 при хорошем шаге 2 и 3 уже подозрение). Совпадает ли «лучшая по метрике» с «лучшей по смыслу»: у RF f1 выше, но у LogReg коэффициенты интерпретируемы — для отчёта/объяснения иногда берут понятную, проиграв 0.01 осознанно.")
    if _ch and _ch.get("cmp"):
        st.plotly_chart(_ch["cmp"], use_container_width=True)
        st.caption("Отрыв лучшей ≈0.12 от второй — уже «сигнал», а не шум (0.02 на 3000 строк — скорее шум). "
                   "Сравнение честно только при общем тесте и общем seed.")
    if _ch and _ch.get("overfit"):
        st.plotly_chart(_ch["overfit"], use_container_width=True)
        st.caption("Разрыв трейн/тест (0.99 → 0.62) = переобучение: модель выучила трейн, а не закономерность. "
                   "На новых данных «точность» испаряется.")
    st.markdown("**Частые ошибки.** Сравнивать метрики разных типов между собой (R2 против f1 — бессмысленно, у каждого типа своя главная); выбирать «по цифре» без взгляда на «почему» и без проверки воспроизводимости (другой seed — тот же результат? если нет — «победа» была шумом); не заметить, что вторая модель в пределах шума — тогда «лучшая» не одна, и честный вывод «модели сравнимы», а не «RF лучше».")

    st.markdown("### Шаг 7 · Предсказание на новых данных")
    st.markdown("**Идея.** Модель обучена и выбрана — применяем её к действительно новым данным, которых не было в обучении. Это и есть конечная цель всего контура: не метрика на тесте, а предсказание на том, чего модель не видела.")
    st.markdown("**Что происходит.** Лучшая модель применяется к тестовому CSV из сайдбара (те же фичи, без колонки цели). Результат — таблица предсказаний. Важно: это применение, а не обучение — никаких «посмотреть на тест» до шага 7 не было (масштаб шага 3 считался по трейну).")
    st.markdown("**Формат результата — только по типу задачи:**")
    st.markdown("- **классификация** — `id` + `proba` (вероятность «ушёл») + `class` (порог 0.5 по умолчанию). proba важнее class: по ней видна уверенность, порог можно двигать под цену ошибки (см. шаг 5: дороже FN → порог ниже, ловим больше ушедших ценой ложных тревог).")
    if _ch and _ch.get("proba"):
        st.plotly_chart(_ch["proba"], use_container_width=True)
        st.caption("Распределение proba «ушёл»: видно, где модель «не уверена» (середина) и где уверена (края). "
                   "Порог 0.5 (вертикаль) режет это распределение на class — сдвинуть порог = сдвинуть вертикаль, "
                   "trade-off FN/FP с шага 5.")
    st.markdown("- **регрессия** — `value` (предсказанное число, не класс и не вероятность).")
    st.markdown("- **кластеризация** — `cluster` (номер группы, без меток и без proba — меток у нас нет по определению, «номер сегмента» и есть ответ).")
    st.markdown("**На что смотреть.** Колонки теста совпадают с фичами обучения (те же имена, те же категории — иначе OneHot «не узнал» категорию, колонка пропала и предсказание тихо исказилось). Цель в тест не подавать: в реальности её нет до применения, а если подать — это утечка и «точность» станет подгонкой, а не предсказанием. Скачать `predictions.csv`; собрать отчёт `.html` и журнал сессии (только агрегаты, без строк данных).")
    st.markdown("**Частая ошибка.** Подать на шаг 7 датасет с колонкой «цель» и порадоваться «точности» — на применении цели нет, так что это не предсказание, а подгонка. Или подать тест с другой кодировкой/другим набором категорий, чем в трейне (состав теста собирается фичами шага 3 — расхождение имён → ошибка или тихая потеря колонки).")

    st.markdown("### Разбор «по горячим следам» и проверка")
    st.markdown("**Разбор после каждого шага.** Не «перескажи теорию», а короткий вопрос **по факту артефакта на экране**: что именно видно в паспорте/корреляциях/метриках — и что это значит для следующего шага. Ответ пишется на странице. При ключе GigaChat нейронка ставит «верно/не совсем» (по факту, а не по пересказу) и даёт эталонный ответ; без ключа остаётся ваш записанный текст — это штатный режим, а не «сломалось». Запись разбора физически открывает следующий шаг: кнопки следующих шагов не появляются, пока разбор текущего не записан. Это защита от «прокликать, не поняв» — контур нельзя пройти, не ответив на каждый шаг.")
    st.markdown("**Вкладка «Чат с ИИ».** Многоходовый диалог по данным и шагам; LLM видит только агрегаты (имена колонок, типы, числа метрик, «почему» лучшей), строки данных не покидают контур. Без ключа — структурный шаблон-ответ, не «молчание» и не обрыв.")
    st.markdown("**Вкладка «Тест».** 5 коротких вопросов по вашей сессии (1-3 слова/число) + 5 теоретических MCQ (определения, алгоритмы, метрики), таймер 5 минут, варианты перемешаны, каждый раунд новые вопросы, CSV-результат и блок в блокнот. Открывается только после 6 шагов в «Работе с данными» — иначе вопрос «по вашей сессии» не имеет фактов, на которых его задать.")

    st.markdown("### Шпаргалка: метрика → когда → что значит")
    st.markdown("- **f1** — классификация с дисбалансом: гармоническое среднее precision и recall, 0..1. «Насколько хорошо находим положительный класс, не впадая в ложные тревоги». Не «точность про всё».")
    st.markdown("- **precision** — из предсказанных «ушёл» сколько реально ушло. Дорого платить за FP (ложные тревоги) → смотрим precision. Хорош при «дорогом ложном срабатывании».")
    st.markdown("- **recall** — из реально ушедших сколько мы поймали. Дорого платить за FN (пропустить отток) → смотрим recall. Хорош при «дорогом пропуске».")
    st.markdown("- **R2** — регрессия: доля дисперсии цели, объяснённая моделью, относительно «всегда среднее по трейну». 1 — идеально; 0 — не лучше среднего; <0 на тесте — хуже среднего, обычно переобучение (модель выучила шум трейна).")
    st.markdown("- **MAE** — регрессия: средняя |ошибка| в единицах цели. «На сколько в среднем промахиваемся в деньгах/цене». Понятнее бизнесу, чем R2; не штрафует выбросы так жёстко, как MSE (поэтому при длинном хвосте MAE честнее).")
    st.markdown("- **silhouette** — кластеризация: (средняя дальность до чужих − средняя дальность до своих) / max из них. −1..1. 0.5+ — группы получились; ~0 — «одна куча»; <0 — объекты ближе к чужому кластеру, чем к своему (разбиение плохо). Нет цели → это единственная честная мера, сравнивать модели можно только по ней.")
    st.markdown("- **accuracy** — только при почти сбалансированных классах. При дисбалансе вводит в заблуждение: «всегда Нет» даёт долю мажоритарного класса, не «работу модели».")


def _test_summary_str(s) -> str:
    """Краткая сводка результатов теста для ячейки блокнота (агрегаты, без текстов вопросов/ответов)."""
    if getattr(s, "test_phase", "idle") != "done" or not getattr(s, "test_results", None):
        return ""
    last = s.test_results[-1]
    tq = getattr(s, "test_questions", None) or []
    mcq = getattr(s, "test_mc_questions", None) or []
    tr = getattr(s, "test_round", 0)
    return (f"Тест (раунд {tr}, {last['ts']}): итог {last['total']}/{last['max']} "
            f"({len(tq)} коротких + {len(mcq)} MCQ).")

def main():
    """Точка входа Streamlit-приложения: сайдбар «только необходимое» (источник/цель/код варианта,
    один вопрос ИИ-помощнику с ключом на странице), шаги 0-9 контура (профиль, EDA, тип задачи и
    выбор моделей, обучение и оценка f1/r2/silhouette с confusion matrix, сравнение, предсказание
    на новых данных, журнал и экспорт ноутбука — в файл идут только агрегаты, без строк датасета),
    живой ответчик GigaChat (ключ из формы на странице, не логируется) с офлайн-фолбэком."""
    st.set_page_config(page_title="ИИ-помощник «Машинное обучение»", page_icon="🤖", layout="wide",
                       menu_items={"Get Help": "https://github.com/zoyagorbacheva/ai-agent-ml-study",
                                   "Report a bug": "https://github.com/zoyagorbacheva/ai-agent-ml-study/issues",
                                   "About": "ИИ-помощник «Машинное обучение» — учебный контур ML (отток / цены жилья / сегменты, свой датасет). GigaChat-ключ вводится на странице, env/secrets/opencode не используются."})
    # Ключ берётся только из формы (session_state). st.secrets не используется при деплое.
    init_state()
    sidebar()
    s = st.session_state
    st.header("ИИ-помощник «Машинное обучение»" if s.df is None else _scenario_title())

    tab_about, tab_flow, tab_chat, tab_test, tab_theory = st.tabs(["О помощнике", "Работа с данными", "Чат с ИИ", "Тест", "Теория"])
    with tab_about:
        _about_panel()
    with tab_chat:
        _qa_chat_panel(s)
    with tab_test:
        _qa_test_panel(s)
    with tab_theory:
        _theory_panel()
    with tab_flow:

        if s.df is None:
            st.info("Выберите источник слева: готовые примеры (демо) или «Свой датасет» вверху сайдбара (файл подхватится сам).")
            st.stop()

        target = None if s.target == "— нет цели —" else s.target

        # 0. Цель и задача — выбор цели удобно: здесь, в основном окне, сразу после загрузки.
        if s.df is not None:
            # Агент (auto) САМ выбирает целевую колонку (один раз, из открытого набора df.columns);
            # дропдаун остаётся — пользователь может переопределить. Без ключа — детерминированное правило.
            if s.agent_mode and not s.get("_agent_target_decided"):
                s.target = _agent_pick_target(s)
                s._agent_target_decided = True
                st.caption(f"Агент выбрал цель: «{s.target}» (из открытого набора колонок; dropdown выше — переопределить).")
            t_opts = ["— нет цели —"] + sorted(c for c in s.df.columns)
            t_default = s.target if s.target in t_opts else ("Churn" if "Churn" in s.df.columns else t_opts[0])
            with st.expander("Шаг 0 · Целевая переменная и тип задачи", expanded=True):
                st.selectbox("Целевая переменная (шаг 0 — тип задачи определится по ней)",
                             options=t_opts, key="target", index=t_opts.index(t_default) if t_default in t_opts else 0,
                             on_change=_clear_downstream)
                try:
                    cur = None if st.session_state.target == "— нет цели —" else st.session_state.target
                    tsk, why = detect_task(s.df, cur)
                    if cur and cur in s.df.columns:
                        st.caption(f"Задача: **{tsk}**{(' — ' + why) if why else ''}. "
                                   f"Дисбаланс {imbalance_ratio(s.df[cur].dropna()):.1f}:1")
                    else:
                        st.caption("Нет цели → кластеризация (сравнение по silhouette, шаг 6).")
                except Exception:
                    st.caption("Задача определится на шаге 1/3 по выбранной цели.")

        # 0. Просмотр данных (просто посмотреть: первые строки, типы, пропуски) ---------
        if s.df is not None:
            with st.expander("Данные: первые строки · типы · пропуски", expanded=True):
                st.dataframe(s.df.head(12), use_container_width=True)
                dtype_rows = [{"колонка": c, "тип": str(s.df[c].dtype),
                               "уникальных": int(s.df[c].nunique(dropna=True)),
                               "пропусков": int(s.df[c].isna().sum())} for c in s.df.columns]
                st.dataframe(pd.DataFrame(dtype_rows), use_container_width=True)

        # --- Агентный режим (auto): LLM решает следующий шаг в пределах открытого набора AGENT_STEPS и ВЫПОЛНЯЕТ его ---
        if s.agent_mode:
            # Автопилот: при каждом рендере баннера агент сам продвигает контур на достижимые шаги
            # (LLM-выбор «что дальше» из AGENT_STEPS; фолбэк линейный среди готовых; разборы не требуются).
            if s.get("agent_autopilot"):
                ran = _agent_autopilot(s)
                for key, ok, brief in ran:
                    if ok:
                        st.success(brief)
                        expl = (s.get("agent_explanations") or {}).get(key)
                        if expl:
                            st.info(expl)
                        # агентный выбор метрики/вердикта/графиков — коротко в ленте автопилота
                        if key == "compare" and s.get("agent_verdict"):
                            st.info(f"Агент (качество): {s.agent_verdict}")
                    else:
                        st.warning(brief)
            # Пояснения агента «что сделали и зачем» показываются ВСЕГДА (не только в момент запуска шага):
            # мемоизированные тексты лежат в session_state и переживают рендер/перезагрузку страницы.
            # Решения агента (открытые наборы; без ключа — детерминированные правила) — тоже здесь, наглядно.
            expls = s.get("agent_explanations") or {}
            labels = {"profile": "шаг 1 · профиль", "eda": "шаг 2 · EDA", "preprocess()": "шаг 3 · предобработка",
                      "select": "шаг 4 · выбор моделей", "evaluate": "шаг 5 · обучение/оценка",
                      "compare": "шаг 6 · сравнение", "predict": "шаг 7 · предсказание"}
            shown = [k for k in expls if str(expls.get(k) or "").strip()]
            if shown:
                with st.expander(f"Агент: пояснения «что сделали и зачем» ({len(shown)})", expanded=False):
                    for k in sorted(shown, key=lambda k: {"profile": 1, "eda": 2, "preprocess()": 3, "select": 4,
                                                           "evaluate": 5, "compare": 6, "predict": 7}.get(k, 99)):
                        st.info(f"**{labels.get(k, k)}**: {expls[k]}")
            dec_parts = []
            if s.get("_agent_target_decided"):
                dec_parts.append(f"цель — «{s.target}»")
            if isinstance(s.get("agent_charts_choice"), list) and s.agent_charts_choice != list(_ACTIVE_CHARTS):
                dec_parts.append(f"графики EDA: {', '.join(s.agent_charts_choice)}")
            if s.get("agent_preproc_mode_choice"):
                dec_parts.append(f"режим предобработки — {s.agent_preproc_mode_choice}")
            if s.get("agent_metric_choice"):
                dec_parts.append(f"фокус-метрика — {s.agent_metric_choice}")
            if s.get("agent_verdict"):
                dec_parts.append(f"вердикт: {s.agent_verdict[:120]}")
            if dec_parts:
                with st.expander("Агент: какие решения принял (открытые наборы; без ключа — правила)", expanded=False):
                    for d in dec_parts:
                        st.markdown(f"- {d}")
            nxt = _next_step_for(s)
            if st.button(f"Агент: выполнить следующий шаг → {nxt or '—'}", key="agent_next_step", disabled=(nxt is None)):
                s.agent_next = _decide_next_step(s)
                chosen = _next_step_for(s)
                if chosen:
                    ok, msg = _agent_run_step(s, chosen)
                    if ok:
                        st.success(_agent_step_brief(s, chosen, ok, msg))
                        expl = (s.get("agent_explanations") or {}).get(chosen)
                        if expl:
                            st.info(expl)
                    else:
                        st.warning(msg)
                st.rerun()
            an = s.get("agent_next")
            if isinstance(an, dict) and an.get("chosen"):
                src_lbl = "решение LLM — шаг из открытого набора AGENT_STEPS" if an.get("source") == "llm" else "фолбэк на правила (линейный порядок)"
                _blk("llm" if an.get("source") == "llm" else "aux",
                     f"Агент выбирает следующий шаг: «{an['chosen'][0]}» ({src_lbl})."
                     + (f" Почему: {an['reason']}" if an.get("reason") else ""))
            cand = _next_step_for(s)
            if cand and (not isinstance(an, dict) or not an.get("chosen") or an["chosen"][0] != cand):
                _blk("algo", f"Следующий достижимый шаг: «{cand}» (агентный режим может переупорядочить кнопкой выше).")

        # Результаты шага 5 (обучение) — показываем всегда, когда они есть, вне гейтов разбора:
        # если обучение уже выполнилось в этой сессии, таблица видна сразу, а не «пусто»,
        # пока не записан разбор шага 3/4 (гейт кнопки «Шаг 5»).
        if s.results:
            try:
                n_total = len(s.results)
                task_disp = (s.preproc or {}).get("task", "classification")
                metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task_disp, "f1")
                rows = [{"модель": r["name"], **{k: v for k, v in r["metrics"].items() if k not in ("sec",)},
                         "сек": r["sec"]} for r in s.results]
                rows_sorted = sorted(rows, key=lambda r: (-float(r.get(metric_key)) if r.get(metric_key) is not None else -9,
                                                          rows.index(r) if r in rows else 0))
                st.markdown(f"**Обучение (шаг 5): {n_total} моделей** (seed=42, общий тест — сравнение честное).")
                st.dataframe(pd.DataFrame(rows_sorted), use_container_width=True)
                if rows_sorted and task_disp == "clustering":
                    best = rows_sorted[0]
                    st.success(f"Лучшая по silhouette: **{best['модель']}** (silhouette={best.get('silhouette')}) — "
                               "порядок фиксирован, на том же CSV выбор воспроизводим. Метрик точности у кластеризации нет — сравнивать можно только по silhouette.")
                elif rows_sorted and task_disp == "regression":
                    best = rows_sorted[0]
                    st.success(f"Лучшая по R2: **{best['модель']}** (R2={best.get('r2', 0)}) — порядок фиксирован, на том же CSV выбор воспроизводим.")
                elif rows_sorted:
                    pos = (s.preproc.get("classes") or ["Да", "Нет"])[1] if len(s.preproc.get("classes") or []) > 1 else "1"
                    best = rows_sorted[0]
                    st.success(f"Лучшая по f1: **{best['модель']}** (f1={best.get('f1', 0)}, accuracy={best.get('accuracy')}) — положительный класс «{pos}».")
            except Exception as e:
                st.error(f"Не удалось показать результаты обучения: {repr(e)}")

        # 1. Профиль -----------------------------------------------------------------
        if st.button("Шаг 1 · Профилирование: паспорт и стоп-сигналы"):
            try:
                s.profile_res = P.profile_df(s.df, target)
                s.done.add("profile")
                log(s.sid, s.mode, "profile",
                    {"rows": s.profile_res["rows"], "cols": s.profile_res["cols"],
                     "missing": s.profile_res["missing"], "imbalance": s.profile_res["imbalance"],
                     "leak": s.profile_res["leak"]},
                    warning=s.profile_res["stop_reason"] or "")
            except Exception as e:
                st.error(f"Шаг 1 упал: {repr(e)} — проверьте, что в датасете есть строки и колонки.")
        if s.profile_res:
            for ln in s.profile_res["lines"]:
                st.write(ln)
            if s.profile_res["stop"]:
                st.error(explain("stop_" + ("imbalance" if "дисбаланс" in s.profile_res["stop_reason"]
                                            else ("leak" if "утечка" in s.profile_res["stop_reason"] else "small")),
                                 gctx("profile"), s.mode))
                st.info("Исправьте данные и нажмите «Начать заново».")
            else:
                st.info(explain("profile", gctx("profile"), s.mode))
        _reflect_block(s, "profile")
        if _prev_ok(s, "profile"):
            # 2. EDA — только когда разбор шага 1 записан
            if st.button("Шаг 2 · EDA: цель, корреляции, матрица связи"):
                s.fig_target, s.fig_corr = P.eda_figs(s.df, target)
                s.eda_extras = P.eda_extras(s.df, target)
                s.assoc = P.eda_assoc_matrix(s.df, target)
                s.corr = s.df.select_dtypes(include="number").corr() if target and target in s.df.columns else None
                ex0 = s.eda_extras or {}
                counts = s.df[target].value_counts(dropna=False).to_dict() if target and target in s.df.columns else {}
                corr_df = s.corr if isinstance(s.corr, pd.DataFrame) else None
                assoc_df = s.assoc.get("matrix") if isinstance(s.assoc, dict) else None
                s._png_ctx = {
                    "png_dist": P.fig_png(s.fig_target) if s.fig_target is not None else None,
                    "png_corr": P.fig_png(s.fig_corr) if s.fig_corr is not None else None,
                    "png_assoc": P.fig_png(s.assoc.get("fig")) if isinstance(s.assoc, dict) and s.assoc.get("fig") is not None else None,
                    "png_scatter": P.fig_png(ex0.get("scatter")) if ex0.get("scatter") is not None else None,
                    "png_box": P.fig_png(ex0.get("box")) if ex0.get("box") is not None else None,
                }
                if not s._png_ctx["png_dist"]:
                    s._png_ctx["png_dist"] = P._png_from_agg("dist", counts=counts) if counts else None
                if not s._png_ctx["png_corr"] and corr_df is not None:
                    s._png_ctx["png_corr"] = P._png_from_agg("corr", corr=corr_df)
                if not s._png_ctx["png_assoc"] and assoc_df is not None:
                    s._png_ctx["png_assoc"] = P._png_from_agg("assoc", assoc=assoc_df)
                s.fig_scatter = ex0.get("scatter")
                s.fig_box = ex0.get("box")
                hf0 = P.eda_hist(s.df, s.hist_col or (ex0.get("num_cols") or [None])[0])
                s.fig_hist = hf0
                s.done.add("eda")
                log(s.sid, s.mode, "eda", {"target": target or "—"})
            if s.fig_target is not None and (not s.agent_mode or "dist" in (s.agent_charts_choice or [])):
                st.plotly_chart(s.fig_target, use_container_width=True)
            if s.fig_corr is not None and (not s.agent_mode or "corr" in (s.agent_charts_choice or [])):
                st.plotly_chart(s.fig_corr, use_container_width=True)
                eda_note = explain("eda", gctx("eda"), s.mode)
                tcp = _top_corr_pairs(s, target)
                if tcp:
                    eda_note += "\n\n" + "**Самые сильные корреляции (любые два признака):** " + "; ".join(tcp)
                tct = _top_corr_lines(s, target)
                if tct:
                    eda_note += "\n\n" + "**Самые сильные корреляции с целью (в матрице корреляций она числовая):** " + "; ".join(tct)
                st.info(eda_note)
                ex = s.eda_extras or {}
                num_cols = ex.get("num_cols") or []
                if num_cols:
                    if s.hist_col not in num_cols:
                        s.hist_col = num_cols[0]
                    st.selectbox("Признак для гистограммы", options=num_cols, key="hist_col",
                                 index=num_cols.index(s.hist_col) if s.hist_col in num_cols else 0)
                    hf = P.eda_hist(s.df, s.hist_col)
                    if hf is not None:
                        st.plotly_chart(hf, use_container_width=True)
                    if len(num_cols) >= 2 and target:
                        if s.get("scatter_x") not in num_cols:
                            s.scatter_x, s.scatter_y = num_cols[0], num_cols[1]
                        cols2 = [c for c in num_cols if c != s.scatter_x]
                        sy_opts = [s.scatter_y] + cols2
                        st.selectbox("Ось X scatter", options=num_cols, key="scatter_x",
                                     index=num_cols.index(s.scatter_x) if s.scatter_x in num_cols else 0)
                        st.selectbox("Ось Y scatter", options=sy_opts, key="scatter_y",
                                     index=sy_opts.index(s.scatter_y) if s.scatter_y in sy_opts else 0)
                        s.eda_extras = P.eda_extras(s.df, target, x=s.scatter_x, y=s.scatter_y)
                        ex = s.eda_extras or {}
                if ex.get("scatter") and (not s.agent_mode or "scatter" in (s.agent_charts_choice or [])):
                    st.plotly_chart(ex["scatter"], use_container_width=True)
                    st.caption("Интерактив plotly: зум колёсиком, рамка/лассо, двойной клик — сброс.")
                if ex.get("box") and (not s.agent_mode or "box" in (s.agent_charts_choice or [])):
                    st.plotly_chart(ex["box"], use_container_width=True)
                    st.caption("Интерактив plotly: зум колёсиком, рамка/лассо, двойной клик — сброс.")
                ax = s.assoc or {}
                if ax.get("fig") is not None and (not s.agent_mode or "assoc" in (s.agent_charts_choice or [])):
                    st.plotly_chart(ax["fig"], use_container_width=True)
                    dropped = ax.get("dropped") or []
                    assoc_note = explain("assoc", gctx("assoc"), s.mode)
                    tap = _top_assoc_pairs(s)
                    if tap:
                        assoc_note += "\n\n" + "**Самые сильные связи (любые два признака, матрица, |r|/V/η):** " + "; ".join(tap)
                    tat = _top_assoc_lines(s, target)
                    if tat:
                        assoc_note += "\n\n" + "**Самые сильные связи с целью (матрица, |r|/V/η):** " + "; ".join(tat)
                    st.info(assoc_note)
                    st.caption(ax.get("note") or "" + ("Отброшены как id-шум (≥90% уникальных): " + ", ".join(dropped) + "." if dropped else ""))
                elif ax:
                    st.info("Матрица связи не построена: меньше двух колонок после отбрасывания id.")
                try:
                    _id = [c for c in s.df.columns if s.df[c].nunique(dropna=True) >= 0.9 * max(1, len(s.df))]
                    _numc = [c for c in (s.eda_extras or {}).get("num_cols", []) if c not in _id]
                    _corr = s.df[_numc].corr() if len(_numc) >= 2 else None
                    _ctx = {"df": s.df, "target": target,
                            "counts": s.df[target].value_counts(dropna=False).to_dict() if target else None,
                            "corr": _corr, "assoc": (s.assoc or {}).get("matrix"),
                            "x": s.scatter_x, "y": s.scatter_y}
                    _pngs = [("dist", P.fig_png(getattr(s, "fig_target", None))),
                             ("corr", P.fig_png(getattr(s, "fig_corr", None))),
                             ("assoc", P.fig_png((s.assoc or {}).get("fig") if isinstance(s.assoc, dict) else None))]
                    if _ctx["x"] and _ctx["y"]:
                        _scatter_fig = (s.eda_extras or {}).get("scatter")
                        _pngs.append(("scatter", P.fig_png(_scatter_fig) if _scatter_fig is not None else None))
                    _bytes = [b for _, b in _pngs if b]
                    if _bytes:
                        import io as _io, zipfile as _zf
                        _buf = _io.BytesIO()
                        with _zf.ZipFile(_buf, "w", _zf.ZIP_DEFLATED) as _z:
                            for (kind, _), b in zip(_pngs, _bytes):
                                _z.writestr(f"ml_lab_{kind}.png", b if isinstance(b, bytes) else b.encode("latin-1"))
                        s._png_zip = _buf.getvalue()
                        st.download_button("Скачать все графики (zip, агрегаты — как на страничке)", s._png_zip,
                                           file_name="ml_lab_graphics.zip()", mime="application/zip", key="png_zip_all")
                    del _id, _numc, _corr, _ctx, _pngs
                except Exception:
                    pass
            _reflect_block(s, "eda")
            if _prev_ok(s, "eda"):
                # 3. Предобработка — только когда разбор шага 2 записан
                if st.button("Шаг 3 · Предобработка: OneHot ≤15 · StandardScaler · 70/30 · seed=42"):
                    try:
                        s.preproc = P.preprocess(s.df, target, DEFAULT_SEED, mode=("mentor" if s.mode == "Наставник" else "pupil"))
                        s.done.add("preprocess()")
                        if s.preproc["task"] != "classification":
                            task_why = s.preproc["task_why"]
                            log(s.sid, s.mode, "preprocess()", {}, warning=task_why)
                        else:
                            log(s.sid, s.mode, "preprocess()",
                                {"n_features": s.preproc["n_features"], "dropped": len(s.preproc["dropped_cat"])},
                                warning="; ".join(s.preproc["warnings"]))
                    except Exception as e:
                        st.error(f"Шаг 3 (предобработка) упал: {repr(e)} — проверьте, что есть числовые колонки (для кластеризации ≥2).")
                        s.preproc = None
                if s.preproc is not None:
                    task = s.preproc["task"]
                    if task == "clustering":
                        st.write(f"Фич (числовые, без цели): **{s.preproc.get('n_features')}** — "
                                 f"{s.preproc['num_cols']}. Масштаб: StandardScaler. Кластеры: KMeans(k по silhouette 2..6) + GMM(cov='full'); «почему k=…» — шаг 6.")
                        st.info("Нет целевой переменной → это кластеризация. Метрик точности нет, сравниваем по silhouette (шаг 5/6).")
                    elif task == "regression":
                        st.write(f"Фич после кодирования: **{s.preproc['n_features']}** "
                                 f"(num {len(s.preproc['num_cols'])} + дамми {len(s.preproc['dummy_cols'] or [])}). "
                                 f"Отброшено категорий >15: {s.preproc['dropped_cat'] or 'нет'}.")
                        st.info("Цель числовая (>15 уникальных) → регрессия. Модели Ridge→RF→HGBR, метрики R2/MAE (без confusion matrix).")
                    else:
                        st.write(f"Фич после OneHot+Scaler: **{s.preproc['n_features']}** "
                                 f"(num {len(s.preproc['num_cols'])} + дамми {len(s.preproc['dummy_cols'] or [])}). "
                                 f"Отброшено категорий >15: {s.preproc['dropped_cat'] or 'нет'}. "
                                 f"Классы: {s.preproc['classes']} (дисбаланс -> class_weight по ).")
                        if s.preproc["warnings"]:
                            st.warning("Предупреждения: " + "; ".join(s.preproc["warnings"]))
                    st.info(explain("preprocess()", gctx("preprocess()"), s.mode))
                _reflect_block(s, "preprocess()")
                if _prev_ok(s, "preprocess()"):
                    # 4. Выбор моделей — только когда разбор шага 3 записан; у шага 4 разбора нет
                    if st.button("Шаг 4 · Выбор моделей — открытые "):
                        task, task_why = detect_task(s.df, target)
                        y = s.df[target].dropna() if target else None
                        ratio = imbalance_ratio(y) if y is not None else 1.0
                        s.imb = ratio
                        s.candidates = select_candidates(task, ratio, s.preproc["n_features"] if s.preproc else 0,
                                                         "mentor" if s.mode == "Наставник" else "pupil")
                        # Агентный режим: LLM выкидывает до 2 кандидатов из ОТКРЫТОГО списка (фолбэк — исходный список)
                        if s.agent_mode:
                            s.candidates = _auto_shortlist(s, s.candidates)
                        s.done.add("select")
                        log(s.sid, s.mode, "select", {"task": task, "imbalance": round(ratio, 2),
                                                      "n": len(s.candidates)})
                    if s.get("candidates"):
                        task_disp = (s.preproc or {}).get("task") or "classification"
                        if s.preproc:
                            st.write(f"Тип задачи: **{task_disp}** (детерминированно по целевой переменной).")
                        else:
                            st.write("Тип задачи: определяется на шаге 3/4.")
                        if task_disp == "clustering":
                            st.caption("Цели нет → кластеризация. Метрик точности нет, сравнение по silhouette (шаг 6).")
                        elif task_disp == "regression":
                            st.caption("Цель числовая (>15 уникальных) → регрессия. Метрики R2/MAE (шаг 6), confusion matrix не применима.")
                        for c in s.candidates:
                            st.markdown(f"- **{c.name}** — {c.why}")
                        imb = s.get("imb", float(s.profile_res.get("imbalance") or 1.0) if s.profile_res else 1.0)
                        st.info(explain("select", {**gctx("select"), "CTX": f"задача {task_disp}, дисбаланс {imb:.1f}:1, фич {(s.preproc or {}).get('n_features') or 0}"}, s.mode))
                    # 5. Обучение — сразу после шага 4 (разбора у шага 4 нет)
                    n_models_label = str(len(s.candidates)) if s.get("candidates") else ("6–8" if s.mode == "Наставник" else "3")
                    if st.button(f"Шаг 5 · Обучение и оценка: {n_models_label} моделей, метрики"):
                        if s.preproc is None or s.preproc["X_train"] is None:
                            st.error("Сначала выполните шаг 3 (предобработка).")
                        else:
                            s.results = None
                            s.best_i = None
                            s.analysis_charts = None
                            with st.spinner("Обучение моделей… несколько секунд."):
                                try:
                                    s.results = P.train_evaluate(s.preproc, DEFAULT_SEED)
                                    s.best_i = P.compare_best(s.results)
                                except Exception as e:
                                    st.error(f"Шаг 5 упал: {repr(e)}")
                                    s.results = []
                            s.done.add("evaluate")
                            if not s.results:
                                st.warning("Ни одна модель не обучилась — проверьте журнал сессии (кнопка «Собрать отчёт») и тип задачи: "
                                           "для кластеризации нужны ≥2 числовые фичи и ≥3 строки; для регрессии/классификации — цель с >15/≤15 уникальными значениями.")
                            else:
                                task_disp = (s.preproc or {}).get("task", "classification")
                                metric_name = {"clustering": "silhouette (без accuracy — цели нет)", "regression": "R2/MAE (без confusion matrix)"}.get(task_disp, "f1/accuracy")
                                st.success(f"Обучено моделей: {len(s.results)} — метрика сравнения: {metric_name}. Таблица ниже.")
                            log(s.sid, s.mode, "evaluate",
                                {r["name"]: r["metrics"].get("f1", r["metrics"].get("r2", r["metrics"].get("silhouette"))) for r in (s.results or [])})
                    if s.results:
                        try:
                            n_total = len(s.results)
                            task_disp = (s.preproc or {}).get("task", "classification")
                            metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task_disp, "f1")
                            rows = [{"модель": r["name"], **{k: v for k, v in r["metrics"].items() if k not in ("sec",)},
                                     "сек": r["sec"]} for r in s.results]
                            rows_sorted = sorted(rows, key=lambda r: (-float(r.get(metric_key)) if r.get(metric_key) is not None else -9,
                                                                      rows.index(r) if r in rows else 0))
                            best_row = rows_sorted[0] if rows_sorted else None
                            st.markdown(f"**Обучено моделей: {n_total}** (seed=42, общий тест для всех — сравнение честное).")
                            st.dataframe(pd.DataFrame(rows_sorted), use_container_width=True)
                            if best_row:
                                if task_disp == "clustering":
                                    st.success(f"Лучшая по silhouette: **{best_row['модель']}** (silhouette={best_row.get('silhouette')}) — "
                                               "порядок фиксирован, на том же CSV выбор воспроизводим.")
                                elif task_disp == "regression":
                                    st.success(f"Лучшая по R2: **{best_row['модель']}** (R2={best_row.get('r2', 0)}) — "
                                               "порядок фиксирован, на том же CSV выбор воспроизводим.")
                                else:
                                    pos = (s.preproc.get("classes") or ["Да", "Нет"])[1] if len(s.preproc.get("classes") or []) > 1 else "1"
                                    st.success(f"Лучшая по f1: **{best_row['модель']}** (f1={best_row.get('f1', 0)}, accuracy={best_row.get('accuracy')}, "
                                               f"precision={best_row.get('precision')}, recall={best_row.get('recall')}; положительный класс «{pos}») — "
                                               "порядок фиксирован, на том же CSV выбор воспроизводим.")
                            if task_disp == "clustering":
                                st.info("Кластеризация: метрик точности нет, сравнивать можно только по silhouette (−1..1, чем выше — тем плотнее и раздельнее кластеры). "
                                        "Таблица выше — результат обучения; почему k=… — на шаге 6.")
                            elif task_disp == "regression":
                                st.info("Регрессия: R2 (доля объяснённой дисперсии, 1 — идеально) и MAE (средняя абсолютная ошибка, в единицах цели).")
                            else:
                                best = s.results[s.best_i] if s.best_i is not None else None
                                cm = best.get("cm") if best else None
                                if cm:
                                    import plotly.express as px
                                    labels = s.preproc["classes"]
                                    fig = px.imshow(np.array(cm), x=labels, y=labels, text_auto=True, aspect="auto",
                                                    title=f"Confusion matrix — {best['name']} (тест)")
                                    st.plotly_chart(fig, use_container_width=True)
                                st.info(explain("evaluate", gctx("evaluate"), s.mode))
                        except Exception as e:
                            st.error(f"Не удалось показать результаты шага 5: {repr(e)}")
                    _reflect_block(s, "evaluate")
                    if _prev_ok(s, "evaluate"):
                        # 6. Сравнение — только когда разбор шага 5 записан
                        if st.button("Шаг 6 · Сравнение моделей (таблица, лучшая, почему)"):
                            if s.results is None:
                                st.error("Сначала шаг 5 (обучение и оценка).")
                            else:
                                if s.best_i is None:
                                    s.best_i = P.compare_best(s.results)
                                s.done.add("compare")
                                s.analysis_charts = P.analysis_charts(s.preproc, s.results, s.best_i)
                                task_disp = (s.preproc or {}).get("task", "classification")
                                metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task_disp, "f1")
                                log(s.sid, s.mode, "compare",
                                    {"best": s.results[s.best_i]["name"], metric_key: s.results[s.best_i]["metrics"].get(metric_key, 0)})
                        if "compare" in s.done and s.results is not None:
                            task_disp = (s.preproc or {}).get("task", "classification")
                            metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task_disp, "f1")
                            rows = [{"модель": r["name"], **{k: v for k, v in r["metrics"].items() if k != "sec"}, "сек": r["sec"]}
                                    for r in s.results]
                            rows.sort(key=lambda r: (-float(r.get(metric_key) if r.get(metric_key) is not None else -9),
                                                     rows.index(r) if r in rows else 0))
                            st.dataframe(pd.DataFrame(rows), use_container_width=True)
                            best = s.results[s.best_i]
                            if task_disp == "clustering":
                                st.success(f"Лучшая по silhouette: **{best['name']}** (silhouette={best['metrics'].get('silhouette')}) — "
                                           "порядок фиксирован, на том же CSV выбор воспроизводим.")
                                st.caption(P.k_explain(s.results, s.best_i))
                            elif task_disp == "regression":
                                st.success(f"Лучшая по R2: **{best['name']}** (R2={best['metrics'].get('r2', 0):.3f}) — "
                                           "порядок фиксирован, на том же CSV выбор воспроизводим.")
                            else:
                                st.success(f"Лучшая по f1: **{best['name']}** (f1={best['metrics'].get('f1', 0):.3f}) — "
                                           "порядок фиксирован, на том же CSV выбор воспроизводим.")
                            st.info(explain("compare", gctx("compare"), s.mode))
                        if "compare" in s.done and s.results is not None and s.preproc is not None and s.best_i is not None and s.get("analysis_charts") is None:
                            s.analysis_charts = P.analysis_charts(s.preproc, s.results, s.best_i)
                        ac = s.get("analysis_charts")
                        if ac:
                            fig = ac.get("clust_pca") if ac.get("task") == "clustering" else (ac.get("resid") if ac.get("task") == "regression" else ac.get("clf_pca"))
                            if fig:
                                st.plotly_chart(fig, use_container_width=True)
                                if ac.get("task") == "clustering":
                                    st.caption("PCA(2) той самой выборки, на которой обучали: цвет = кластер лучшей модели. "
                                               "Одна диаграмма. Отдельные плотные облака по своим местам — кластеры получились; всё в одной куче "
                                               "или кластеры «вперемешку» — silhouette низкий, группы скорее шум.")
                                elif ac.get("task") == "regression":
                                    st.caption("Левая панель — «факт vs предсказание»: точки на диагонали y=x — точное предсказание, "
                                               "разброс вокруг неё = ошибка (R2 и есть то, насколько плотно облако к диагонали). "
                                               "Правая панель — «остатки vs предсказание»: честный тест на «выучил закономерность или шум»: "
                                               "хорошо — облако случайно вокруг нуля БЕЗ видимого узора (воронка/дуга = модель что-то систематически "
                                               "теряет: например, хуже на больших значениях цели). Это и есть «диаграмма остатков» — глазами видно то, "
                                               "что R2 одним числом не говорит.")
                                else:
                                    st.caption("PCA(2) ТЕСТА (не трейна): слева истинные классы, справа — что предсказала лучшая модель. "
                                               "Сравни панели: там, где справа класс «залезает» на место другого (в проекции, где слева всё чисто) — "
                                               "там модель и путает; это 2D-проекция, так что «путает в PCA» ≠ «путает в 100D», но если разделение "
                                               "видно глазами уже в 2D — сигнал сильный. accuracy в заголовке — та же, что в таблице шага 6.")
                        _reflect_block(s, "compare")
                        if _prev_ok(s, "compare"):
                            # 7. Предсказание — только когда разбор шага 6 записан
                            task_disp7 = (s.preproc or {}).get("task", "classification")
                            if task_disp7 == "clustering":
                                st.info("Кластеризация: шага предсказания на новых данных нет — нет цели, а «назначение кластера» имеет смысл внутри обученной выборки и её PCA. "
                                          "Переходим к журналу сессии и экспорту блокнота.")
                            if task_disp7 != "clustering" and st.button("Шаг 7 · Предсказание на тесте + predictions.csv"):
                                if s.test_df is None:
                                    st.error("Загрузите тестовый CSV в сайдбаре (те же фичи, без колонки цели).")
                                elif s.results is None:
                                    st.error("Сначала шаг 5 (обучение).")
                                elif s.best_i is None:
                                    st.error("Нет лучшей модели.")
                                else:
                                    try:
                                        s.pred_df = P.predict_new(s.test_df, s.preproc, s.results[s.best_i]["model"])
                                        log(s.sid, s.mode, "predict_export", {"rows": int(s.pred_df.shape[0])})
                                        st.dataframe(s.pred_df.head(10), use_container_width=True)
                                        st.download_button("Скачать predictions.csv", s.pred_df.to_csv(index=False).encode("utf-8"),
                                                           "predictions.csv", "text/csv")
                                        task_disp = (s.preproc or {}).get("task", "classification")
                                        if task_disp == "regression":
                                            st.info("Регрессия: predictions.csv — колонки id (если был) + value (предсказанное число, не класс).")
                                        elif task_disp == "clustering":
                                            st.info("Кластеризация: predictions.csv — колонки id (если был) + cluster (назначение кластера, без меток и без proba).")
                                        else:
                                            st.info(explain("predict", gctx("predict"), s.mode))
                                    except Exception as e:
                                        st.error(str(e))
                            elif "compare" in s.done:
                                _step_gate(s, "compare")
                        elif "compare" in s.done:
                            _step_gate(s, "compare")
                    elif "evaluate" in s.done:
                        _step_gate(s, "evaluate")
                elif "preprocess()" in s.done:
                    _step_gate(s, "preprocess()")
            elif "eda" in s.done:
                _step_gate(s, "eda")
        elif "profile" in s.done:
            _step_gate(s, "profile")

        

# Журнал сессии (CSV, без строк данных) --------------------------------------
        if s.journal:
            st.download_button("Скачать журнал сессии (CSV, только агрегаты)", "\n".join(s.journal).encode("utf-8"),
                               file_name=f"{s.sid}_journal.csv", mime="text/csv", key="journal_dl")

if __name__ == "__main__":
    main()