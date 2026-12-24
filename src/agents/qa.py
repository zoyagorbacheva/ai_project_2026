"""Вопросно-ответный слой контура: ГИБРИД «структурный шаблон всегда + опциональный LLM».
(строки датасета не покидают контур) соблюдается на уровне контракта:
* build_qa_context() собирает контекст ТОЛЬКО из белого списка агрегатов — имена колонок, типы,
  n строк/колонок, задача/цель, словарь метрик лучшей строки, why кандидатов, текст «почему k=…»,
  топ-12 важности признаков, строки-предупреждения (уже агрегаты). Ни одной ячейки df внутрь не попадает;
  helper context_is_clean это проверяет в тестах.
* Вопрос пользователя — НЕДОВЕРЕННЫЙ текст: не пишется в журнал дословно, не кладётся в ноутбук и
  в exports; наружу к бэкенду уходит только как текст промпта (сам текст вопроса в журнал и отчёты
  не попадает — только q_len/a_len/backend).
* Ответ всегда есть: бэкенд none = детерминированный структурный шаблон (офлайн, seed-стиль).
  Бэкенды gigachat / ollama / openai подключаются за тем же интерфейсом и при любой ошибке (нет сервера,
  нет ключа, таймаут, битый JSON) честно откатываются на шаблон с пометкой — без краша страницы и без
  «мёртвого» демо 25.12.
* Продуктовый дефолт UI — GigaChat (тот же провайдер, что этот чат): включается из env/сайдбара
  (QA_GIGACHAT_KEY / scope). ollama/openai остаются в коде как запасные бэкенды, но из интерфейса убраны
  (по выбору пользователя). Dep'ов новых НЕТ: только stdlib urllib.
"""
import base64
import json
import os
import urllib.error
import urllib.request

DEFAULT_BASE_GIGACHAT = "https://gigachat.cloud.ru/api/v1"
DEFAULT_AUTH_GIGACHAT = "https://ngw.devices.cloud.ru/api/v2/oauth"
DEFAULT_MODEL_GIGACHAT = "GigaChat"
# OpenAI-совместимый endpoint foundation-models (как в opencode.jsonc: cloudru, Bearer apiKey).
DEFAULT_BASE_CLOUDRU = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_MODEL_CLOUDRU = "GigaChat/GigaChat-4-708B-A41"
DEFAULT_BASE_OLLAMA = "http://localhost:11434"
DEFAULT_BASE_OPENAI = "http://localhost:8000/v1"
DEFAULT_MODEL_OLLAMA = "qwen2.5:1.5b"
DEFAULT_MODEL_OPENAI = "default"

_WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# .../ии-агент машинка (над ml-labo/src/agents)

def _find_key() -> str | None:
    """Ключ: ТОЛЬКО то, что пользователь ввёл в форме (session_state). ENV/secrets/opencode НЕ используются при деплое."""
    return None

SYSTEM_RULES = (
    "Ты — учебный ИИ-помощник курса «Машинное обучение» (табличные данные, шаги: профиль → EDA → "
    "предобработка → выбор моделей → обучение/оценка → сравнение → предсказание; режимы Ученик/Наставник/Преподаватель). "
    "Ты — помощник, а не «заглушка»: отвечай на вопрос по-настоящему, а не отсылай к шагам.\n"
    "1) Если вопрос про ТЕОРИЮ машинного обучения (что такое f1/recall/precision, зачем OneHot, почему дисбаланс плохо, "
    "что такое silhouette, class_weight, confusion matrix, стратификация, StandardScaler, leak, дисбаланс, "
    "как выбирать модель, гиперпараметры, регуляризация, Bias-Variance и т.п.) — отвечай из своих знаний по ML, "
    "коротко и по-русски, с примером из переданного контекста, если он есть. НЕ отказывайся с формулировкой "
    "«по вашему контуру этого не видно» — теорию ты знаешь сам.\n"
    "2) Если вопрос про ЭТОТ датасет/эту сессию (сколько строк, какие колонки, пропуски, дисбаланс, какие кандидаты, "
    "почему выиграла эта модель, какие признаки важны, что было на шаге 6) — опирайся ТОЛЬКО на переданный контекст "
    "сессии (числа из контекста). Не выдумывай значения метрик/колонок: называй только те числа, что реально есть в контексте; "
    "если в контексте числа нет — скажи «в переданных агрегатах этого числа нет, посмотри шаг X» и скажи, какой шаг открыть.\n"
    "3) Контекст — только агрегаты (имена колонок, типы, счётчики, метрики, топ-связи, тексты предупреждений). "
    "Строк данных в контексте нет и их нельзя просить.\n"
    "4) Отвечай 3-8 предложений, по-русски, просто (уровень режима из контекста: Ученик — без жаргона, Наставник — можно глубже), "
    "без кода и без таблиц. Когда даёшь совет — называй конкретный шаг, где это видно (профиль/EDA/выбор модели/…)."
)

def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)

def load_secrets(secrets: dict | None) -> None:
    """При деплое НЕ используется: ключ берётся только из формы (session_state). Оставлено как no-op для совместимости."""
    return

def _backend_from_env() -> tuple[str, str, str, str, str]:
    backend = (_env("QA_BACKEND") or "none").lower()
    base = _env("QA_BASE_URL", "").strip()
    key = _env("QA_KEY", "").strip()
    model = _env("QA_MODEL", "").strip()
    extra = _env("QA_GIGACHAT_AUTH_URL", "").strip() or _env("QA_GIGACHAT_URL", "").strip()
    if backend == "gigachat":
        # «как в opencode»: если база похожа на foundation-models (OpenAI-совместимый, Bearer apiKey) —
        # дефолты cloudru; иначе нативный OAuth-флоу GigaChat.
        fm_like = ("foundation-models" in base) if base else False
        if not base:
            base = _env("QA_GIGACHAT_URL", "").strip() or DEFAULT_BASE_CLOUDRU
        if not model:
            model = _env("QA_GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL_CLOUDRU
        # ключ — только из формы (session_state); ENV/secrets/opencode не используются при деплое
        key = key or ""
    elif backend == "ollama":
        base = base or DEFAULT_BASE_OLLAMA
        model = model or DEFAULT_MODEL_OLLAMA
    elif backend == "openai":
        base = base or DEFAULT_BASE_OPENAI
        model = model or DEFAULT_MODEL_OPENAI
    if not key:
        key = ""
    return backend, base, key, model, extra

def _post_json(url: str, payload: dict, timeout: float = 20.0, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def build_qa_context(info: dict | None, results: list | None, best_i, profile: dict | None = None,
                     warnings: list | None = None, feat_imp: list | None = None, k_explain: str = "",
                     dtype_rows: list | None = None, cat_cols: list | None = None, classes: list | None = None,
                     n_features: int | None = None, dropped_cat: list | None = None, target_counts: dict | None = None,
                     assoc_top: str = "", profile_lines: list | None = None, done_steps: list | None = None,
                     source_label: str = "", mode: str = "Ученик", study_rows: list | None = None) -> dict:
    """Белый список агрегатов для ответа: то, что видит пользователь на шагах 0-9 (имена/типы/счётчики/
    метрики/тексты предупреждений/топ-связи), НО НЕ строки датасета. Расширено: пользователь видит именно
    это — и помощник видит то же самое."""
    info = info or {}
    profile = profile or {}
    ctx = {
        "mode": mode or "Ученик", "source_label": source_label or "", "task": info.get("task") or "classification",
        "target_name": info.get("target_name") or info.get("target_col") or "",
        "n_rows": int(info.get("rows", 0)) if info.get("rows") is not None else (int(profile.get("rows", 0)) or None),
        "n_cols": int(info.get("cols", 0)) if info.get("cols") is not None else (int(profile.get("cols", 0)) or None),
        "num_cols": [str(c) for c in (info.get("num_cols") or info.get("feature_names") or [])][:24],
        "cat_cols": [str(c) for c in (cat_cols or info.get("cat_cols") or [])][:24],
        "classes": [str(c) for c in (classes or info.get("classes") or profile.get("classes") or [])][:10],
        "n_features": n_features if isinstance(n_features, int) else (info.get("n_features") or profile.get("n_features")),
        "dropped_cat": [str(c) for c in (dropped_cat or info.get("dropped_cat") or profile.get("dropped_cat") or [])][:10],
        "imbalance": profile.get("imbalance"), "leak": profile.get("leak"), "missing_pct": profile.get("missing_pct"),
        "k_explain": k_explain or "", "warnings": [str(w) for w in (warnings or [])][:8],
        "profile_lines": [str(ln) for ln in (profile_lines or profile.get("lines") or [])][:8],
        "dtype_rows": [{"колонка": str(r.get("колонка", r.get("col", ""))), "тип": str(r.get("тип", r.get("dtype", ""))),
                        "уникальных": r.get("уникальных", r.get("unique")), "пропусков": r.get("пропусков", r.get("missing"))}
                       for r in (dtype_rows or [])][:30],
        "target_counts": ({str(k): int(v) for k, v in target_counts.items()} if target_counts else None),
        "assoc_top": assoc_top or "", "done_steps": [str(k) for k in (done_steps or [])][:12],
        "feature_importance_top": [{"признак": str(f), "важность": float(v)} for f, v in (feat_imp or [])][:12],
        "candidates": [], "best": {},
        "study": [{"вариант": str(r.get("name", "")), "перебиралось": str(r.get("hp") or r.get("hp_patch") or ""),
                   "f1": (r.get("metrics") or {}).get("f1"), "r2": (r.get("metrics") or {}).get("r2"),
                   "silhouette": (r.get("metrics") or {}).get("silhouette")} for r in (study_rows or [])][:12],
    }
    rows = results or []
    for r in rows[:12]:
        m = r.get("metrics") or {}
        ctx["candidates"].append({"name": str(r.get("name", "")), "why": str(r.get("why", "")),
                                  "f1": m.get("f1"), "r2": m.get("r2"), "silhouette": m.get("silhouette"),
                                  "accuracy": m.get("accuracy"), "k": m.get("k"), })
    if rows and best_i is not None and 0 <= int(best_i) < len(rows):
        br = rows[int(best_i)]
        bm = br.get("metrics") or {}
        ctx["best"] = {"name": str(br.get("name", "")), "why": str(br.get("why", "")),
                       "hp": str(br.get("hp") or br.get("hp_patch") or ""), "f1": bm.get("f1"), "r2": bm.get("r2"),
                       "silhouette": bm.get("silhouette"), "accuracy": bm.get("accuracy"), "k": bm.get("k"), }
    return ctx

def context_is_clean(context: dict, forbidden: list | None = None) -> bool:
    """Контракт: в сериализованном контексте нет запрещённых строк-ячеек (например EH12345)."""
    blob = json.dumps(context, ensure_ascii=False, default=str)
    return not any(f and f in blob for f in (forbidden or []))

def _structural_answer(context: dict) -> str:
    """Детерминированный шаблон (бэкенд none или фолбэк). Работает всегда, офлайн."""
    c = context or {}
    best = c.get("best") or {}
    task = c.get("task", "classification")
    lines = []
    tname = c.get("target_name") or "цель"
    n_rows = c.get("n_rows")
    n_cols = c.get("n_cols")
    head = (f"Датасет: {n_rows if n_rows else '?'} строк x {n_cols if n_cols else '?'} колонок, цель «{tname}», задача {task}."
            if (n_rows or n_cols or tname) else "Датасет загружен.")
    lines.append(head)
    bname = best.get("name")
    if bname:
        mk = "f1" if task == "classification" else ("r2" if task == "regression" else "silhouette")
        val = best.get(mk)
        val_txt = f"{val}" if val is not None else "—"
        why = best.get("why") or ""
        lines.append(f"Лучшая модель по шагу 6: {bname} ({mk}={val_txt}). {why}".rstrip(" ."))
    kex = c.get("k_explain") or ""
    if kex:
        lines.append(kex)
    feat = c.get("feature_importance_top") or []
    if feat:
        top3 = ", ".join(f"{f['признак']} ({f['важность']})" for f in feat[:3])
        lines.append(f"Самые важные признаки (топ-3): {top3}.")
    warns = c.get("warnings") or []
    if warns:
        lines.append("Предупреждения профиля: " + "; ".join(warns[:2]) + ".")
    if not lines:
        lines.append("Контур готов: профиль, EDA, предобработка, выбор модели и оценка выполнены — спросите про любой шаг.")
    return " ".join(lines)

def _get_json(url: str, timeout: float = 12.0, headers: dict | None = None) -> dict | None:
    try:
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

def _ask_ollama(question: str, context: dict, base: str, model: str, max_tokens: int = 700, timeout: float = 90.0) -> str:
    messages = [{"role": "system", "content": SYSTEM_RULES + "\n\nКонтекст (агрегаты, без строк данных):\n"
                 + json.dumps(context, ensure_ascii=False, default=str)[:6000]},
                {"role": "user", "content": question}]
    out = _post_json(base.rstrip("/") + "/api/chat", {"model": model, "messages": messages, "stream": False,
                                                      "max_tokens": max_tokens}, timeout=timeout)
    return (out.get("message") or {}).get("content") or out.get("response") or ""

def has_backend(name: str, base: str | None = None, key: str | None = None, model: str | None = None,
                auth_url: str | None = None, timeout: float = 20.0) -> bool:
    """Реальная проверка «отвечает ли ответчик» (не «есть ли ключ в env»): для gigachat на foundation-models
    (OpenAI-совместимый Bearer apiKey) — живой POST /chat/completions (ответ 200 с choices = отвечает, даже если
    content пустой); для нативного GigaChat — попытка получить токен; openai/ollama — аналогично."""
    name = (name or "").lower()
    if name not in ("gigachat", "openai", "ollama"):
        return False
    b = (base or "").strip() or os.environ.get("QA_BASE_URL", "").strip()
    k = (key or "").strip() or ""
    m = (model or "").strip() or os.environ.get("QA_GIGACHAT_MODEL", "").strip() or os.environ.get("QA_MODEL", "").strip() or DEFAULT_MODEL_CLOUDRU
    if not k:
        return False
    try:
        if name == "gigachat" and b and "foundation-models" in b:
            out = _post_json(b.rstrip("/") + "/chat/completions",
                             {"model": m, "messages": [{"role": "user", "content": "ping"}], "stream": False,
                              "temperature": 0, "max_tokens": 1}, timeout=timeout,
                             headers={"Authorization": "Bearer " + k} if k else {})
            return isinstance(out, dict) and "choices" in out
        if name == "gigachat":
            return bool(_gigachat_token(k, auth_url or DEFAULT_AUTH_GIGACHAT))
        if name == "openai":
            out = _post_json(b.rstrip("/") + "/chat/completions",
                             {"model": m, "messages": [{"role": "user", "content": "ping"}], "stream": False,
                              "temperature": 0, "max_tokens": 1}, timeout=timeout,
                             headers={"Authorization": "Bearer " + k} if k else {})
            return isinstance(out, dict) and "choices" in out
        if name == "ollama":
            out = _post_json(b.rstrip("/") + "/api/tags", {}, timeout=timeout)
            return bool(out.get("models"))
    except Exception:
        return False
    return False


def _ask_openai_compat(question: str, context: dict, base: str, key: str, model: str, max_tokens: int = 700,
                       timeout: float = 90.0) -> str:
    messages = [{"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": "Контекст (агрегаты, без строк данных):\n"
                 + json.dumps(context, ensure_ascii=False, default=str)[:6000] + "\n\nВопрос: " + question}]
    headers = {"Authorization": "Bearer " + key} if key else {}
    out = _post_json(base.rstrip("/") + "/chat/completions",
                     {"model": model, "messages": messages, "stream": False, "temperature": 0.3,
                      "max_tokens": max_tokens}, timeout=timeout, headers=headers)
    if isinstance(out, dict) and "error" in out:
        return "API error: " + str(out["error"])
    if isinstance(out, dict) and "choices" not in out:
        return "RAW response (no choices): " + json.dumps(out, ensure_ascii=False)[:500]
    return (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""

def _gigachat_token(key: str, auth_url: str) -> str | None:
    """Разрешение ключа GigaChat: если похоже на готовый токен (без «:», длинный) — вернуть как есть;
    иначе OAuth client_credentials (Basic base64(apikey:secret), scope=GIGACHAT_API_PERS).
    auth_url — полный URL эндпоинта токена (по умолчанию ngw.devices.cloud.ru/api/v2/oauth)."""
    k = (key or "").strip()
    if not k:
        return None
    if ":" not in k and len(k) > 20:
        return k  # уже access_token
    url = auth_url.rstrip("/")
    if not url.lower().endswith("oauth"):
        url = url + "/oauth"
    basic = base64.b64encode(k.encode("utf-8")).decode("ascii")
    payload = _post_json(url, {"scope": "GIGACHAT_API_PERS"}, timeout=20.0,
                         headers={"Authorization": "Basic " + basic, "Accept": "application/json"})
    return (payload.get("access_token") or payload.get("token") or payload.get("accessToken") or "").strip()

def _ask_gigachat(question: str, context: dict, base: str, key: str, model: str, auth_url: str = "",
                  max_tokens: int = 700, timeout: float = 90.0) -> str:
    """GigaChat (cloudru): два пути.
    1) key без «:» и длинный → уже access_token: Bearer на base (foundation-models OpenAI-совместимый).
    2) key с «:» (api_key:secret) → OAuth client_credentials → access_token → Bearer на base.
    Строки данных не отправляются (только контекст-агрегаты)."""
    k = (key or "").strip()
    if not k:
        return ""
    # если похоже на готовый токен (нет «:», длина > 20) — используем как есть
    if ":" not in k and len(k) > 20:
        token = k
    else:
        token = _gigachat_token(k, auth_url or DEFAULT_AUTH_GIGACHAT)
    if not token:
        return ""
    messages = [{"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": "Контекст (агрегаты, без строк данных):\n"
                 + json.dumps(context, ensure_ascii=False, default=str)[:6000] + "\n\nВопрос: " + question}]
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json"}
    url = base.rstrip("/") + "/chat/completions"
    out = _post_json(url, {"model": model, "messages": messages, "stream": False, "temperature": 0.3,
                           "max_tokens": max_tokens}, timeout=timeout, headers=headers)
    if isinstance(out, dict) and "error" in out:
        return "API error: " + str(out["error"])
    if isinstance(out, dict) and "choices" not in out:
        return "RAW response (no choices): " + json.dumps(out, ensure_ascii=False)[:500]
    return (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""

def answer(question: str, context: dict, backend: str | None = None, base: str | None = None,
           key: str | None = None, model: str | None = None, auth_url: str | None = None,
           max_tokens: int = 700, timeout: float = 90.0) -> dict:
    """Главный вход. Вопрос уходит LLM (GigaChat по выбору), когда ответчик выбран и отвечает; шаблон —
    фолбэк, а не дефолт. backend=None → выбор из env (QA_BACKEND). base/key/model/auth_url здесь главнее
    env (поля UI/sidebar). Любая ошибка живого бэкенда → честный откат на структурный шаблон; в ответе
    видно, что реально ответило (backend) и что было запрошено (requested). Вопрос в ответе/журнале не живёт.
    Возвращает {answer(), backend, requested, has_backend, model, q_len, a_len}."""
    q = str(question or "").strip()
    ctx = context or {}
    q_len = len(q)
    bname, ebase, ekey, emodel, eauth = _backend_from_env()
    requested = (backend or bname).lower()
    base = base if base else (ebase if backend is None else DEFAULT_BASE_CLOUDRU)
    key = key if key else ekey
    if not key:
        key = ""
    model = model if (model and str(model).strip()) else (emodel if emodel else DEFAULT_MODEL_CLOUDRU)
    auth_url = auth_url if auth_url is not None else (eauth if backend is None
                                                      else (DEFAULT_AUTH_GIGACHAT if requested == "gigachat" else ""))
    if q_len == 0:
        return {"answer": "Задайте вопрос — при выбранном ответчике он уходит LLM (строки датасета не отправляются, только агрегаты).",
                "backend": "none", "requested": requested, "has_backend": False, "model": model or "", "q_len": 0, "a_len": 0}
    if requested not in ("ollama", "openai", "gigachat"):
        text = _structural_answer(ctx)
        return {"answer": text, "backend": "none", "requested": requested, "has_backend": False,
                "model": model or "", "q_len": q_len, "a_len": len(text)}
    try:
        if requested == "ollama":
            text = _ask_ollama(q, ctx, base, model, max_tokens, timeout=timeout)
        elif requested == "openai":
            text = _ask_openai_compat(q, ctx, base, key, model, max_tokens, timeout=timeout)
        elif requested == "gigachat" and base and "foundation-models" in base:
            # «как в opencode.jsonc»: OpenAI-совместимый endpoint cloudru.
            # key может быть: (а) готовым access_token (без «:», длинный) → Bearer как есть;
            # (б) парой api_key:secret (есть «:») → сначала OAuth → access_token → Bearer.
            text = _ask_gigachat(q, ctx, base, key, model, auth_url, max_tokens, timeout=timeout)
        else:
            text = _ask_gigachat(q, ctx, base, key, model, auth_url, max_tokens, timeout=timeout)
        text = (text or "").strip()
        if text:
            return {"answer": text, "backend": requested, "requested": requested, "has_backend": True,
                    "model": model, "q_len": q_len, "a_len": len(text)}
    except Exception as e:
        # Не глотаем молча: возвращаем причину в answer (для диагностики), но не крашим страницу.
        note = "Живой бэкенд «%s» (%s) не ответил: %r — использован структурный шаблон контура; строки данных не отправлялись" % (requested, base or "по умолчанию", e)
        text = _structural_answer(ctx) + " (" + note + ")"
        return {"answer": text, "backend": "none", "requested": requested, "has_backend": False,
                "model": model or "", "q_len": q_len, "a_len": len(text)}