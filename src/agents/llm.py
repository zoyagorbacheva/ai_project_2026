"""Тонкая обёртка вопрос→ответ над agents/qa.py (единый путь GigaChat: OpenAI-совместимый
foundation-models cloudru, как opencode.jsonc, с фолбэком на нативный OAuth и на структурный шаблон). Один источник правды — qa.answer: ключ (env/secrets/opencode.jsonc), роутинг, (наружу только агрегаты), фолбэк. Модуль оставлен для совместимости (teacher.explain_llm).
"""
import os

from agents import qa

def has_key() -> bool:
    return bool(qa._find_key or os.environ.get("QA_GIGACHAT_KEY") or os.environ.get("QA_KEY"))

def _resolve(base_url: str | None = None, model: str | None = None):
    base = (base_url or os.environ.get("QA_BASE_URL") or os.environ.get("QA_GIGACHAT_URL")
            or "https://foundation-models.api.cloud.ru/v1")
    model = (model or os.environ.get("QA_GIGACHAT_MODEL") or os.environ.get("QA_MODEL")
             or "GigaChat/GigaChat-4-708B-A41")
    key = os.environ.get("QA_GIGACHAT_KEY") or os.environ.get("QA_KEY") or (qa._find_key or "")
    return base, model, key

def chat(messages: list[dict], base_url: str | None = None, model: str | None = None,
         temperature: float = 0.0, timeout: int = 180) -> str:
    """Совместимость OpenAI-формата: последний user-message → qa.answer (gigachat если есть ключ)."""
    question = ""
    for m in reversed(messages or []):
        if m.get("role") == "user":
            question = str(m.get("content") or "")
            break
    ctx = {"system": next((str(m.get("content") or "") for m in (messages or []) if m.get("role") == "system"), "")}
    base, model, key = _resolve(base_url, model)
    res = qa.answer(question, ctx, backend="gigachat" if key else "none", base=base, key=key, model=model)
    text = (res.get("answer") or "").strip()
    if not text:
        raise RuntimeError("GigaChat не ответил (нет ключа/сеть/таймаут) — структурный шаблон контура.")
    return text

def ask(question: str, ctx: dict | None = None, mode: str = "Ученик") -> str:
    """Вопрос про данные + агрегированный контекст. Любая ошибка → исключение (в app.py ловится в st.error)."""
    ctx = dict(ctx or {})
    ctx.setdefault("mode", mode)
    base, model, key = _resolve()
    res = qa.answer(str(question or "").strip(), ctx, backend="gigachat" if key else "none",
                    base=base, key=key, model=model)
    text = (res.get("answer") or "").strip()
    if not text:
        raise RuntimeError("GigaChat не ответил — структурный шаблон контура (проверьте ключ QA_GIGACHAT_KEY / opencode.jsonc).")
    return text