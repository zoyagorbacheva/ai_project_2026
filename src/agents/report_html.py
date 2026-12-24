"""Красивый HTML-отчёт сессии «Разбор по горячим следам»: паспорт, EDA (агрегаты + графики
компактно), предобработка, кандидаты, метрики/лучшая/CM/важность, разборы (ваш ответ →
оценка нейронки → эталон нейронки). Только агрегаты, без строк датасета и без журнала.
Вход — словарь артефактов (собирает app.py)."""

from __future__ import annotations


def _tz_suffix() -> str:
    try:
        import time
        off = -time.timezone if not time.daylight else -time.altzone
        tzn = time.tzname[0] if (time.tzname and time.tzname[0]) else "UTC"
        if off == 0:
            tzn = "UTC"
        return f" ({tzn})"
    except Exception:
        return " (UTC)"


def _end_dot_html(t: str) -> str:
    tx = (t or "").strip()
    if not tx:
        return tx
    if tx[-1] == ".":
        return tx
    return tx.rstrip(" \t:\u2014\u2013-") + "."

import base64
import re
from datetime import datetime


def _b64(b):
    if not b:
        return ""
    try:
        return base64.b64encode(b).decode("ascii")
    except Exception:
        return ""


def _strip_opt(o: str) -> str:
    """Убирает ведущую букву варианта («A) », «б) ») из подписи опции теста (для отчёта)."""
    return re.sub(r"^[A-CА-Ва-в]\s*[).]\s*", "", o).strip()


def _img(b, alt):
    b64 = _b64(b)
    if not b64:
        return ""
    return '<div class="img"><img src="data:image/png;base64,' + b64 + '" alt="' + (alt or "") + '"></div>'


def _tbl(rows, cols=None):
    if not rows:
        return '<p class="muted">(таблица не выполнялась)</p>'
    keys = cols if cols else (list(rows[0].keys()) if rows else [])
    if not keys:
        return '<p class="muted">(пусто)</p>'
    head = "".join("<th>" + str(k) + "</th>" for k in keys)
    body = "".join("<tr>" + "".join("<td>" + str(r.get(k, "")) + "</td>" for k in keys) + "</tr>" for r in rows)
    return '<table class="grid">' + head + body + "</table>"


def _val(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        s = f"{v:.4f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    return str(v)


def _section(title, body):
    return '<section class="card"><h2>' + title + '</h2><div class="body">' + body + "</div></section>"


CSS_LINES = [
    ":root{--ink:#1f2937;--card:#ffffff;--line:#e6e9ef;--accent:#2563eb;--accent2:#7c3aed;--ok:#15803d;--mid:#b45309;--bg:#f4f6fa;--muted:#9aa5b1}",
    "@media (prefers-color-scheme:dark){:root{--ink:#e6eaf0;--card:#16202f;--line:#334155;--accent:#60a5fa;--accent2:#a78bfa;--ok:#4ade80;--mid:#fbbf24;--bg:#0e1623;--muted:#6b7684}}",
    "*{box-sizing:border-box}",
    "body{margin:0;background:linear-gradient(180deg,var(--bg),#0f172a00);color:var(--ink);font-family:-apple-system,Segoe UI,Roboto,Inter,Arial,sans-serif;line-height:1.55}",
    ".wrap{max-width:1000px;margin:0 auto;padding:30px 18px 64px}",
    ".banner{background:linear-gradient(135deg,#1d4ed8,#7c3aed);color:#fff;border-radius:18px;padding:22px 26px;margin:0 0 18px;box-shadow:0 10px 30px rgba(29,78,216,.18)}",
    ".banner h1{margin:0 0 4px;font-size:27px;letter-spacing:.2px}",
    ".banner .sub{color:#dbe6ff;font-size:13.5px;margin:0}",
    ".card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px 22px;margin:14px 0;box-shadow:0 6px 18px rgba(15,23,42,.05)}",
    "h2{margin:0 0 12px;font-size:17.5px;text-transform:uppercase;letter-spacing:.4px;color:var(--accent);border-bottom:1px solid var(--line);padding-bottom:9px}",
    "h3{font-size:14.5px;margin:2px 0 8px;color:var(--ink)}",
    ".body{margin-top:2px}",
    ".muted{color:var(--muted);font-size:13px}",
    ".gwrap{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}",
    ".scroll-x{overflow-x:auto;max-width:100%;margin:6px 0;border:1px solid var(--line);border-radius:10px;padding:6px;background:var(--card)}",
    ".scroll-x table{min-width:640px}",
    ".scroll-y{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:10px;padding:6px;background:var(--card);margin:6px 0}",
    ".body{margin-top:2px;text-align:left}",
    ".body ul,.body ol{margin:6px 0 6px 20px;padding:0}",
    ".body li{margin:3px 0;line-height:1.55}",
    "ul.lst{list-style:none;margin:4px 0;padding-left:0}",
    "ul.lst li{padding-left:16px;position:relative;margin:4px 0}",
    "ul.lst li:before{content:'·';position:absolute;left:2px;color:var(--accent);font-weight:700}",
    ".card,.banner,.wrap,.gwrap,.scroll-x,.scroll-y{box-sizing:border-box}",
    ".img{width:47%;max-width:560px;margin:0;background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:6px;box-shadow:0 2px 8px rgba(15,23,42,.04)}",
    ".img img{width:100%;border-radius:8px;display:block}",
    "table.grid{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}",
    "table.grid th,table.grid td{border:1px solid var(--line);padding:7px 11px;text-align:left;vertical-align:top}",
    "table.grid th{background:var(--bg);font-weight:600;color:var(--ink)}",
    ".note{background:var(--bg);border-left:3px solid var(--accent);padding:10px 14px;border-radius:0 10px 10px 0;font-size:14px;margin:9px 0}",
    ".tag{display:inline-block;background:var(--accent);color:#fff;border-radius:20px;padding:2px 11px;font-size:12px;font-weight:600;margin-right:6px;letter-spacing:.2px}",
    ".rfcard{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin:12px 0;box-shadow:0 3px 10px rgba(15,23,42,.04)}",
    ".verdict{font-size:15px;font-weight:700;margin:2px 4px 8px}",
    ".ok{color:var(--ok)}.mid{color:var(--mid)}",
    ".ans{border-left:4px solid var(--accent2);padding:4px 0}",
    ".ans .lbl{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;color:var(--accent2);margin:6px 0 4px}",
    ".ans .txt{font-size:14.5px;background:var(--bg);padding:10px 13px;border-radius:8px;margin-top:4px}",
    ".how{border-left:4px solid var(--ok);padding:4px 0;margin-top:8px}",
    ".how .lbl{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;color:var(--ok);margin:6px 0 4px}",
    ".how .txt{font-size:14.5px;background:var(--bg);padding:10px 13px;border-radius:8px;margin-top:4px}",
    ".kvrow{display:flex;gap:14px;flex-wrap:wrap;font-size:13.5px;margin:4px 0}",
    ".kvrow b{min-width:170px;color:var(--accent);font-weight:600}",
]
CSS = "\n".join(CSS_LINES)


def _wrap_scroll(content):
    if not content or content.startswith("<p"):
        return content
    return '<div class="scroll-x">' + content + "</div>"


def _df_rows(df):
    if df is None:
        return []
    try:
        import pandas as pd
        if isinstance(df, pd.DataFrame):
            return [dict(row) for _, row in df.reset_index().iterrows()]
    except Exception:
        pass
    return []


def build_report(ctx):
    now = datetime.now().strftime("%d.%m.%Y %H:%M") + _tz_suffix()
    sid = ctx.get("sid") or "—"
    mode = ctx.get("mode") or "—"
    case = ctx.get("case") or "демо"
    student_name = ctx.get("student_name") or ""
    target = ctx.get("target") or "—"
    task = ctx.get("task") or "classification"
    task_label = {"clustering": "кластеризация", "regression": "регрессия"}.get(task, "классификация")

    banner_title = "Отчёт сессии"
    if student_name:
        banner_title = f"Отчёт · {student_name}"
    banner_sub = f"сеанс {sid} · режим «{mode}» · цель «{target}» · задача: {task_label} · собран {now} · агрегаты, без строк датасета"

    prof = ctx.get("profile_lines") or []
    prof_html = ("<ul class='lst'>" + "".join("<li>" + str(ln) + "</li>" for ln in prof) + "</ul>") if prof else '<p class="muted">(шаг 1 не выполнялся)</p>'
    stop = ctx.get("stop_reason") or ""
    stop_html = '<div class="note">' + stop + "</div>" if stop else ""

    counts = ctx.get("counts") or {}
    counts_html = _tbl([{"класс": k, "count": v} for k, v in counts.items()]) if counts else '<p class="muted">(цель не выбрана)</p>'
    corr = ctx.get("corr")
    corr_html = _tbl(_df_rows(corr), list(corr.columns) if corr is not None else None) if corr is not None else '<p class="muted">(корреляции не считались)</p>'
    corr_top_html = ""
    if corr is not None and target and target in corr.columns:
        try:
            ser = corr.drop(columns=[target], errors="ignore").loc[target].dropna() if target in corr.index else None
            if ser is not None:
                ser = ser.reindex(ser.abs().sort_values(ascending=False).index)[:5]
                corr_top_html = '<div class="note"><b>Самые сильные корреляции с целью:</b><ul class="lst">' + "".join(f"<li>{c}: {v:+.2f}</li>" for c, v in ser.items()) + "</ul></div>"
        except Exception:
            corr_top_html = ""
    assoc = ctx.get("assoc")
    assoc_html = _tbl(_df_rows(assoc)) if assoc is not None else '<p class="muted">(матрица связи не строилась)</p>'
    assoc_top_html = ""
    if assoc is not None and target and target in assoc.columns:
        try:
            row = assoc[target]
            items = [(c, float(v)) for c, v in row.items() if c != target and pd.notna(v)]
            items.sort(key=lambda x: -abs(x[1]))
            assoc_top_html = '<div class="note"><b>Самые сильные связи с целью (матрица, |r|/V/η):</b><ul class="lst">' + "".join(f"<li>{c}: {abs(v):.2f}</li>" for c, v in items[:5]) + "</ul></div>"
        except Exception:
            assoc_top_html = ""
    assoc_pairs_html = ""
    if assoc is not None:
        try:
            cols = list(assoc.columns)
            t = target if target in cols else None
            pairs = []
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    a, b = cols[i], cols[j]
                    if t and (a == t or b == t):
                        continue
                    v = float(assoc.at[a, b]) if a in assoc.index and b in assoc.columns else float("nan")
                    if pd.notna(v):
                        pairs.append((f"{a} ↔ {b}", abs(v)))
            pairs.sort(key=lambda x: -x[1])
            assoc_pairs_html = '<div class="note"><b>Самые сильные связи (любые два признака, матрица, |r|/V/η):</b><ul class="lst">' + "".join(f"<li>{p}: {v:.2f}</li>" for p, v in pairs[:8]) + "</ul></div>"
        except Exception:
            assoc_pairs_html = ""
    corr_pairs_html = ""
    if corr is not None:
        try:
            cols = list(corr.columns)
            t = target if target in cols else None
            pairs = []
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    a, b = cols[i], cols[j]
                    if t and (a == t or b == t):
                        continue
                    v = float(corr.at[a, b]) if a in corr.index and b in corr.columns else float("nan")
                    if pd.notna(v):
                        pairs.append((f"{a} ↔ {b}", abs(v)))
            pairs.sort(key=lambda x: -x[1])
            corr_pairs_html = '<div class="note"><b>Самые сильные корреляции (любые два признака):</b><ul class="lst">' + "".join(f"<li>{p}: {v:.2f}</li>" for p, v in pairs[:6]) + "</ul></div>"
        except Exception:
            corr_pairs_html = ""
    eda_parts = (_img(ctx.get("png_dist"), "распределение цели") if task != "regression" else "")
    eda_parts += (_img(ctx.get("png_corr"), "корреляции") + _img(ctx.get("png_assoc"), "матрица связи")
                  + _img(ctx.get("png_scatter"), "scatter") + _img(ctx.get("png_box"), "box по классам"))
    eda_png = '<div class="gwrap">' + eda_parts + "</div>" if eda_parts.strip() else '<p class="muted">(графики шага 2 не выполнялись)</p>'
    if corr is None and (ctx.get("png_corr") or ctx.get("png_dist") or ctx.get("png_assoc")):
        corr_html = '<p class="muted">(корреляции не считались — нажмите «Шаг 2 · EDA»)</p>'
    if assoc is None and (ctx.get("png_assoc") or ctx.get("png_dist") or ctx.get("png_corr")):
        assoc_html = '<p class="muted">(матрица связи не строилась — нажмите «Шаг 2 · EDA»)</p>'

    pre = ctx.get("preproc") or {}
    dropped = pre.get("dropped_cat")
    dropped_txt = ", ".join(dropped) if isinstance(dropped, (list, tuple)) else (dropped or "нет")
    pre_html = (
        "<div class='kvrow'><b>Задача</b><span>" + task_label + " (по целевой переменной)</span></div>"
        "<div class='kvrow'><b>Фич после OneHot+Scaler</b><span>" + _val(pre.get("n_features"))
        + " (num " + _val(pre.get("num_cols_count")) + " + дамми " + _val(pre.get("dummy_count")) + ")</span></div>"
        "<div class='kvrow'><b>Отброшено категорий &gt;15</b><span>" + dropped_txt + "</span></div>"
        + ("<div class='kvrow'><b>Классы / split</b><span>" + _val(pre.get("classes")) + " · 70/30, seed=42</span></div>"
           if task == "classification" else
           "<div class='kvrow'><b>Split</b><span>70/30, seed=42</span></div>")
    )
    warns = pre.get("warnings")
    if warns:
        pre_html += '<div class="note">Предупреждения: ' + "; ".join(warns) + "</div>"

    cands = ctx.get("candidates") or []
    cand_html = "".join('<div class="note"><b>' + str(c.get("name")) + "</b> — " + str(c.get("why") or "") + "</div>" for c in cands) \
        if cands else '<p class="muted">(шаг 4 не выполнялся)</p>'

    results = ctx.get("results") or []
    rows = []
    for r in results:
        m = r.get("metrics") or {}
        row = {"модель": r.get("name"), "сек": _val(r.get("sec"))}
        for k, v in m.items():
            if k != "sec":
                row[k] = _val(v)
        rows.append(row)
    metric_key = {"clustering": "silhouette", "regression": "r2"}.get(task, "f1")
    best_i = ctx.get("best_i")
    best_html = '<p class="muted">(шаг 5 не выполнялся)</p>'
    cm_html = ""
    if rows:
        bn = results[best_i]["name"] if best_i is not None and best_i < len(results) else "—"
        bm = (results[best_i].get("metrics") or {}).get(metric_key) if best_i is not None and best_i < len(results) else None
        best_html = ('<div class="note"><span class="tag">лучшая</span><b>' + str(bn) + "</b> — " + metric_key + " = "
                     + _val(bm) + " (порядок фиксирован, на том же CSV воспроизводим)</div>")
        kex = ctx.get("k_explain") or ""
        if kex:
            best_html += '<div class="note">' + kex + "</div>"
        cm_png = _img(ctx.get("png_cm"), "confusion matrix — лучшая (тест)") if task == "classification" else ""
        imp_png = _img(ctx.get("png_imp"), "важность признаков (топ-12, «Наставник»)")
        if cm_png or imp_png:
            cm_html = '<div class="gwrap">' + cm_png + imp_png + "</div>"

    #  Шаг 6 · график анализа по типу задачи (в цвете, из сессии; кластеризация — без цели, PCA по X_train)
    ac_clust = ctx.get("ac_clust_pca")
    ac_resid = ctx.get("ac_resid")
    ac_clf = ctx.get("ac_clf_pca")
    ac_html = ""
    if task == "clustering" and ac_clust:
        ac_html = ('<section class="card"><h2>6 · Кластеры в PCA(2) — цвет = кластер (цели нет, без неё)</h2><div class="body">'
                   + _img(ac_clust, "кластеры лучшей модели в PCA(2)") + "</div></section>")
    elif task == "regression" and ac_resid:
        ac_html = ('<section class="card"><h2>6 · Остатки vs предсказание (лучшая модель)</h2><div class="body">'
                   + _img(ac_resid, "остатки vs предсказание") + "</div></section>")
    elif ac_clf:
        ac_html = ('<section class="card"><h2>6 · PCA(2) теста: истинный vs предсказанный класс</h2><div class="body">'
                   + _img(ac_clf, "PCA(2) теста — где модель путает классы") + "</div></section>")
    elif ac_clust or ac_resid or ac_clf:
        shown = ac_clust or ac_resid or ac_clf
        ac_html = ('<section class="card"><h2>6 · График анализа (по типу задачи)</h2><div class="body">'
                   + _img(shown, "график анализа") + "</div></section>")

    refl = ctx.get("reflect_results") or {}
    labels = {"profile": "1 · Профиль", "eda": "2 · EDA", "preprocess()": "3 · Предобработка",
              "select": "4 · Выбор моделей", "evaluate": "5 · Обучение и оценка", "compare": "6 · Сравнение"}
    refl_html = ""
    for step in ("profile", "eda", "preprocess()", "select", "evaluate", "compare"):
        res = refl.get(step)
        if not res or not isinstance(res, dict):
            continue
        ok = res.get("ok")
        if ok is True:
            verb = '<span class="ok"> верно</span>'
        elif ok is False:
            verb = '<span class="mid"> не совсем</span>'
        else:
            verb = '<span class="muted">без оценки</span>'
        fb = _end_dot_html(res.get("feedback") or "")
        ans = res.get("answer") or ""
        how = _end_dot_html(res.get("how") or "")
        block = ('<div class="rfcard"><h3>' + labels.get(step, step) + "</h3>"
                 + '<div class="ans"><div class="lbl">Ваш разбор</div><div class="txt">'
                 + (ans.replace("\n", "<br>") if ans else "(без текста)") + "</div></div>"
                 + '<div class="verdict">Оценка нейронки: ' + verb + "</div>"
                 + '<div class="note">' + fb + "</div>")
        if how:
            block += ('<div class="how"><div class="lbl">Эталон нейронки — как нужно было ответить на тот же вопрос</div>'
                      '<div class="txt">' + how.replace("\n", "<br>") + "</div></div>")
        block += "</div>"
        refl_html += block
    if not refl_html:
        refl_html = ('<p class="muted">(разборов пока нет — запишите разбор после каждого шага: ваш ответ, оценка нейронки '
                     'и эталон попадут сюда. У шага 4 разбора нет — он не требуется.)</p>')

    #  История чата (включается кнопкой в сайдбаре/разделе «Работа с данными») 
    chat_history = ctx.get("chat_history") or []
    chat_html = ""
    if chat_history:
        chat_lines = []
        for m in chat_history[-20:]:
            role = "Пользователь" if str(m.get("role")) == "user" else "Ассистент"
            txt = _val(m.get("text") or "")
            chat_lines.append('<div class="note"><b>' + role + ':</b> ' + txt + '</div>')
        chat_html = _section(" История чата", "".join(chat_lines))

    #  Полный тест (включается кнопкой в сайдбаре/разделе «Работа с данными») 
    test = ctx.get("test") or {}
    test_html = ""
    tparts = []
    qs = test.get("questions") or []
    if qs:
        tparts.append('<div class="note"><b>Часть 1 · По вашей сессии (вопросы и ответы):</b></div>')
        for i, q in enumerate(qs):
            tparts.append('<div class="kvrow"><b>' + str(i + 1) + '.</b> ' + _val(q.get("q") or "") + '</div>'
                          + '<div class="kvrow" style="margin-left:18px;">' + _val(q.get("a") or "(пусто)") + '</div>')
    mqs = test.get("mc_questions") or []
    if mqs:
        tparts.append('<div class="note"><b>Часть 2 · Теория (вопросы / варианты без букв / выбранный / балл):</b></div>')
        for i, mq in enumerate(mqs):
            opts = [_strip_opt(o) for o in (mq.get("options") or [])]
            tparts.append('<div class="kvrow"><b>' + str(i + 6) + '.</b> ' + _val(mq.get("q") or "") + '</div>'
                          + '<div class="kvrow" style="margin-left:18px;">[' + " | ".join(opts) + '] → ' + _val(mq.get("choice") or "—")
                          + ' · ' + _val(mq.get("score")) + '/5</div>')
    tot = test.get("total"); mx = test.get("max_score")
    if tot is not None and mx is not None:
        tparts.append('<div class="note"><b>Итог теста:</b> ' + str(tot) + '/' + str(mx) + '</div>')
    if tparts:
        test_html = _section(" Тест (полностью)", "".join(tparts))

    body = (
        _section("1 · Паспорт данных (шаг 1)", prof_html + stop_html)
        + _section("2 · EDA: цель, корреляции, матрица связи, графики (шаг 2)",
                   ("<div>Распределение цели:</div>" + counts_html if task != "regression" else "")
                   + "<div>Корреляции (числовые):</div>" + _wrap_scroll(corr_html) + corr_pairs_html + corr_top_html
                   + "<div>Матрица связи (|r| / V / η, шкала 0..1):</div>" + _wrap_scroll(assoc_html) + assoc_pairs_html + assoc_top_html + eda_png)
        + _section("3 · Предобработка (шаг 3)", pre_html)
        + _section("4 · Кандидаты (шаг 4)", cand_html)
        + _section(("5–6 · Метрики, лучшая модель, confusion matrix, важность (шаги 5–6)"
                      if task == "classification" else "5–6 · Метрики, лучшая модель, важность (шаги 5–6)"),
                     _tbl(rows) + best_html + cm_html)
        + _section(" Разборы по горячим следам — ваш ответ → оценка нейронки → эталон нейронки", refl_html)
        + chat_html + test_html + ac_html
    )

    return ("<!DOCTYPE html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>" + banner_title + "</title><style>" + CSS + "</style></head>"
            "<body><div class=\"wrap\"><div class=\"banner\"><h1>" + banner_title + "</h1>"
            "<p class=\"sub\">" + banner_sub + "</p></div>"
            + body + "</div></body></html>")
