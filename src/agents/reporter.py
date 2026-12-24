"""Журнал сессии (CSV). Только агрегаты: sid, режим, шаг, params/metrics (числа/счётчики),
warning-текст. Строки датасета не пишутся никогда. Пишет logs/<sid>.csv (append)."""
import csv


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
import os
import time

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(APP_DIR))
LOG_DIR = os.path.join(ROOT_DIR, "logs")


def log_step(sid: str, mode: str, step: str, params=None, metrics=None, warning: str = "") -> str:
    """Одна строка журнала. Возвращает путь файла (app.py дописывает строку в s.journal / кнопку скачивания)."""
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{sid}.csv")
    new = not os.path.exists(path)
    ts = time.strftime("%Y-%m-%d %H:%M:%S") + _tz_suffix()
    row = {"ts": ts, "sid": sid, "mode": mode, "step": step,
           "params": "", "metrics": "", "warning": warning or ""}
    try:
        row["params"] = str(params) if params is not None else ""
    except Exception:
        row["params"] = ""
    try:
        row["metrics"] = str(metrics) if metrics is not None else ""
    except Exception:
        row["metrics"] = ""
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts", "sid", "mode", "step", "params", "metrics", "warning"])
        if new:
            w.writeheader()
        w.writerow(row)
    return path