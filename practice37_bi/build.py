"""Практика 3.7 · BI-трек в Tableau · набор N: данные .hyper + черновая книга .twb.

Запуск из корня проекта: .venv\\Scripts\\python.exe practice37_bi\\build.py
Источник: practice37_ml/team_out (пересчёт модели скриптом team_analysis.py).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "a2a3_tableau"))
sys.stdout.reconfigure(encoding="utf-8")
import prepare as hyp  # noqa: E402  (to_hyper; модуль при импорте пересобирает данные A2/A3 — это безопасно)
from build_twb import F, ds, sheet, dashboard, workbook  # noqa: E402

N = "2"
TO = ROOT / "practice37_ml/team_out"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
hyp.OUT = OUT  # писать .hyper сюда

cards = pd.read_csv(TO / f"team{N}_cards.csv", sep=";")
shap = pd.read_csv(TO / f"team{N}_shap.csv", sep=";")
imp = pd.read_csv(TO / "importance.csv", sep=";")
raw_cols = set(pd.read_parquet(ROOT / "practice37_ml/course_pack/cards_raw.parquet").columns)

cards["Карточка"] = cards.EntityId.astype(str) + " · " + cards.outcome
cards["Решение модели"] = np.where(cards.proba >= 0.019259, "Инцидент", "Легитимно")
cards["Аналитик"] = np.where(cards.y_true == 1, "Инцидент", "False Positive")
cards["Порог"] = 0.019259
cards["Проверка аддитивности"] = cards.additivity
c_out = cards[["Карточка", "EntityId", "outcome", "proba", "raw_score", "base", "Порог", "Решение модели", "Аналитик",
               "top10_sum", "tail_sum", "Проверка аддитивности", "Наименование", "Пиктограмма IRP", "Критичность",
               "Hostname атакующего", "Hostname Цели", "Создан"]].rename(columns={
    "proba": "p", "raw_score": "z", "top10_sum": "Сумма топ-10", "tail_sum": "Хвост"})
hyp.to_hyper(c_out, f"team{N}_cards")

s = shap.copy()
top = s[s["rank"] <= 10].copy()
tail = s[s["rank"] > 10].groupby(["EntityId", "outcome"]).shap.sum().reset_index()
tail["rank"], tail["field"] = 11, "хвост (63 признака)"
s2 = pd.concat([top, tail])
s2["Карточка"] = s2.EntityId.astype(str) + " · " + s2.outcome
s2["Направление"] = np.where(s2.shap > 0, "к инциденту", "к легитимно")
s2["Тип признака"] = np.where(s2.field.isin(raw_cols), "поле карточки",
                             np.where(s2["rank"] == 11, "хвост", "сконструирован (engineered)"))
s2["Признак"] = np.where(s2["Тип признака"] == "сконструирован (engineered)", s2.field + " ⚙", s2.field)
s2 = s2.rename(columns={"rank": "Ранг", "shap": "Вклад"})[["Карточка", "EntityId", "outcome", "Ранг", "Признак", "Вклад",
                                                            "Направление", "Тип признака"]]
hyp.to_hyper(s2, f"team{N}_shap")

il = imp.melt(id_vars=["field"], value_vars=["practice", "test"], var_name="Срез", value_name="Средний |вклад|")
il = il.merge(imp[["field", "rank_practice"]], on="field")
il = il[il.rank_practice <= 10].rename(columns={"field": "Признак", "rank_practice": "Ранг practice"})
hyp.to_hyper(il, "importance")

# ---- книга ----
C, S, I = "federated.t2cards", "federated.t2shap", "federated.t2imp"
f = {
    "card": F("Карточка", "string", "dimension", "nominal"),
    "p": F("p", "real", "measure", "quantitative", "Sum"),
    "z": F("z", "real", "measure", "quantitative", "Sum"),
    "thr": F("Порог", "real", "measure", "quantitative", "Avg"),
    "dec": F("Решение модели", "string", "dimension", "nominal"),
    "an": F("Аналитик", "string", "dimension", "nominal"),
    "out": F("outcome", "string", "dimension", "nominal"),
    "rank": F("Ранг", "integer", "dimension", "ordinal", "None"),
    "feat": F("Признак", "string", "dimension", "nominal"),
    "val": F("Вклад", "real", "measure", "quantitative", "Sum"),
    "dir": F("Направление", "string", "dimension", "nominal"),
    "slice": F("Срез", "string", "dimension", "nominal"),
    "imp": F("Средний |вклад|", "real", "measure", "quantitative", "Sum"),
    "rp": F("Ранг practice", "integer", "dimension", "ordinal", "None"),
}
sheets = [
    sheet("1 Карточка и решение", C, "Bar", rows=[f["card"]], cols=[f["p"]], enc=[("color", f["out"]), ("text", f["p"])]),
    sheet("2 Почему так", S, "Bar", rows=[f["card"], f["rank"], f["feat"]], cols=[f["val"]], enc=[("color", f["dir"])]),
    sheet("3 Важность и эволюция", I, "Bar", rows=[f["rp"], f["feat"]], cols=[f["imp"]], enc=[("color", f["slice"])]),
]
dash = dashboard(f"Практика 3.7 · набор {N}", [
    ("1 Карточка и решение", 0, 0, 40000, 45000),
    ("3 Важность и эволюция", 0, 45000, 40000, 55000),
    ("2 Почему так", 40000, 0, 60000, 100000),
])
workbook(OUT / f"practice37_team{N}.twb",
         [ds(C, OUT / f"team{N}_cards.hyper"), ds(S, OUT / f"team{N}_shap.hyper"), ds(I, OUT / "importance.hyper")],
         sheets, [dash])
