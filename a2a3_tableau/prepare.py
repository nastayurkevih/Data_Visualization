"""A2/A3 для Tableau: таблицы .hyper (+CSV) в a2a3_tableau/out.

Берёт уже подготовленные данные Taipy-приложения (taipy_app/data, см. taipy_app/prepare.py).
  a2_predictions  — размеченные прогнозы модели wlarf-dec-jun-v3 (A2), порог задаётся параметром в Tableau
  a2_sweep        — кривая порога (длинный формат: порог × метрика)
  a3_importance   — средний |SHAP| по признакам, productive, топ-15 (A3, поток)
  a3_groups       — средний |SHAP| топ-15 признаков × критичность (A3, группы)
  a3_cases        — вклады для 3 разобранных карточек (A3, одна карточка)
  a3_card_shap    — топ-10 вкладов + «остальные» для всех карточек productive (для своего выбора карточки)
  a3_drift        — доля «инцидентов» у модели и по факту по месяцам
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tableauhyperapi import (HyperProcess, Telemetry, Connection, CreateMode, TableDefinition,
                             SqlType, Inserter, TableName)

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "taipy_app/data"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

FEAT_RU = {
    "Создан": "Время создания (час, день нед.)", "event_age_days": "Возраст события, дн.", "create_lag_s": "Задержка SIEM→SOAR, с",
    "event_duration_s": "Длительность события, с", "Hostname атакующего": "Хост-источник", "Hostname Цели": "Хост-цель",
    "freq_Наименование": "Частота правила", "Команда": "Команда (текст)", "src_is_private": "Источник — внутренний IP",
    "len_Значение Инцидента (группировка)": "Число значений в инциденте", "Алерт": "Текст алерта", "dst": "Адрес назначения",
    "Наименование": "Правило корреляции", "cmd_entropy": "Энтропия команды", "Организация": "Организация",
    "object.name": "Имя объекта", "src": "Адрес источника", "Конвейер SIEM": "Конвейер SIEM", "CMDLINE": "Командная строка",
}
DOUBT = {"Создан", "event_age_days", "create_lag_s", "Организация"}
ru = lambda f: FEAT_RU.get(f, f)


def to_hyper(frame, name):
    frame.to_csv(OUT / f"{name}.csv", sep=";", index=False, encoding="utf-8-sig")

    def st(s):
        if pd.api.types.is_datetime64_any_dtype(s):
            return SqlType.timestamp()
        if pd.api.types.is_integer_dtype(s):
            return SqlType.big_int()
        if pd.api.types.is_float_dtype(s):
            return SqlType.double()
        return SqlType.text()
    tdef = TableDefinition(TableName("Extract", "Extract"), [TableDefinition.Column(c, st(frame[c])) for c in frame.columns])
    rows = frame.astype(object).where(frame.notna(), None)
    rows = [[v.to_pydatetime() if isinstance(v, pd.Timestamp) else (float(v) if isinstance(v, np.floating) else
             (int(v) if isinstance(v, np.integer) else v)) for v in r] for r in rows.itertuples(index=False, name=None)]
    with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU) as hp:
        with Connection(hp.endpoint, str(OUT / f"{name}.hyper"), CreateMode.CREATE_AND_REPLACE) as con:
            con.catalog.create_schema("Extract")
            con.catalog.create_table(tdef)
            with Inserter(con, tdef) as ins:
                ins.add_rows(rows)
                ins.execute()
    print(name, frame.shape)


# ---------------- A2 ----------------
a2 = pd.read_parquet(SRC / "a2_predictions.parquet")
lab = a2[a2.y.isin([0, 1])].copy()
lab["y"] = lab["y"].astype("int64")
lab = lab.rename(columns={"incident_id": "ID", "ts": "Время прогноза", "week": "Неделя", "proba": "Оценка модели",
                          "verdict": "Вердикт", "crit": "Критичность", "irp": "Категория IRP", "rule": "Правило",
                          "latency_s": "Задержка, с"})
lab = lab[["ID", "Время прогноза", "Неделя", "y", "Оценка модели", "Вердикт", "Критичность", "Категория IRP", "Правило", "Задержка, с"]]
to_hyper(lab, "a2_predictions")

rows = []
pos = lab.y == 1
for t in np.round(np.arange(0.02, 0.96, 0.01), 2):
    p = lab["Оценка модели"] >= t
    rows += [(float(t), "Доля пропущенных инцидентов", float((pos & ~p).sum() / pos.sum())),
             (float(t), "Доля карточек на проверку аналитику", float(p.mean())),
             (float(t), "Точность тревог", float((pos & p).sum() / max(p.sum(), 1)))]
to_hyper(pd.DataFrame(rows, columns=["Порог", "Метрика", "Значение"]), "a2_sweep")

# ---------------- A3 ----------------
sh = pd.read_parquet(SRC / "a3_shap.parquet")
sc = pd.read_parquet(SRC / "a3_scores.parquet")
prod = sh[sh.split == "productive"].copy()
prod["a"] = prod.shap.abs()

imp = prod.groupby("source_column").agg(mean_abs=("a", "mean"), share_up=("shap", lambda s: (s > 0).mean())).reset_index()
imp = imp.sort_values("mean_abs", ascending=False).head(15).reset_index(drop=True)
imp["Ранг"] = np.arange(1, len(imp) + 1)
imp["Признак"] = imp.source_column.map(ru)
imp["Под сомнением"] = np.where(imp.source_column.isin(DOUBT), "Под сомнением", "Обычный")
imp = imp.rename(columns={"mean_abs": "Средний |вклад|", "share_up": "Доля «к инциденту»"})
to_hyper(imp[["Ранг", "Признак", "Средний |вклад|", "Доля «к инциденту»", "Под сомнением"]], "a3_importance")

top = imp.set_index(imp.columns[0] if False else "Признак")
keep = set(imp.Признак)
grp = prod.merge(sc[sc.split == "productive"][["entity_id", "criticality"]], on="entity_id")
grp["Признак"] = grp.source_column.map(ru)
grp = grp[grp.Признак.isin(keep)]
g = grp.groupby(["Признак", "criticality"]).a.mean().reset_index().rename(columns={"criticality": "Критичность", "a": "Средний |вклад|"})
g = g.merge(imp[["Признак", "Ранг"]], on="Признак")
to_hyper(g, "a3_groups")

CASES = {520456: "✔ 520456 — подтверждается (команда)", 541125: "⚠ 541125 — время → ложная тревога",
         538620: "⚠ 538620 — время → пропуск инцидента"}


def card_rows(eid):
    s = prod[prod.entity_id == eid].sort_values("a", ascending=False)
    top10 = s.head(10)
    out = pd.DataFrame({"entity_id": eid, "Признак": top10.source_column.map(ru), "Вклад": top10.shap.astype(float),
                        "Порядок": np.arange(1, len(top10) + 1)})
    rest = pd.DataFrame({"entity_id": [eid], "Признак": ["Остальные признаки"], "Вклад": [float(s.shap.iloc[10:].sum())], "Порядок": [11]})
    return pd.concat([out, rest])


cases = pd.concat([card_rows(e) for e in CASES])
cases["Случай"] = cases.entity_id.map(CASES)
cases["Направление"] = np.where(cases["Вклад"] > 0, "К «инциденту»", "К «ложному»")
cases = cases.merge(sc[["entity_id", "score", "verdict"]].drop_duplicates("entity_id"), on="entity_id", how="left")
cases = cases.rename(columns={"score": "Оценка модели", "verdict": "Вердикт аналитика"})
to_hyper(cases, "a3_cases")

# все карточки productive: топ-10 + остальные (для выбора любой карточки фильтром ID)
prod["r"] = prod.groupby("entity_id").a.rank(ascending=False, method="first")
t10 = prod[prod.r <= 10]
allc = pd.DataFrame({"entity_id": t10.entity_id, "Признак": t10.source_column.map(ru), "Вклад": t10.shap.astype(float),
                     "Порядок": t10.r.astype("int64")})
rest = prod[prod.r > 10].groupby("entity_id").shap.sum().reset_index().rename(columns={"shap": "Вклад"})
rest["Признак"] = "Остальные признаки"; rest["Порядок"] = 11; rest["Вклад"] = rest["Вклад"].astype(float)
allc = pd.concat([allc, rest]).merge(sc[sc.split == "productive"][["entity_id", "score", "base", "verdict", "criticality"]], on="entity_id")
allc = allc.rename(columns={"entity_id": "ID карточки", "score": "Оценка модели", "base": "База", "verdict": "Вердикт аналитика",
                            "criticality": "Критичность"})
to_hyper(allc, "a3_card_shap")

s = sc[sc.split == "productive"].copy()
s["Месяц"] = pd.to_datetime(s.created).dt.tz_localize(None).dt.to_period("M").astype(str)
d = s.groupby("Месяц").agg(n=("y_pred", "size"), pred=("y_pred", "mean"), real=("y", "mean")).reset_index()
d = d[d.n > 100]
drift = pd.concat([d.assign(Метрика="Модель: «инцидент»", Доля=d.pred), d.assign(Метрика="Факт: реальный инцидент", Доля=d.real)])
to_hyper(drift[["Месяц", "Метрика", "Доля"]], "a3_drift")
