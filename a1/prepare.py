"""A1: подготовка данных для Tableau.

Выход (папка a1/out):
  a1_cards.hyper / a1_cards.csv   — одна строка = одна карточка, компактный набор полей
  a1_rules.hyper / a1_rules.csv   — одна строка = одно правило корреляции (для scatter и Парето)
  a1_numbers.txt                  — ключевые числа для текстов дашборда
CSV: разделитель ';', UTF-8 с BOM (для Excel/Tableau в русской локали).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tableauhyperapi import (HyperProcess, Telemetry, Connection, CreateMode,
                             TableDefinition, SqlType, Inserter, TableName)

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "Dataset/задание1 датасет карточек сок +календарь/iavd_incidents_raw_target.parquet"
OUT = ROOT / "a1/out"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(SRC, columns=[
    "EntityId", "Создан", "Вердикт", "Критичность", "Наименование", "Источник инцидента",
    "Группа устранения", "Пиктограмма IRP", "Дата взятия в работу", "Дата закрытия (факт)",
    "SLA по взятию в работу Атаки", "SLA просрочен (взятие в работу)"])

created = df["Создан"].dt.tz_convert("Europe/Moscow")
VERDICT_GROUP = {"False Positive": "Ложное срабатывание (FP)", "Решён": "Реальный инцидент (Решён)",
                 "Не указан": "Без вердикта", "Дубликат": "Дубликат"}
take_min = (df["Дата взятия в работу"] - df["Создан"]).dt.total_seconds() / 60
close_min = (df["Дата закрытия (факт)"] - df["Создан"]).dt.total_seconds() / 60
# отрицательные интервалы (до ~1 ч) — рассинхрон часов систем; не исправляем, а помечаем пропуском
take_min = take_min.where(take_min >= 0)
close_min = close_min.where(close_min >= 0)
sla_flag = df["SLA просрочен (взятие в работу)"].map({"True": "Просрочен", "False": "В срок"})

cards = pd.DataFrame({
    "EntityId": df["EntityId"].astype("int64"),
    "Создан (МСК)": created.dt.tz_localize(None),
    "Дата": created.dt.tz_localize(None).dt.normalize(),
    "Час": created.dt.hour.astype("int64"),
    "День недели №": (created.dt.dayofweek + 1).astype("int64"),
    "Вердикт": df["Вердикт"].fillna("—"),
    "Группа вердикта": df["Вердикт"].map(VERDICT_GROUP).fillna("Прочее"),
    "Критичность": df["Критичность"].fillna("Отсутствует"),
    "Правило": df["Наименование"].fillna("—"),
    "Источник": df["Источник инцидента"].fillna("—"),
    "Линия": df["Группа устранения"].fillna("—"),
    "Категория IRP": df["Пиктограмма IRP"].fillna("—"),
    "Минут до взятия": take_min,
    "Минут до закрытия": close_min,
    "SLA взятия, мин": df["SLA по взятию в работу Атаки"] / 60000,  # поле в миллисекундах
    "SLA взятия": sla_flag.fillna("Нет данных"),
    "is_FP": (df["Вердикт"] == "False Positive").astype("int64"),
    "is_TP": (df["Вердикт"] == "Решён").astype("int64"),
})
WD = {1: "Пн", 2: "Вт", 3: "Ср", 4: "Чт", 5: "Пт", 6: "Сб", 7: "Вс"}
cards["День недели"] = cards["День недели №"].map(WD)

rules = (cards.groupby("Правило")
         .agg(Карточек=("EntityId", "size"), FP=("is_FP", "sum"), Решён=("is_TP", "sum"),
              Без_вердикта=("Группа вердикта", lambda s: (s == "Без вердикта").sum()))
         .reset_index())
rules["Доля FP"] = rules["FP"] / rules["Карточек"]
rules["Доля Решён"] = rules["Решён"] / rules["Карточек"]
rules = rules.sort_values("FP", ascending=False).reset_index(drop=True)
rules["Ранг по FP"] = np.arange(1, len(rules) + 1)
rules["Накопленная доля FP"] = rules["FP"].cumsum() / rules["FP"].sum()


def quadrant(r):
    if r["Карточек"] < 500:
        return "Мелкие правила (<500)"
    if r["Доля FP"] >= 0.95:
        return "Кандидат в белый список / тюнинг"
    if r["Доля Решён"] >= 0.20:
        return "Ценное правило — не трогать"
    return "Шумное, но с сигналом — уточнять логику"


rules["Рекомендация"] = rules.apply(quadrant, axis=1)

# --- экспорт ---
cards.to_csv(OUT / "a1_cards.csv", sep=";", index=False, encoding="utf-8-sig")
rules.to_csv(OUT / "a1_rules.csv", sep=";", index=False, encoding="utf-8-sig")


def to_hyper(frame: pd.DataFrame, path: Path, table: str):
    def sqltype(s):
        if pd.api.types.is_datetime64_any_dtype(s):
            return SqlType.timestamp()
        if pd.api.types.is_integer_dtype(s):
            return SqlType.big_int()
        if pd.api.types.is_float_dtype(s):
            return SqlType.double()
        return SqlType.text()
    cols = [TableDefinition.Column(c, sqltype(frame[c])) for c in frame.columns]
    tdef = TableDefinition(TableName("Extract", table), cols)
    rows = frame.astype(object).where(frame.notna(), None)
    rows = [[(v.to_pydatetime() if isinstance(v, pd.Timestamp) else v) for v in r]
            for r in rows.itertuples(index=False, name=None)]
    with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU) as hp:
        with Connection(hp.endpoint, str(path), CreateMode.CREATE_AND_REPLACE) as con:
            con.catalog.create_schema("Extract")
            con.catalog.create_table(tdef)
            with Inserter(con, tdef) as ins:
                ins.add_rows(rows)
                ins.execute()


to_hyper(cards, OUT / "a1_cards.hyper", "Extract")
to_hyper(rules, OUT / "a1_rules.hyper", "Extract")

# --- ключевые числа ---
n = len(cards)
known_sla = cards[cards["SLA взятия"] != "Нет данных"]
big = rules[rules["Карточек"] >= 500]
wl = big[big["Рекомендация"] == "Кандидат в белый список / тюнинг"]
lines = [
    f"Карточек: {n}",
    f"Период (МСК): {cards['Создан (МСК)'].min()} — {cards['Создан (МСК)'].max()}",
    *[f"{k}: {v} ({v / n:.1%})" for k, v in cards["Группа вердикта"].value_counts().items()],
    f"Правил всего: {len(rules)}; правил на 50% FP: {(rules['Накопленная доля FP'] < .5).sum() + 1}; "
    f"на 80% FP: {(rules['Накопленная доля FP'] < .8).sum() + 1}",
    f"Кандидатов в белый список (>=500 карточек, FP>=95%): {len(wl)}, карточек {wl['Карточек'].sum()} "
    f"({wl['Карточек'].sum() / n:.1%} потока), из них Решён: {wl['Решён'].sum()}",
    f"SLA взятия просрочен: {(known_sla['SLA взятия'] == 'Просрочен').mean():.1%} (из {len(known_sla)} с данными)",
    f"Медиана минут до взятия: {cards['Минут до взятия'].median():.1f}; p90: {cards['Минут до взятия'].quantile(.9):.1f}",
    f"Медиана минут до закрытия: {cards['Минут до закрытия'].median():.1f}; p90: {cards['Минут до закрытия'].quantile(.9):.1f}",
    "Критичность × группа вердикта (доли по строке):",
    pd.crosstab(cards["Критичность"], cards["Группа вердикта"], normalize="index").round(3).to_string(),
    "SLA просрочен по критичности:",
    known_sla.groupby("Критичность")["SLA взятия"].apply(lambda s: (s == "Просрочен").mean()).round(3).to_string(),
    "Топ-5 кандидатов в белый список:",
    wl.head(5)[["Правило", "Карточек", "Доля FP", "Решён"]].to_string(index=False),
]
(OUT / "a1_numbers.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
