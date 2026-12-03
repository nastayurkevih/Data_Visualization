
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "iavd_incidents_raw_target.parquet"

columns = [
    "EntityId",
    "Создан",
    "Вердикт",
    "Критичность",
    "Тип инцидента",
    "Правило корреляции SIEM",
    "Дата взятия в работу",
    "Дата закрытия (факт)",
    "SLA просрочен (взятие в работу)"
]

df = pd.read_parquet(DATA_PATH, columns=columns)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Перевод времени в московский часовой пояс
df["created_msk"] = df["Создан"].dt.tz_convert(
    "Europe/Moscow"
)

df["hour"] = df["created_msk"].dt.hour
df["weekday"] = df["created_msk"].dt.dayofweek

# H1. Источники ложных тревог

df["is_fp"] = df["Вердикт"].eq("False Positive")
df["known_verdict"] = (
    df["Вердикт"].notna()
    & df["Вердикт"].ne("Не указан")
)

rules = df.groupby("Правило корреляции SIEM").agg(
    total=("EntityId", "size"),
    known=("known_verdict", "sum"),
    fp=("is_fp", "sum")
)

rules["fp_pct"] = (
    100 * rules["fp"] / rules["known"]
).round(2)

rules["known_pct"] = (
    100 * rules["known"] / rules["total"]
).round(2)

print("\n H1. ТОП-10 ПРАВИЛ ПО ЧИСЛУ FP ")
print(rules.sort_values("fp", ascending=False).head(10))

print("\nFP без указанного правила:",
      df.loc[df["Правило корреляции SIEM"].isna(),
             "is_fp"].sum())

# H2. Время взятия карточки в работу, минуты

df["reaction_min"] = (
    df["Дата взятия в работу"] - df["Создан"]
).dt.total_seconds() / 60

print("\n ПРОВЕРКА ВРЕМЕНИ РЕАКЦИИ ")
print("Отрицательные значения:",
      (df["reaction_min"] < 0).sum())

df["reaction_min"] = df["reaction_min"].where(
    df["reaction_min"] >= 0
)

print("\n H2. ВРЕМЯ РЕАКЦИИ ПО КРИТИЧНОСТИ ")

reaction = df.groupby("Критичность")["reaction_min"].agg(
    count="count",
    median="median",
    mean="mean",
    p90=lambda x: x.quantile(0.9),
    maximum="max"
)

print(reaction.round(2))

# H3. Время от создания до закрытия, часы

df["closing_h"] = (
    df["Дата закрытия (факт)"] - df["Создан"]
).dt.total_seconds() / 3600

print("\n ПРОВЕРКА ВРЕМЕНИ ЗАКРЫТИЯ ")
print("Отрицательные значения:",
      (df["closing_h"] < 0).sum())

df["closing_h"] = df["closing_h"].where(
    df["closing_h"] >= 0
)

closing = df.groupby("Тип инцидента")["closing_h"].agg(
    count="count",
    median="median",
    mean="mean",
    p90=lambda x: x.quantile(0.9)
)

print("\n H3. ТОП-10 ТИПОВ ПО МЕДИАНЕ ВРЕМЕНИ ЗАКРЫТИЯ ")

closing = closing[closing["count"] >= 100]

print(closing.sort_values(
    "median", ascending=False
).head(10).round(2))

# H4. Нарушения SLA

sla_col = "SLA просрочен (взятие в работу)"

print("\n ИСХОДНЫЕ ЗНАЧЕНИЯ SLA ")
print(df[sla_col].value_counts(dropna=False))

df["sla"] = (
    df[sla_col]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"true": 1, "false": 0})
)

hourly = df.groupby("hour").agg(
    total=("EntityId", "size"),
    known=("sla", "count"),
    violations=("sla", "sum")
)

hourly["sla_pct"] = (
    100 * hourly["violations"] / hourly["known"]
).round(2)

print("\n H4. НАРУШЕНИЯ SLA ПО ЧАСАМ (МСК) ")
print(hourly)

# Дополнительная проверка качества временных данных

reaction_raw = (
    df["Дата взятия в работу"] - df["Создан"]
).dt.total_seconds() / 60

closing_raw = (
    df["Дата закрытия (факт)"] - df["Создан"]
).dt.total_seconds() / 3600

df["reaction_missing"] = reaction_raw.isna()
df["reaction_negative"] = reaction_raw < 0
df["reaction_valid"] = reaction_raw >= 0

df["closing_missing"] = closing_raw.isna()
df["closing_negative"] = closing_raw < 0
df["closing_valid"] = closing_raw >= 0

quality = df.groupby("Критичность").agg(
    total=("EntityId", "size"),
    missing=("reaction_missing", "sum"),
    negative=("reaction_negative", "sum"),
    valid=("reaction_valid", "sum")
)

quality["valid_pct"] = (
    quality["valid"] / quality["total"] * 100
)

print("\n=== H5. КАЧЕСТВО ВРЕМЕНИ РЕАКЦИИ ===")
print(quality.round(2))

print("\n=== КАЧЕСТВО ВРЕМЕНИ ЗАКРЫТИЯ ===")
print("Нет даты:", df["closing_missing"].sum())
print("Отрицательные:", df["closing_negative"].sum())
print("Неотрицательные:", df["closing_valid"].sum())

# SLA по критичности

severity = df.groupby("Критичность").agg(
    total=("EntityId", "size"),
    known=("sla", "count"),
    violations=("sla", "sum"),
    known_verdicts=("known_verdict", "sum"),
    fp=("is_fp", "sum")
)

severity["sla_pct"] = (
    severity["violations"] / severity["known"] * 100
)

severity["sla_coverage"] = (
    severity["known"] / severity["total"] * 100
)

severity["unknown_verdict_pct"] = (
    1 - severity["known_verdicts"] / severity["total"]
) * 100

print("\n=== SLA И ВЕРДИКТЫ ПО КРИТИЧНОСТИ ===")
print(severity.round(2))

# SLA по дням недели и часам

heatmap = df.groupby(["weekday", "hour"]).agg(
    total=("EntityId", "size"),
    known=("sla", "count"),
    violations=("sla", "sum")
)

heatmap["sla_pct"] = (
    heatmap["violations"] / heatmap["known"] * 100
)

print("\n=== ТЕПЛОВАЯ КАРТА SLA ===")
print(heatmap["sla_pct"].unstack().round(1))