
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# Путь к датасету
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "iavd_incidents_raw_target.parquet"

# 1. Размерность датасета
parquet = pq.ParquetFile(DATA_PATH)

print("\n=== РАЗМЕРНОСТЬ ДАТАСЕТА ===")
print("Количество строк:", parquet.metadata.num_rows)
print("Количество столбцов:", len(parquet.schema_arrow.names))

# 2. Названия и типы полей
print("\n=== ПОЛЯ ДАТАСЕТА ===")

for field in parquet.schema_arrow:
    print(f"{field.name}: {field.type}")

# 3. Загрузка полей для первичного анализа
columns = [
    "EntityId",
    "Создан",
    "Вердикт",
    "Критичность",
    "Тип инцидента",
    "Правило корреляции SIEM",
    "Дата взятия в работу",
    "Дата закрытия (факт)",
    "SLA просрочен (взятие в работу)",
    "Фаза реагирования",
]

available = [
    col for col in columns
    if col in parquet.schema_arrow.names
]

df = pd.read_parquet(DATA_PATH, columns=available)

# 4. Проверка уникальности карточек
print("\n=== УНИКАЛЬНОСТЬ ===")
print("Уникальных карточек:", df["EntityId"].nunique())
print("Повторяющихся ID:", df["EntityId"].duplicated().sum())

# 5. Временной период
print("\n=== ПЕРИОД НАБЛЮДЕНИЯ ===")
print("Начало:", df["Создан"].min())
print("Конец:", df["Создан"].max())

# 6. Пропущенные значения
print("\n=== ПРОПУСКИ, % ===")
print(df.isna().mean().mul(100).round(2))

# 7. Распределения категориальных полей
for col in ["Вердикт", "Критичность", "Тип инцидента"]:
    print(f"\n=== {col.upper()} ===")
    print(df[col].value_counts(dropna=False).head(15))
