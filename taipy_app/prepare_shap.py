
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parent.parent

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

SOURCE_DIR = Path("долнительно для bl-трека/BI_parquet_files/BI_parquet_files")
B = ROOT / "Dataset" / SOURCE_DIR
if not B.is_dir():
    B = ROOT / "Dataset/visual_pr/Dataset" / SOURCE_DIR


def first_json(v):
    if not isinstance(v, str) or not v.strip():
        return "—"
    try:
        arr = json.loads(v)
        return arr[0] if isinstance(arr, list) and arr else str(arr)
    except (ValueError, TypeError):
        return v


# Проверка наличия исходных файлов
for filename in [
    "fact_shap.parquet",
    "fact_score.parquet",
    "dim_cards.parquet",
    "dim_features.parquet"
]:
    if not (B / filename).exists():
        raise FileNotFoundError(B / filename)

print("Исходные файлы найдены")


# Подготовка SHAP-вкладов
sh = pd.read_parquet(
    B / "fact_shap.parquet",
    columns=[
        "entity_id",
        "split",
        "source_column",
        "shap",
        "base"
    ]
)

sh = sh[
    sh.split.isin(["productive_20584", "test_3173"])
].copy()

sh["split"] = sh["split"].map({
    "productive_20584": "productive",
    "test_3173": "test"
})

sh["source_column"] = sh["source_column"].astype(str)
sh["shap"] = sh["shap"].astype("float32")


# Подготовка оценок модели
sc = pd.read_parquet(B / "fact_score.parquet")

score_columns = [
    "entity_id",
    "split",
    "score",
    "y_pred",
    "base"
]

if "raw_score" in sc.columns:
    score_columns.append("raw_score")

sc = sc[
    sc.split.isin(["productive", "test"])
][score_columns].copy()


# Подготовка данных карточек
cards = pd.read_parquet(
    B / "dim_cards.parquet",
    columns=[
        "EntityId",
        "rule",
        "criticality",
        "created",
        "verdict",
        "y"
    ]
)

cards["rule"] = cards["rule"].map(first_json)

cards = cards.rename(
    columns={"EntityId": "entity_id"}
)

cards["entity_id"] = pd.to_numeric(
    cards["entity_id"]
).astype("int64")

sc["entity_id"] = pd.to_numeric(
    sc["entity_id"]
).astype("int64")

sc = sc.merge(
    cards,
    on="entity_id",
    how="left"
)


# Подготовка справочника признаков
feat = pd.read_parquet(B / "dim_features.parquet")
feat["group"] = feat["group"].replace("", "other")

sh["entity_id"] = pd.to_numeric(
    sh["entity_id"]
).astype("int64")


# Сохранение подготовленных данных
sh.drop(columns="base").to_parquet(
    OUT / "a3_shap.parquet",
    index=False
)

sc.to_parquet(
    OUT / "a3_scores.parquet",
    index=False
)

feat.to_parquet(
    OUT / "a3_features.parquet",
    index=False
)

print("SHAP:", sh.shape)
print("Scores:", sc.shape)
print("Features:", feat.shape)
print("Данные успешно подготовлены!")
