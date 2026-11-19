"""Подготовка данных для Taipy-приложения (A2 — доверие модели, A3 — SHAP).

A2: MODEL_PREDICTIONS_target.parquet (модель wlarf-dec-jun-v3, y_pred = [y_pred_proba >= 0.18]).
A3: BI-набор (модель lgbm_gate1__v001, порог 0.019259) — единственный источник SHAP-вкладов.
Модели разные, поэтому страницы A2 и A3 не смешивают данные.
"""
import json
import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)


def first_json(v):
    if not isinstance(v, str) or not v.strip():
        return "—"
    try:
        arr = json.loads(v)
        return arr[0] if isinstance(arr, list) and arr else str(arr)
    except (ValueError, TypeError):
        return v


# ---------- A2 ----------
mp = pd.read_parquet(ROOT / "Dataset/задание 2 интерфейс модели/готовые данные/MODEL_PREDICTIONS_target.parquet",
                     columns=["incident_id", "timestamp", "y", "y_pred", "y_pred_proba", "Вердикт",
                              "Критичность", "Пиктограмма IRP", "Правило корреляции SIEM", "latency_s",
                              "inference_s", "risk_level"])
a2 = pd.DataFrame({
    "incident_id": mp["incident_id"],
    "ts": mp["timestamp"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None),
    "y": mp["y"],
    "proba": mp["y_pred_proba"].astype(float),
    "verdict": mp["Вердикт"].fillna("нет карточки"),
    "crit": mp["Критичность"].fillna("нет карточки"),
    "irp": mp["Пиктограмма IRP"].fillna("нет карточки"),
    "rule": mp["Правило корреляции SIEM"].map(first_json),
    "latency_s": mp["latency_s"].astype(float),
    "inference_s": mp["inference_s"].astype(float),
    "risk_level": mp["risk_level"],
})
a2["week"] = a2["ts"].dt.to_period("W-SUN").dt.start_time
a2.to_parquet(OUT / "a2_predictions.parquet", index=False)
print("A2:", a2.shape, "labelled:", a2.y.isin([0, 1]).sum())

# ---------- A3 ----------
B = ROOT / "Dataset/долнительно для bl-трека/BI_parquet_files/BI_parquet_files"
sh = pd.read_parquet(B / "fact_shap.parquet", columns=["entity_id", "split", "source_column", "shap", "base"])
sh = sh[sh.split.isin(["productive_20584", "test_3173"])].copy()
sh["split"] = sh["split"].map({"productive_20584": "productive", "test_3173": "test"})
sh["source_column"] = sh["source_column"].astype(str)
sh["shap"] = sh["shap"].astype("float32")
sc = pd.read_parquet(B / "fact_score.parquet")
sc = sc[sc.split.isin(["productive", "test"])][["entity_id", "split", "score", "y_pred", "base"]]
cards = pd.read_parquet(B / "dim_cards.parquet",
                        columns=["EntityId", "rule", "criticality", "created", "verdict", "y"])
cards["rule"] = cards["rule"].map(first_json)
cards = cards.rename(columns={"EntityId": "entity_id"})
cards["entity_id"] = pd.to_numeric(cards["entity_id"]).astype("int64")
sc["entity_id"] = pd.to_numeric(sc["entity_id"]).astype("int64")
sc = sc.merge(cards, on="entity_id", how="left")
feat = pd.read_parquet(B / "dim_features.parquet")
feat["group"] = feat["group"].replace("", "other")

for d in (sh, sc):
    d["entity_id"] = pd.to_numeric(d["entity_id"]).astype("int64")
sh.drop(columns="base").to_parquet(OUT / "a3_shap.parquet", index=False)
sc.to_parquet(OUT / "a3_scores.parquet", index=False)
feat.to_parquet(OUT / "a3_features.parquet", index=False)
print("A3 shap:", sh.shape, "scores:", sc.shape)
