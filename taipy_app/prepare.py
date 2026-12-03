"""Подготовка журнала прогнозов для задания A2."""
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
