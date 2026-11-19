import sys, json
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
P = r"Dataset/задание 2 интерфейс модели/готовые данные/"
mp = pd.read_parquet(P + "MODEL_PREDICTIONS_target.parquet")
print(mp.shape); print(list(mp.columns))
print(mp[["y", "y_pred", "y_pred_proba", "true_incident_proba", "risk_level", "Дата", "timestamp"]].head())
print(mp["y"].value_counts(dropna=False))
lab = mp[mp.y.isin([0, 1])]
print(pd.crosstab(lab.y, lab.y_pred))
for t in [.18, .5, .82]:
    print(t, ((mp.y_pred_proba >= t).astype(int) == mp.y_pred).mean())
print(lab.groupby("y").y_pred_proba.describe())
print(mp["model_params"].iloc[0])
print(mp["Критичность"].value_counts(dropna=False))
print(mp["Пиктограмма IRP"].value_counts(dropna=False).head(10))
print(mp["Правило корреляции SIEM"].dropna().head(3).tolist())
print(mp["timestamp"].min(), mp["timestamp"].max())
mi = mp["model_input"].dropna().iloc[0]; print(mi[:600])
B = r"Dataset/долнительно для bl-трека/BI_parquet_files/BI_parquet_files/"
for f in ["fact_shap", "fact_score", "dim_features", "fact_recommendation", "dim_samples", "fact_importance", "dim_cards"]:
    d = pd.read_parquet(B + f + ".parquet")
    print("\n##", f, d.shape); print(d.head(3).T)
