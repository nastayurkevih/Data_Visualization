import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
B = r"Dataset/долнительно для bl-трека/BI_parquet_files/BI_parquet_files/"
sh = pd.read_parquet(B + "fact_shap.parquet")
sc = pd.read_parquet(B + "fact_score.parquet")
cards = pd.read_parquet(B + "dim_cards.parquet")
feat = pd.read_parquet(B + "dim_features.parquet")
print(sh.split.value_counts()); print(sc.split.value_counts())
print(feat.group.value_counts()); print(feat.to_string())
imp = pd.read_parquet(B + "fact_importance.parquet")
print(imp[imp["sample"] == imp["sample"].unique()[-1]].head(15)[["sample", "rank", "source_column", "mean_abs_shap", "mean_shap", "share_pos"]])
print(imp["sample"].unique())
s2 = sc.merge(cards[["EntityId", "y", "verdict", "criticality"]], left_on="entity_id", right_on="EntityId", how="left")
for sp in s2.split.unique():
    d = s2[(s2.split == sp) & s2.y.isin([0, 1])]
    if len(d):
        tp = ((d.y == 1) & (d.y_pred == 1)).sum(); fn = ((d.y == 1) & (d.y_pred == 0)).sum()
        fp = ((d.y == 0) & (d.y_pred == 1)).sum()
        print(sp, len(d), "pos", int(d.y.sum()), "recall", round(tp / max(tp + fn, 1), 3), "prec", round(tp / max(tp + fp, 1), 3))
print(cards.dtypes)
# проверка σ(base+Σφ)=score
g = sh[sh.split == "test_3173"].groupby("entity_id").agg(s=("shap", "sum"), b=("base", "first"))
m = g.join(sc[sc.split == "test"].set_index("entity_id").score)
print("check", (1 / (1 + np.exp(-(m.s + m.b))) - m.score).abs().max())
# доля SHAP у временных признаков
tmp = sh[sh.split == "productive_20584"]
a = tmp.assign(a=tmp.shap.abs()).groupby("source_column").a.mean().sort_values(ascending=False)
print(a.head(20))
