import sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
D = "taipy_app/data/"
sh = pd.read_parquet(D + "a3_shap.parquet"); sh = sh[sh.split == "productive"]
sc = pd.read_parquet(D + "a3_scores.parquet"); sc = sc[sc.split == "productive"]
sh["a"] = sh.shap.abs()
top1 = sh.loc[sh.groupby("entity_id").a.idxmax()][["entity_id", "source_column", "shap"]]
m = top1.merge(sc, on="entity_id")
m["out"] = (m.y.map({1.0: "P", 0.0: "N"}).fillna("?") + m.y_pred.astype(str))
print(pd.crosstab(m.source_column, m.out).sort_values("P1", ascending=False).head(15))
time_feats = ["Создан", "event_age_days", "create_lag_s"]
mt = m[m.source_column.isin(time_feats)]
print("top1 is time feature:", len(mt), mt.out.value_counts().to_dict())
# доля |SHAP| временных признаков в productive vs test
for sp in ["productive", "test"]:
    s = pd.read_parquet(D + "a3_shap.parquet"); s = s[s.split == sp]; s["a"] = s.shap.abs()
    print(sp, "time share", round(s[s.source_column.isin(time_feats)].a.sum() / s.a.sum(), 3),
          "Организация", round(s[s.source_column == "Организация"].a.sum() / s.a.sum(), 3))
conf = m[(m.out == "P1") & (m.source_column.isin(["Команда", "cmd_entropy", "CMDLINE"]))].sort_values("score", ascending=False)
print(conf.head(5))
dub = m[(m.out.isin(["N1", "P0"])) & (m.source_column.isin(time_feats))].sort_values("shap", key=abs, ascending=False)
print(dub.head(5))
print("Создан rel to y:", sc.assign(m=sc.created.dt.to_period("M")).groupby("m").agg(n=("y", "size"), pos=("y", "mean"), pred=("y_pred", "mean")).tail(6))
