"""A1: проверка гипотез под вопросы дашборда."""
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SRC = r"Dataset/задание1 датасет карточек сок +календарь/iavd_incidents_raw_target.parquet"
df = pd.read_parquet(SRC, columns=["EntityId", "Создан", "Вердикт", "Критичность", "Наименование",
                                   "Дата взятия в работу", "Дата закрытия (факт)",
                                   "SLA по взятию в работу Атаки", "SLA просрочен (взятие в работу)",
                                   "Время решения", "Период взятия в работу"])
c = df["Создан"]
take_h = (df["Дата взятия в работу"] - c).dt.total_seconds() / 3600
close_h = (df["Дата закрытия (факт)"] - c).dt.total_seconds() / 3600
print("take_h", take_h.describe(percentiles=[.01, .1, .5, .9, .99]))
print("close_h", close_h.describe(percentiles=[.01, .1, .5, .9, .99]))
print("Период взятия/3600 vs take_h corr:", (df["Период взятия в работу"] / 3600).corr(take_h))
print("Время решения/3600 median", (df["Время решения"] / 3600).median())
sla_min = df["SLA по взятию в работу Атаки"] / 60000
print(sla_min.value_counts().head(8))
breach = take_h * 60 > sla_min
print(pd.crosstab(breach, df["SLA просрочен (взятие в работу)"], dropna=False))

# правила
g = df.groupby("Наименование").agg(n=("EntityId", "size"),
                                    fp=("Вердикт", lambda s: (s == "False Positive").sum()),
                                    tp=("Вердикт", lambda s: (s == "Решён").sum()))
g["fp_rate"] = g.fp / g.n
g = g.sort_values("fp", ascending=False)
g["cum_fp_share"] = g.fp.cumsum() / g.fp.sum()
print(g.head(20))
print("rules for 50/80% FP:", (g.cum_fp_share < .5).sum() + 1, (g.cum_fp_share < .8).sum() + 1, "of", len(g))
print("rules with fp_rate>0.95 & n>=500:", ((g.fp_rate > .95) & (g.n >= 500)).sum(),
      g[(g.fp_rate > .95) & (g.n >= 500)].n.sum())
print(g[g.n >= 500].sort_values("tp", ascending=False).head(10))
print(pd.crosstab(df["Критичность"], df["Вердикт"], normalize="index").round(3))
print(df.assign(m=c.dt.to_period("M")).pivot_table(index="m", columns="Вердикт", values="EntityId", aggfunc="size").fillna(0).astype(int))
