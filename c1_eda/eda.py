"""C1: ответы на банк вопросов EDA (docs/iavd_eda_questions.md) по полному датасету.

Запуск: .venv\\Scripts\\python.exe c1_eda\\eda.py  → c1_eda/answers.json + вывод в консоль.
Время берём как в файле (UTC), чтобы совпадали контрольные числа.
"""
import json
import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "Dataset/задание1 датасет карточек сок +календарь/iavd_incidents_raw_target.parquet")
SEP = "~~||~~"
A = {}


def put(k, v):
    A[k] = v
    print(f"{k}: {v}")


def vc(s, n=None):
    r = s.value_counts(dropna=False)
    r = r.head(n) if n else r
    return {str(k): int(v) for k, v in r.items()}


def pct(x):
    return round(float(x) * 100, 1)


# ---- Блок 1 ----
put("1.1", list(df.shape))
kinds = df.dtypes.map(lambda t: "datetime" if "datetime" in str(t) else ("num" if pd.api.types.is_numeric_dtype(t) else "str"))
put("1.2", kinds.value_counts().to_dict())
na = df.isna().mean()
put("1.3", {k: pct(v) for k, v in na.nlargest(3).items()})
put("1.4", int((na == 0).sum()))
put("1.5", int(df["Вердикт"].nunique()))
put("1.6", int(df["Критичность"].nunique()))
gi = df["Значение Инцидента (группировка)"].dropna().astype(str)
put("1.7", pct(gi.str.contains("|", regex=False).mean()))
elems = gi.str.split(SEP, regex=False)
put("1.8", int(elems.str.len().max()))
put("1.9", int(df["EntityId"].duplicated().sum()))
put("1.10", int(elems.str.len().sum()))
put("1.11", f"verdict ({df['verdict'].dtype}); 1:1 с Вердикт: {df.groupby('Вердикт')['verdict'].nunique().max() == 1}")

# ---- Блок 2 ----
put("2.1", vc(df["Вердикт"]))
put("2.2", round(float((df["Вердикт"] == "False Positive").mean()), 3))
ph = df["Фаза реагирования"]
put("2.3", {"n_values": int(ph.nunique()), "top": vc(ph, 9)})
comb = ph.dropna().astype(str)
comb = comb[comb.str.contains(SEP, regex=False)]
put("2.4", {"combined_cards": int(len(comb))})
put("2.5", vc(comb, 1))
put("2.6", vc(df["Статус инцидента из SIEM"], 5))
for k, c in [("2.7", "Спам"), ("2.8", "Эскалировался на L2?"), ("2.9", "Проверка на FP выполнена"), ("2.11", "Инцидент был изменен")]:
    put(k, vc(df[c].astype(str)))
fp_v = df["Вердикт"] == "False Positive"
fp_f = df["Ложное срабатывание"].astype(str) == "True"
put("2.10", {"Вердикт FP": int(fp_v.sum()), "флаг True": int(fp_f.sum()), "оба": int((fp_v & fp_f).sum())})
gib = df[df["Группа устранения"] == "ГИБ"]
put("2.12", {"n": len(gib), "FP_share": pct((gib["Вердикт"] == "False Positive").mean()), "verdicts": vc(gib["Вердикт"])})

# ---- Блок 3 ----
put("3.1", int(df["suser"].nunique()))
put("3.2", int(df["Полное имя"].nunique()))
put("3.3", vc(df["Полное имя"].dropna(), 5))
put("3.4", vc(df["suser"].dropna(), 3))
put("3.5", int(df["Hostname Цели"].nunique()))
put("3.6", vc(df["Hostname Цели"].dropna(), 3))
put("3.7", int(df["Ответственный"].replace("", pd.NA).nunique()))
resp = df["Ответственный"].replace("", pd.NA).dropna().value_counts()
put("3.8", {"max": int(resp.max()), "min": int(resp.min()), "ratio": round(resp.max() / resp.min(), 1),
            "top3": {k: int(v) for k, v in resp.head(3).items()}})
put("3.9", vc(df["Группа устранения"]))
put("3.10", vc(df["Конвейер SIEM"], 4))

# ---- Блок 4 ----
d = pd.to_datetime(df["Создан"], errors="coerce")
put("4.1", [str(d.min()), str(d.max())])
m = d.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
put("4.2", {str(m.idxmax()): int(m.max())})
full = m.iloc[1:-1]  # первый и последний месяцы неполные
put("4.3", {str(full.idxmin()): int(full.min())})
h = d.dt.hour.value_counts().sort_index()
put("4.4", {"peak": [int(h.idxmax()), int(h.max())], "min": [int(h.idxmin()), int(h.min())],
            "night_0_6_share": pct(h.loc[0:5].sum() / h.sum())})
put("4.5", pct(d.dt.dayofweek.isin([5, 6]).mean()))
t = df["Время решения"]
put("4.6", round(t.median() / 3600, 1))
put("4.7", round(t.quantile(.9) / 3600, 0))
put("4.8", pct((t > 30 * 86400).mean()))
put("4.9", (df.groupby("Группа устранения")["Время решения"].median() / 3600).round(1).to_dict())
put("4.10", round(df["Период взятия в работу"].median() / 3600, 1))
z = df["задержка перед автоназначением"]
put("4.11", {"median": float(z.median()), "as_unix_ts": str(pd.to_datetime(z.median(), unit="s"))})
put("4.12", {"SLA устранения median, ч": df["SLA по устранению Атаки"].median() / 3.6e6,
             "SLA взятия median, мин": df["SLA по взятию в работу Атаки"].median() / 6e4})

# ---- Блок 5 ----
put("5.1", vc(df["processName"].dropna(), 8))
put("5.2", pct(df["Команда"].fillna("").str.contains("powershell", case=False).mean()))
put("5.3", vc(df["Пиктограмма IRP"].dropna(), 5))
put("5.4", vc(df["Теги"].dropna(), 3))
put("5.5", pct(df["Теги"].fillna("").str.contains(SEP, regex=False).mean()))
pairs = elems.explode()
pairs = pairs[pairs.str.contains("|", regex=False)].str.split("|", n=1, expand=True)
put("5.6", vc(pairs[1], 5))
put("5.7", vc(pairs[0], 3))
put("5.8", {"pairs": int(len(pairs)), "unique_keys": int(pairs[0].nunique())})
crit_fp = df.groupby("Критичность")["Вердикт"].apply(lambda s: (s == "False Positive").mean()).sort_values(ascending=False)
put("5.9", {k: pct(v) for k, v in crit_fp.items()})
put("5.10", {k: pct(v) for k, v in df.groupby("Группа устранения")["Вердикт"].apply(lambda s: (s == "False Positive").mean()).items()})
put("5.11", int((df["Конвейер SIEM"].astype(str).str.contains("srv-conv1", regex=False)).sum()))
put("5.12", {"mean": round(float(elems.str.len().mean()), 1), "median": float(elems.str.len().median())})

# ---- Блок 6 ----
put("6.1", int(df["EntityId"].duplicated().sum()))
put("6.2", int(df["Комментарий"].fillna("").astype(str).str.strip().eq("").sum()))
put("6.3", int(df["Ошибки"].notna().sum()))
put("6.4", int(df["Эскалировался на L2?"].isna().sum()))
put("6.5", {"NaN": int(df["Вердикт"].isna().sum()), "Не указан": int((df["Вердикт"] == "Не указан").sum())})
case = {}
for c in ["Hostname Цели", "Вендор из сием", "suser"]:
    s = df[c].dropna().astype(str)
    g = s.groupby(s.str.lower()).agg(lambda x: sorted(set(x)))
    multi = g[g.map(len) > 1]
    case[c] = {"groups_with_case_variants": int(len(multi)), "examples": [v[:3] for v in multi.head(3)]}
put("6.6", case)
put("6.7", round(t.max() / 3600 / 1e6, 1))
put("6.8", df["SLA по устранению Атаки"].median() / 3.6e6)

# ---- Блок 7 ----
y = (df["Вердикт"] == "False Positive").astype(int)
put("7.1", [round(float(y.mean()), 3), round(1 - float(y.mean()), 3)])
put("7.3", {c: int(df[c].nunique()) for c in ["suser", "duser", "Hostname Цели", "Наименование"]})
put("7.4", [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])])
leak = df["Решение"].fillna("").str.contains("FP|ложн", case=False)
put("7.6", {"Решение упоминает FP при y=1": pct((leak & (y == 1)).sum() / y.sum()),
            "флаг Ложное срабатывание True при y=1": pct((fp_f & (y == 1)).sum() / y.sum())})
flags = [c for c in df.columns if set(df[c].dropna().astype(str).unique()) <= {"True", "False"} and df[c].notna().any()]
put("7.7", {"n_bool_flags": len(flags), "flags": flags})

out = Path(__file__).with_name("answers.json")
out.write_text(json.dumps(A, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
