"""СРС 2.4, 3.1, 3.2, 3.3 (п.3–4): расчёты и графики → практика/img/E*.png, практика/module3_numbers.txt"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMG = HERE / "img"
LOG = []
say = lambda *a: (LOG.append(" ".join(map(str, a))), print(*a))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GRAY, INK2 = "#2a78d6", "#eb6834", "#b9b8b2", "#52514e"

# ===================== E1 (2.4): бизнес-гипотезы =====================
df = pd.read_parquet(ROOT / "Dataset/задание1 датасет карточек сок +календарь/iavd_incidents_raw_target.parquet",
                     columns=["Вердикт", "suser", "Создан", "Команда", "Hostname Цели"])
dec = df[df["Вердикт"].isin(["False Positive", "Решён"])].copy()   # только явные вердикты
dec["tp"] = (dec["Вердикт"] == "Решён").astype(int)
base_tp = dec.tp.mean()
say("E1 база: доля «Решён» среди явных вердиктов", round(base_tp, 3), "n", len(dec))

# H1: служебные учётки → почти всегда FP
svc = dec["suser"].fillna("").str.lower().str.contains(r"\\(root|administrator|admin|ankey|system|svc)", regex=True)
h1 = dec.groupby(svc).tp.agg(["mean", "size"])
say("E1 H1 служебные учётки:", h1.round(3).to_dict())
# H2: ночь → чаще реальный инцидент (МСК)
hour = dec["Создан"].dt.tz_convert("Europe/Moscow").dt.hour
h2 = dec.groupby(hour).tp.mean()
night = hour.isin([22, 23, 0, 1, 2, 3, 4, 5])
say("E1 H2 ночь vs день:", dec.groupby(night).tp.agg(["mean", "size"]).round(3).to_dict())
# H3: powershell в команде → чаще реальный
ps = dec["Команда"].fillna("").str.contains("powershell", case=False)
say("E1 H3 powershell:", dec.groupby(ps).tp.agg(["mean", "size"]).round(3).to_dict())
# H3b: серверы SCCM → шум
sccm = dec["Hostname Цели"].fillna("").str.contains("sccm", case=False)
say("E1 H3b SCCM:", dec.groupby(sccm).tp.agg(["mean", "size"]).round(3).to_dict())

fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, (title, grp, labels) in zip(axs, [
        ("H1. Служебные учётки", svc, ["прочие", "root/admin/svc…"]),
        ("H2. Ночь (22–6 МСК)", night, ["день", "ночь"]),
        ("H3. PowerShell в команде", ps, ["нет", "есть"])]):
    v = dec.groupby(grp).tp.mean().reindex([False, True])
    n = dec.groupby(grp).size().reindex([False, True])
    ax.bar(labels, v.values, color=[GRAY, ORANGE], width=.55)
    for i, (x, k) in enumerate(zip(v.values, n.values)):
        ax.text(i, x + .005, f"{x:.1%}\n(n={k:,})".replace(",", " "), ha="center", va="bottom", fontsize=9, color=INK2)
    ax.axhline(base_tp, ls="--", color=INK2, lw=.8)
    ax.set_title(title); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylim(0, max(v.max() * 1.35, .3))
axs[0].set_ylabel("Доля реальных инцидентов\n(среди FP + «Решён»)")
fig.tight_layout(); fig.savefig(IMG / "E1_hypotheses.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3.2))
ax.bar(h2.index, h2.values, color=[ORANGE if h in (22, 23, 0, 1, 2, 3, 4, 5) else GRAY for h in h2.index])
ax.axhline(base_tp, ls="--", color=INK2, lw=.8)
ax.set_xticks(range(0, 24, 2)); ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_title("H2. Доля реальных инцидентов по часу создания (МСК)"); ax.set_xlabel("Час")
fig.tight_layout(); fig.savefig(IMG / "E1_H2_hours.png", dpi=130); plt.close(fig)

# ===================== E2 (3.1) и E3 (3.2): метрики и стоимость =====================
lg = pd.read_parquet(ROOT / "taipy_app/data/a2_predictions.parquet")
lg = lg[lg.y.isin([0, 1])]
y, p = lg.y.values.astype(int), lg.proba.values


def cm(t):
    pr = p >= t
    return int(((y == 1) & pr).sum()), int(((y == 1) & ~pr).sum()), int(((y == 0) & pr).sum()), int(((y == 0) & ~pr).sum())


tp, fn, fp, tn = cm(0.18)
rec, prec = tp / (tp + fn), tp / (tp + fp)
f2 = 5 * prec * rec / (4 * prec + rec)
say(f"E2 при τ=0.18: TP={tp} FN={fn} FP={fp} TN={tn}; recall={rec:.3f} precision={prec:.3f} F2={f2:.3f} accuracy={(tp+tn)/len(y):.3f} доля инцидентов={y.mean():.3f}")

K = 20  # C_FN = 20 * C_FP
beta = np.sqrt(K)
ts = np.round(np.arange(0.005, 0.99, 0.005), 3)
rows = []
for t in ts:
    a, b, c, d = cm(t)
    r = a / (a + b); pr_ = a / (a + c) if a + c else 0
    fb = (1 + beta**2) * pr_ * r / (beta**2 * pr_ + r) if pr_ + r else 0
    rows.append((t, b, c, K * b + c, fb, r, pr_))
sw = pd.DataFrame(rows, columns=["t", "FN", "FP", "cost", "Fb", "recall", "precision"])
tc = sw.loc[sw.cost.idxmin()]; tf = sw.loc[sw.Fb.idxmax()]
cur = sw.loc[(sw.t - 0.18).abs().idxmin()]
say(f"E3 k={K}, β=√k={beta:.2f}")
say(f"E3 мин. стоимость: τ={tc.t} FN={int(tc.FN)} FP={int(tc.FP)} cost={int(tc.cost)} (в единицах C_FP) recall={tc.recall:.3f}")
say(f"E3 max F_β: τ={tf.t} FN={int(tf.FN)} FP={int(tf.FP)} cost={int(tf.cost)} Fβ={tf.Fb:.3f}")
say(f"E3 рабочий 0.18: FN={int(cur.FN)} FP={int(cur.FP)} cost={int(cur.cost)}")
for k2 in (5, 10, 50):
    c2 = k2 * sw.FN + sw.FP
    say(f"E3 чувствительность: k={k2} → τ*={sw.t[c2.idxmin()]}")

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(sw.t, sw.cost / 1000, color=ORANGE, lw=2.2, label=f"Стоимость = {K}·FN + FP, тыс. ед. C_FP")
ax.axvline(tc.t, color=ORANGE, ls="--", lw=1); ax.axvline(tf.t, color=BLUE, ls="--", lw=1); ax.axvline(.18, color=GRAY, ls=":", lw=1)
ax.text(tc.t, ax.get_ylim()[1] * .9, f" мин. стоимость τ={tc.t}", color=ORANGE, fontsize=9)
ax.text(tf.t, ax.get_ylim()[1] * .75, f" max F{beta:.1f} τ={tf.t}", color=BLUE, fontsize=9)
ax.text(.18, ax.get_ylim()[1] * .6, " рабочий 0,18", color=INK2, fontsize=9)
ax.set_xlim(0, .6); ax.set_xlabel("Порог"); ax.legend(frameon=False, loc="lower right")
ax.set_title(f"Стоимость ошибок при C_FN = {K}·C_FP (лог инференса, 15 839 размеченных)")
fig.tight_layout(); fig.savefig(IMG / "E3_cost_curve.png", dpi=130); plt.close(fig)

# ===================== E4 (3.3, п.3–4): p → z и аддитивность =====================
CP = ROOT / "docs/IAVD_3.7_ML_team/IAVD_3.7_ML_team/course_pack"
cards = pd.read_csv(CP / "cards_practice.csv", sep=";")
sh = pd.read_csv(CP / "shap_cards.csv", sep=";")
TAU = 0.0193
z_tau = np.log(TAU / (1 - TAU))
say(f"E4 z_τ = ln(τ/(1-τ)) = {z_tau:.4f} (в задании −3,9303 — точный τ модели 0,019259 даёт {np.log(0.019259/(1-0.019259)):.4f})")
feat_cols = [c for c in sh.columns if c not in ("EntityId", "y_true", "proba", "outcome", "base")]
sh["z_shap"] = sh["base"] + sh[feat_cols].sum(axis=1)
sh["p_from_z"] = 1 / (1 + np.exp(-sh["z_shap"]))
sh["z_from_p"] = np.log(sh.proba.clip(1e-12, 1 - 1e-12) / (1 - sh.proba.clip(1e-12, 1 - 1e-12)))
m = cards.merge(sh[["EntityId", "base", "z_shap", "p_from_z", "z_from_p"]], on="EntityId")
say(f"E4 карточек: {len(m)}; max|σ(base+Σφ) − p| = {(m.p_from_z - m.proba).abs().max():.2e}")
ok = m.proba > 1e-5
say(f"E4 max|ln(p/(1-p)) − (base+Σφ)| при p>1e-5: {(m.z_from_p - m.z_shap)[ok].abs().max():.2e}; "
    f"при p≈0 (округление) — до {(m.z_from_p - m.z_shap)[~ok].abs().max():.1f}")
pred = (m.z_shap >= z_tau).astype(int)
say(f"E4 решение по z ≥ z_τ совпадает с outcome: {(np.where(pred == 1, np.where(m.y_true == 1, 'TP', 'FP'), np.where(m.y_true == 1, 'FN', 'TN')) == m.outcome).mean():.1%}")
# почему вероятности нельзя складывать: пример карточки
ex = m.iloc[(m.proba - TAU).abs().argsort().iloc[0]]
row = sh[sh.EntityId == ex.EntityId].iloc[0]
contrib = row[feat_cols].astype(float)
top3 = contrib.abs().sort_values(ascending=False).head(3).index
p_base = 1 / (1 + np.exp(-row.base))
naive = p_base + sum(1 / (1 + np.exp(-(row.base + contrib[f]))) - p_base for f in contrib.index)
say(f"E4 пример {int(ex.EntityId)} ({ex.outcome}): p={ex.proba:.6f}, z={ex.z_shap:.3f}; σ(base)={p_base:.6f}; "
    f"«сумма вероятностных вкладов» = {naive:.4f} ≠ p — поэтому складываем в z")
say("E4 топ-3 вклада:", {f: round(contrib[f], 3) for f in top3})
# карточка с «непонятным» решением: скор у порога + сильные вклады в обе стороны
m2 = m.copy()
m2["spread"] = [sh.loc[sh.EntityId == e, feat_cols].abs().sum(axis=1).iloc[0] for e in m2.EntityId]
m2["dist"] = (m2.z_shap - z_tau).abs()
amb = m2.sort_values(["dist"]).head(10).sort_values("spread", ascending=False).iloc[0]
r2 = sh[sh.EntityId == amb.EntityId].iloc[0][feat_cols].astype(float)
say(f"E4 «непонятная» карточка {int(amb.EntityId)} (team {int(amb.team)}, {amb.outcome}): p={amb.proba:.6f}, z={amb.z_shap:.3f} при z_τ={z_tau:.3f}; "
    f"Σ|φ|={amb.spread:.1f}; топ «+»: {r2.nlargest(3).round(2).to_dict()}; топ «−»: {r2.nsmallest(3).round(2).to_dict()}")

(HERE / "module3_numbers.txt").write_text("\n".join(LOG), encoding="utf-8")
