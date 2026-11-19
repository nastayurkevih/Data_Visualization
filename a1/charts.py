"""A1: эталонные графики (образец для сборки в Tableau). Выход: a1/out/q*.png"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "out"
cards = pd.read_csv(OUT / "a1_cards.csv", sep=";", parse_dates=["Создан (МСК)", "Дата"])
rules = pd.read_csv(OUT / "a1_rules.csv", sep=";")

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"Ложное срабатывание (FP)": "#2a78d6", "Реальный инцидент (Решён)": "#eb6834",
       "Без вердикта": "#1baf7a", "Дубликат": "#eda100"}
ORDER = list(COL)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False})
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


# Q1. Состав потока по месяцам (stacked bars)
m = (cards.assign(Месяц=cards["Создан (МСК)"].dt.to_period("M"))
     .pivot_table(index="Месяц", columns="Группа вердикта", values="EntityId", aggfunc="size")
     .reindex(columns=ORDER).fillna(0))
m = m.loc["2024-05":"2025-08"]  # неполные апрель-2024 и сентябрь-2025 отброшены
fig, ax = plt.subplots(figsize=(11, 4.2))
bottom = np.zeros(len(m))
x = np.arange(len(m))
for g in ORDER:
    ax.bar(x, m[g], bottom=bottom, color=COL[g], width=.72, label=g, edgecolor=SURF, linewidth=1)
    bottom += m[g].values
RU = "янв фев мар апр май июн июл авг сен окт ноя дек".split()
ax.set_xticks(x, [RU[p.month - 1] + (f"\n{p.year}" if p.month == 1 or i == 0 else "")
                  for i, p in enumerate(m.index)])
ax.yaxis.set_major_formatter(thousands)
ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
ax.set_title("1. Из чего состоит поток: 63% — ложные срабатывания, реальных инцидентов 12%")
ax.legend(ncol=4, frameon=False, loc="upper right")
ax.set_ylabel("Карточек в месяц")
save(fig, "q1_flow.png")

# Q2. Парето правил по FP
top = rules.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.barh(top["Правило"], top["FP"], color="#2a78d6", height=.65)
for y, (v, s) in enumerate(zip(top["FP"], top["Доля FP"])):
    ax.text(v + 150, y, f"{v:,.0f}".replace(",", " ") + f"  ({s:.0%} FP)", va="center", color=INK2, fontsize=9)
ax.xaxis.set_major_formatter(thousands)
ax.set_xlim(0, top["FP"].max() * 1.25)
ax.set_title("2. Шум сосредоточен: 25 правил из 361 дают половину всех FP")
ax.set_xlabel("Ложных срабатываний (карточек)")
ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
save(fig, "q2_pareto.png")

# Q3. Матрица «что делать с правилом»
big = rules[rules["Карточек"] >= 100]
REC = {"Кандидат в белый список / тюнинг": "#2a78d6", "Шумное, но с сигналом — уточнять логику": "#9b9a94",
       "Ценное правило — не трогать": "#eb6834", "Мелкие правила (<500)": "#d6d5cf"}
fig, ax = plt.subplots(figsize=(11, 5.6))
for rec, c in REC.items():
    s = big[big["Рекомендация"] == rec]
    ax.scatter(s["Карточек"], s["Доля FP"], s=12 + s["Решён"] / 8, color=c, alpha=.8,
               edgecolor=SURF, linewidth=1, label=rec)
ax.set_xscale("log")
ax.axhline(.95, color=INK2, lw=.8, ls="--"); ax.axvline(500, color=INK2, lw=.8, ls="--")
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.xaxis.set_major_formatter(thousands)
for _, r in big[big["Рекомендация"] == "Кандидат в белый список / тюнинг"].head(3).iterrows():
    ax.annotate(r["Правило"], (r["Карточек"], r["Доля FP"]), xytext=(6, -12),
                textcoords="offset points", fontsize=8, color=INK)
ax.set_xlabel("Карточек от правила (лог. шкала)"); ax.set_ylabel("Доля FP")
ax.set_title("3. Что делать с правилом: 11 крупных правил дают ≥95% FP — 6,7% потока")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
save(fig, "q3_rule_matrix.png")

# Q4. Критичность vs вердикт (100% stacked bar)
CRIT = ["Критическая", "Высокая", "Средняя", "Низкая"]
ct = pd.crosstab(cards["Критичность"], cards["Группа вердикта"], normalize="index").reindex(index=CRIT, columns=ORDER).fillna(0)
cnt = cards["Критичность"].value_counts()
fig, ax = plt.subplots(figsize=(11, 3.6))
left = np.zeros(len(ct))
for g in ORDER:
    ax.barh(range(len(ct)), ct[g], left=left, color=COL[g], height=.62, label=g, edgecolor=SURF, linewidth=1.5)
    for i, (l, v) in enumerate(zip(left, ct[g])):
        if v > .07:
            ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    left += ct[g].values
ax.set_yticks(range(len(ct)), [f"{c}  ({cnt[c]:,})".replace(",", " ") for c in CRIT])
ax.invert_yaxis(); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.set_xlim(0, 1)
ax.set_title("4. Критичность не работает как приоритет: 73% «критических» карточек остались без вердикта")
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12))
save(fig, "q4_criticality.png")

# Q5. Просрочка SLA взятия: час × день недели
k = cards[cards["SLA взятия"] != "Нет данных"].assign(br=lambda d: (d["SLA взятия"] == "Просрочен").astype(int))
hm = k.pivot_table(index="День недели №", columns="Час", values="br", aggfunc="mean")
fig, ax = plt.subplots(figsize=(11, 3.6))
im = ax.imshow(hm.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "b", ["#cde2fb", "#3987e5", "#0d366b"]), aspect="auto", vmin=0, vmax=hm.values.max())
ax.set_yticks(range(7), ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
ax.set_xticks(range(0, 24, 2), [f"{h}:00" for h in range(0, 24, 2)])
cb = fig.colorbar(im, ax=ax, format=PercentFormatter(1), pad=.01); cb.outline.set_visible(False)
ax.spines[:].set_visible(False)
ax.set_title(f"5. Где SOC не успевает: SLA взятия в работу просрочен в {k.br.mean():.0%} карточек (время МСК)")
save(fig, "q5_sla_heatmap.png")

print("hours worst:", hm.mean().sort_values(ascending=False).head(4).round(3).to_dict())
print("days:", hm.mean(axis=1).round(3).to_dict())
