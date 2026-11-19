"""Картинки для СРС: B4 эскиз, B5 «больной» график, B7 до/после, B8 Z-паттерн, B9 квартет Энскомба."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A1 = ROOT / "a1/out"
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b9b8b2"
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))

cards = pd.read_csv(A1 / "a1_cards.csv", sep=";", usecols=["Правило", "Критичность", "Группа вердикта", "Час"])

# ---------- B7: «до» и «после» (алерты по правилам SIEM) ----------
top = cards["Правило"].value_counts().head(8)
short = [r if len(r) < 28 else r[:26] + "…" for r in top.index]
rainbow = plt.cm.rainbow(np.linspace(0, 1, len(top)))

fig = plt.figure(figsize=(10, 5.5), facecolor="#dfe6f0")
ax = fig.add_subplot(111, projection="3d")
xs = np.arange(len(top))
ax.bar3d(xs, np.zeros(len(top)), np.zeros(len(top)), .6, .6, top.values, color=rainbow, shade=True)
ax.set_xticks(xs + .3); ax.set_xticklabels(short, rotation=35, ha="right", fontsize=7)
ax.set_zlabel("Count"); ax.set_title("ГРАФИК АЛЕРТОВ ПО ПРАВИЛАМ", fontsize=14, fontweight="bold")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in rainbow], short, loc="upper left", fontsize=6, frameon=True)
ax.grid(True)
fig.savefig(IMG / "B7_before.png", dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURF)
t = top.iloc[::-1]
colors = [BLUE if i == len(t) - 1 else GRAY for i in range(len(t))]
ax.barh(range(len(t)), t.values, color=colors, height=.62)
ax.set_yticks(range(len(t)), list(t.index))
for i, v in enumerate(t.values):
    ax.text(v + 250, i, f"{v:,}".replace(",", " "), va="center", color=INK2, fontsize=9)
ax.set_facecolor(SURF)
for s in ["top", "right", "bottom"]:
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.set_xticks([]); ax.tick_params(colors=INK2)
fig.suptitle("Одно правило — 10% потока: сканирование портов (GL_FW_S04) лидирует с отрывом",
             x=.01, ha="left", fontweight="bold", color=INK, fontsize=12)
fig.text(.01, .02, "Карточек от правила за 12.04.2024–03.09.2025, топ-8 из 361", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, .05, 1, .95)); fig.savefig(IMG / "B7_after.png", dpi=130); plt.close(fig)

# ---------- B5: «больной» график (типовые дефекты) ----------
crit = cards["Критичность"].value_counts()
fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
ax.pie(crit.values, labels=crit.index, autopct="%1.1f%%", explode=[.08] * len(crit), shadow=True,
       colors=plt.cm.rainbow(np.linspace(0, 1, len(crit))), startangle=90)
ax.set_title("Критичность", fontsize=16)
fig.savefig(IMG / "B5_patient.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURF)
order = ["Критическая", "Высокая", "Средняя", "Низкая", "Отсутствует"]
v = crit.reindex(order)
ax.barh(range(len(v)), v.values, color=[ORANGE] + [GRAY] * 4, height=.6)
ax.set_yticks(range(len(v)), order); ax.invert_yaxis()
for i, x in enumerate(v.values):
    ax.text(x + 1500, i, f"{x:,} ({x / v.sum():.1%})".replace(",", " "), va="center", color=INK2, fontsize=9)
for s in ["top", "right", "bottom"]:
    ax.spines[s].set_visible(False)
ax.set_xticks([]); ax.set_facecolor(SURF)
ax.set_title("Критических карточек всего 1,7% — но именно они хуже всего обрабатываются", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(IMG / "B5_cured.png", dpi=130); plt.close(fig)

# ---------- B4: эскиз обзора карточек ----------
fig, ax = plt.subplots(figsize=(12, 7), facecolor="white")
ax.set_xlim(0, 120); ax.set_ylim(0, 70); ax.axis("off")


def box(x, y, w, h, title, body="", fc="#f3f6fb", ec="#c8d3e3", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec=ec, lw=1.2))
    ax.text(x + 1.2, y + h - 2.2, title, fontsize=10, fontweight="bold", color=tc, va="top")
    if body:
        ax.text(x + 1.2, y + h - 6, body, fontsize=8.5, color=INK2, va="top", linespacing=1.4)


ax.text(1, 68, "Эскиз: обзор карточек дежурной смены (iavd_incidents_raw)", fontsize=14, fontweight="bold", va="top")
box(1, 50, 118, 13, "")
for i, (lbl, val, col) in enumerate([("Карточек за смену", "1 274", INK), ("Доля FP", "63 %", INK),
                                       ("Реальных инцидентов", "41", ORANGE), ("Просрочено SLA", "29 %", INK)]):
    ax.text(4 + i * 29, 60.5, lbl, fontsize=9, color=INK2, va="top")
    ax.text(4 + i * 29, 57.5, val, fontsize=22, fontweight="bold", color=col, va="top")
box(1, 18, 70, 29, "Очередь карточек (таблица)",
    "EntityId | Правило | Критичность | Вердикт\n"
    "------------------------------------------\n"
    "302111  | Nad_Attacks           | ● Высокая   | —\n"
    "302112  | GL_FW_S04_Port_Scan   | ● Средняя   | FP\n")
ax.add_patch(plt.Rectangle((2.2, 27.3), 67.6, 2.6, color=ORANGE, alpha=.25))
ax.text(3.4, 28.6, "302113  | MTE_T1053 Sched_Task    | ● КРИТИЧЕСКАЯ | Решён ← единственная подсвеченная строка",
        fontsize=8.5, color=INK, va="center")
box(73, 18, 46, 29, "Состав потока по вердиктам",
    "100%-столбец, цвет = Вердикт:\nсиний FP · оранжевый Решён\nбирюзовый без вердикта · жёлтый дубликат")
for x0, w, c in [(75, 25, BLUE), (100, 5, ORANGE), (105, 9, AQUA), (114, 2, YELLOW)]:
    ax.add_patch(plt.Rectangle((x0, 24), w, 6, color=c))
box(1, 1, 118, 15, "Динамика карточек по часам (линия) + фильтры справа: период · источник · линия L1/L2")
hours = cards["Час"].value_counts().sort_index().values
ax.plot(np.linspace(4, 115, 24), 3 + 9 * hours / hours.max(), color=BLUE, lw=2)
for txt, xy in [("1) преаттентивно: размер KPI\n+ один акцентный цвет", (93, 66)),
                ("2) группировка: общая плашка\n(общая область + близость)", (93, 47.6))]:
    ax.text(*xy, txt, fontsize=8, color=ORANGE, va="top", fontweight="bold")
fig.savefig(IMG / "B4_sketch.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------- B8: макет дашборда A1 + стрелки Z-паттерна ----------
tiles = [A1 / f for f in ["q1_flow.png", "q2_pareto.png", "q3_rule_matrix.png", "q4_criticality.png", "q5_sla_heatmap.png"]]
W, H = 1800, 1150
canvas = Image.new("RGB", (W, H), SURF)
kpi = Image.new("RGB", (430, 330), "#eef2f8")
canvas.paste(kpi, (10, 10))


def put(path, x, y, w, h):
    im = Image.open(path).convert("RGB")
    im.thumbnail((w, h))
    canvas.paste(im, (x, y))


put(tiles[0], 450, 10, 1340, 330)
put(tiles[1], 10, 350, 885, 420)
put(tiles[2], 905, 350, 885, 420)
put(tiles[3], 10, 780, 885, 360)
put(tiles[4], 905, 780, 885, 360)
canvas.save(IMG / "B8_dashboard_plain.png")

fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
ax.imshow(canvas); ax.axis("off")
for i, (lbl, val) in enumerate([("Карточек", "240 295"), ("Доля FP", "62,7 %"), ("Реальных", "11,9 %"), ("SLA просрочен", "29,2 %")]):
    ax.text(30, 50 + i * 75, lbl, fontsize=12, color=INK2)
    ax.text(30, 95 + i * 75, val, fontsize=24, fontweight="bold", color=ORANGE if i == 3 else INK)
arrow = dict(arrowstyle="-|>,head_width=0.8,head_length=1.4", color="#e3007a", lw=6, alpha=.85)
pts = [(120, 170), (1650, 170), (250, 600), (1650, 600), (250, 960), (1650, 960)]
for a, b in zip(pts[:-1], pts[1:]):
    ax.add_patch(FancyArrowPatch(a, b, mutation_scale=18, **arrow))
for i, p in enumerate(pts[::2]):
    ax.text(p[0] - 70, p[1] - 30, str(i + 1), fontsize=26, fontweight="bold", color="white",
            bbox=dict(boxstyle="circle", fc="#e3007a", ec="none"))
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(IMG / "B8_dashboard_Z.png"); plt.close(fig)

# ---------- B9: квартет Энскомба ----------
x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
Q = {"I": (x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
     "II": (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
     "III": (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
     "IV": ([8] * 7 + [19] + [8] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])}
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4), sharex=True, sharey=True, facecolor=SURF)
for a, (k, (xx, yy)) in zip(axs, Q.items()):
    a.scatter(xx, yy, color=BLUE, s=36, zorder=3)
    a.plot([3, 20], [3 + .5 * 3, 3 + .5 * 20], color=INK2, ls="--", lw=1)
    r = np.corrcoef(xx, yy)[0, 1]
    a.set_title(f"Набор {k}: r = {r:.3f}, ȳ = {np.mean(yy):.2f}", fontsize=10, loc="left")
    a.set_facecolor(SURF); a.grid(color=GRID, lw=.6)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(IMG / "B9_anscombe.png", dpi=130); plt.close(fig)

print("ok; top rules:", top.head(3).to_dict(), "total", len(cards))
