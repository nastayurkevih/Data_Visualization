"""Taipy-приложение «Советчик SOC»: A2 — можно ли доверять модели, A3 — объяснение решений (SHAP).

Запуск:  .venv\\Scripts\\python.exe taipy_app\\app.py   → http://127.0.0.1:5000
Перед первым запуском: .venv\\Scripts\\python.exe taipy_app\\prepare.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from taipy.gui import Gui, notify

D = Path(__file__).resolve().parent / "data"

# ---------- палитра (нейтральная база + акценты) ----------
BLUE, ORANGE, AQUA, GRAY, LIGHT, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#9b9a94", "#d6d5cf", "#52514e"
RED = "#d03b3b"
LAYOUT = dict(template="plotly_white", font=dict(family="Segoe UI, Arial", size=12),
              margin=dict(l=10, r=10, t=50, b=10), title_x=0.01, title_font_size=15, hoverlabel=dict(bgcolor="white"))

# =====================================================================================
# A2 — доверие модели
# =====================================================================================
A2 = pd.read_parquet(D / "a2_predictions.parquet")
LAB = A2[A2.y.isin([0, 1])].copy()  # Flag_ValidLabel = 1: только размеченные (FP/Решён)
LAB["y"] = LAB["y"].astype(int)
WORK_THRESHOLD = 0.18  # = 1 − 0.82 из model_params


def confusion(df, t):
    pred = df.proba >= t
    tp = int(((df.y == 1) & pred).sum()); fn = int(((df.y == 1) & ~pred).sum())
    fp = int(((df.y == 0) & pred).sum()); tn = int(((df.y == 0) & ~pred).sum())
    return tp, fn, fp, tn


def kpis(df, t):
    tp, fn, fp, tn = confusion(df, t)
    pos = tp + fn
    return {
        "n": f"{len(df):,}".replace(",", " "),
        "missed": f"{fn} из {pos}",
        "miss_rate": f"{fn / pos:.1%}" if pos else "—",
        "recall": f"{tp / pos:.1%}" if pos else "—",
        "precision": f"{tp / (tp + fp):.1%}" if tp + fp else "—",
        "flagged": f"{(tp + fp) / len(df):.1%}" if len(df) else "—",
        "agree": f"{(tp + tn) / len(df):.1%}" if len(df) else "—",
    }


def fig_weekly(df, t):
    d = df.assign(pred=df.proba >= t)
    g = d.groupby("week").apply(lambda x: pd.Series({
        "TP": ((x.y == 1) & x.pred).sum(), "FN": ((x.y == 1) & ~x.pred).sum()}), include_groups=False).reset_index()
    g = g[(g.TP + g.FN) > 0]
    fig = go.Figure()
    fig.add_bar(x=g.week, y=g.TP, name="Поймано (TP)", marker_color=BLUE,
                hovertemplate="Неделя %{x|%d.%m}<br>Поймано: %{y}<extra></extra>")
    fig.add_bar(x=g.week, y=g.FN, name="Пропущено (FN)", marker_color=ORANGE,
                hovertemplate="Неделя %{x|%d.%m}<br>Пропущено: %{y}<extra></extra>")
    fig.update_layout(**LAYOUT, barmode="stack", height=330, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
                      title="1. Реальные инциденты по неделям: поймано / пропущено",
                      yaxis_title="Реальных инцидентов", bargap=.25)
    return fig


def fig_confusion(df, t):
    tp, fn, fp, tn = confusion(df, t)
    # цвет кодирует смысл клетки (0 — верно, 1 — лишняя проверка, 2 — пропуск), текст — число
    z = [[0, 2], [1, 0]]
    text = [[f"<b>{tp}</b><br>найден", f"<b>{fn}</b><br>ПРОПУЩЕН"],
            [f"<b>{fp}</b><br>лишняя проверка", f"<b>{tn}</b><br>верно отсеяно"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Модель: инцидент", "Модель: ложное"], y=["Аналитик: инцидент", "Аналитик: ложное"],
        text=text, texttemplate="%{text}", textfont=dict(size=13), showscale=False, xgap=4, ygap=4,
        colorscale=[[0, "#dbe8f8"], [.5, LIGHT], [1, ORANGE]], hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(**LAYOUT, height=330, title="2. Согласие с аналитиками")
    return fig


def fig_errors_by(df, t, col):
    pos = df[df.y == 1].assign(miss=lambda x: x.proba < t)
    g = pos.groupby(col).agg(n=("miss", "size"), miss=("miss", "mean")).reset_index()
    g = g[g.n >= 15].sort_values("miss")
    overall = pos.miss.mean()
    colors = [ORANGE if v > overall * 1.5 else GRAY for v in g["miss"]]
    fig = go.Figure(go.Bar(x=g["miss"], y=g[col], orientation="h", marker_color=colors,
                           text=[f"{m:.0%} из {n}" for m, n in zip(g["miss"], g.n)], textposition="outside",
                           hovertemplate="%{y}<br>Пропущено: %{x:.1%}<extra></extra>"))
    fig.add_vline(x=overall, line_dash="dash", line_color=INK2,
                  annotation_text=f"в среднем {overall:.0%}", annotation_position="top")
    fig.update_layout(**LAYOUT, height=max(300, 30 * len(g) + 90), xaxis_tickformat=".0%",
                      xaxis_range=[0, min(1, g["miss"].max() * 1.35 + .05)],
                      title="3. Где пропуски систематические (оранжевым — ≥1,5× среднего)")
    return fig


def fig_threshold(df, t):
    ts = np.round(np.arange(0.02, 0.96, 0.01), 2)
    rec, load = [], []
    for x in ts:
        tp, fn, fp, tn = confusion(df, x)
        rec.append(fn / (tp + fn)); load.append((tp + fp) / len(df))
    fig = go.Figure()
    fig.add_scatter(x=ts, y=rec, name="Доля пропущенных инцидентов", line=dict(color=ORANGE, width=2.5),
                    hovertemplate="Порог %{x}<br>Пропущено: %{y:.1%}<extra></extra>")
    fig.add_scatter(x=ts, y=load, name="Доля карточек, отправленных аналитику", line=dict(color=BLUE, width=2.5),
                    hovertemplate="Порог %{x}<br>На проверку: %{y:.1%}<extra></extra>")
    fig.add_vline(x=t, line_color="#0b0b0b", annotation_text=f"выбранный порог {t:.2f}")
    fig.add_vline(x=WORK_THRESHOLD, line_dash="dot", line_color=GRAY, annotation_text="рабочий 0,18",
                  annotation_position="bottom right")
    fig.update_layout(**LAYOUT, height=340, yaxis_tickformat=".0%", xaxis_title="Порог модели",
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
                      title="4. Цена порога: пропуски против ручной нагрузки")
    return fig


def fig_scores(df, t):
    fig = go.Figure()
    for y, name, c in [(0, "Аналитик: ложное", GRAY), (1, "Аналитик: инцидент", ORANGE)]:
        s = df[df.y == y].proba
        fig.add_histogram(x=s, name=name, marker_color=c, opacity=.75, xbins=dict(start=0, end=1, size=.02),
                          histnorm="percent", hovertemplate="Скор %{x}<br>%{y:.1f}% карточек класса<extra></extra>")
    fig.add_vline(x=t, line_color="#0b0b0b", annotation_text=f"порог {t:.2f}")
    fig.update_layout(**LAYOUT, barmode="overlay", height=330, xaxis_title="Оценка модели (y_pred_proba)",
                      yaxis_title="% карточек своего класса", legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
                      title="5. Различает ли модель классы: распределение оценок")
    return fig


# состояние A2
threshold = WORK_THRESHOLD
crit_options = ["Все"] + sorted(LAB.crit.unique().tolist())
crit_sel = "Все"
err_dims = ["Категория IRP", "Критичность", "Правило корреляции"]
err_dim = "Категория IRP"
ERR_COL = {"Категория IRP": "irp", "Критичность": "crit", "Правило корреляции": "rule"}
latency_txt = f"{A2.latency_s.median():.2f} с (p95 {A2.latency_s.quantile(.95):.2f} с)"
period_txt = f"{A2.ts.min():%d.%m.%Y} — {A2.ts.max():%d.%m.%Y}"


def a2_df(crit):
    return LAB if crit == "Все" else LAB[LAB.crit == crit]


def build_a2(t, crit, dim):
    df = a2_df(crit)
    return (kpis(df, t), fig_weekly(df, t), fig_confusion(df, t), fig_errors_by(df, t, ERR_COL[dim]),
            fig_threshold(df, t), fig_scores(df, t))


k, f_weekly, f_conf, f_err, f_thr, f_scores = build_a2(threshold, crit_sel, err_dim)

# =====================================================================================
# A3 — SHAP
# =====================================================================================
SH = pd.read_parquet(D / "a3_shap.parquet")
SC = pd.read_parquet(D / "a3_scores.parquet")
FEAT = pd.read_parquet(D / "a3_features.parquet").set_index("source_column")
TAU = 0.019259
FEAT_RU = {
    "Создан": "Дата создания карточки", "event_age_days": "Возраст события, дн.", "create_lag_s": "Задержка SIEM→SOAR, с",
    "event_duration_s": "Длительность события, с", "Hostname атакующего": "Хост-источник", "Hostname Цели": "Хост-цель",
    "freq_Наименование": "Частота правила", "Команда": "Команда (текст)", "src_is_private": "Источник — внутренний IP",
    "len_Значение Инцидента (группировка)": "Число значений в инциденте", "Алерт": "Текст алерта", "dst": "Адрес назначения",
    "Наименование": "Правило корреляции", "cmd_entropy": "Энтропия команды (обфускация)", "Организация": "Организация",
    "object.name": "Имя объекта", "src": "Адрес источника", "Конвейер SIEM": "Конвейер SIEM", "CMDLINE": "Командная строка",
}
TIME_FEATS = {"Создан", "event_age_days", "create_lag_s"}


def ru(f):
    return FEAT_RU.get(f, f)


def fig_global(split, crit):
    s = SH[SH.split == split]
    title_scope = "весь поток"
    if crit != "Все":
        ids = SC[(SC.split == split) & (SC.criticality == crit)].entity_id
        s = s[s.entity_id.isin(ids)]
        title_scope = f"критичность «{crit}»"
    g = s.assign(a=s.shap.abs(), pos=s.shap > 0).groupby("source_column").agg(a=("a", "mean"), pos=("pos", "mean"))
    g = g.sort_values("a").tail(15)
    colors = [ORANGE if f in TIME_FEATS or f == "Организация" else BLUE for f in g.index]
    fig = go.Figure(go.Bar(x=g.a, y=[ru(f) for f in g.index], orientation="h", marker_color=colors,
                           customdata=g.pos, hovertemplate="%{y}<br>Средний |вклад|: %{x:.3f}<br>Повышает риск в %{customdata:.0%} карточек<extra></extra>"))
    fig.update_layout(**LAYOUT, height=470, xaxis_title="Средний |вклад| в лог-шансы",
                      title=f"На что смотрит модель ({title_scope}); оранжевым — под сомнением")
    return fig


def fig_card(eid):
    s = SH[SH.entity_id == eid].copy()
    if s.empty:
        return go.Figure().update_layout(**LAYOUT, title="Карточка не найдена"), "—"
    row = SC[SC.entity_id == eid].iloc[0]
    s["a"] = s.shap.abs()
    top = s.sort_values("a", ascending=False).head(10)
    rest = s.shap.sum() - top.shap.sum()
    top = top.iloc[::-1]
    labels = ["Остальные признаки"] + [ru(f) for f in top.source_column]
    vals = [rest] + top.shap.tolist()
    fig = go.Figure(go.Waterfall(orientation="h", y=labels, x=vals, base=float(row.base),
                                 increasing=dict(marker_color=ORANGE), decreasing=dict(marker_color=BLUE),
                                 connector=dict(line=dict(color=LIGHT)),
                                 hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig.add_vline(x=float(np.log(TAU / (1 - TAU))), line_dash="dash", line_color=INK2, annotation_text="порог")
    verdict = row.verdict if isinstance(row.verdict, str) else "—"
    fig.update_layout(**LAYOUT, height=470, xaxis_title="Лог-шансы инцидента (от базовой линии к итогу)",
                      title=f"Карточка {eid}: оценка {row.score:.4f} → {'«Инцидент»' if row.y_pred else '«Ложное»'}; аналитик: {verdict}")
    info = (f"**Правило:** {row.rule}  \n**Критичность:** {row.criticality}  \n"
            f"**Создана:** {pd.Timestamp(row.created):%d.%m.%Y %H:%M}  \n**Оценка модели:** {row.score:.4f} (порог {TAU})")
    return fig, info


def fig_time_drift():
    s = SC[SC.split == "productive"].copy()
    s["Месяц"] = pd.to_datetime(s.created).dt.tz_localize(None).dt.to_period("M").astype(str)
    g = s.groupby("Месяц").agg(n=("y_pred", "size"), pred=("y_pred", "mean"), real=("y", "mean")).reset_index()
    g = g[g.n > 100]
    fig = go.Figure()
    fig.add_bar(x=g["Месяц"], y=g.pred, name="Модель отметила как инцидент", marker_color=BLUE)
    fig.add_bar(x=g["Месяц"], y=g.real, name="Реально инцидентов (вердикт)", marker_color=ORANGE)
    fig.update_layout(**LAYOUT, barmode="group", height=320, yaxis_tickformat=".0%", xaxis_type="category",
                      legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
                      title="Проверка: доля «инцидентов» у модели растёт со временем, а реальная — нет")
    return fig


a3_split = "productive"
a3_splits = ["productive", "test"]
a3_crit = "Все"
a3_crits = ["Все"] + sorted(SC.criticality.dropna().unique().tolist())
f_global = fig_global(a3_split, a3_crit)
CASES = {"Подтверждается: 520456 (команда)": 520456, "Сомнительно: 541125 (дата → ложная тревога)": 541125,
         "Сомнительно: 538620 (дата → пропуск инцидента)": 538620}
case_lov = list(CASES)
case_sel = case_lov[0]
card_id = "520456"
f_card, card_info = fig_card(520456)
f_drift = fig_time_drift()

# =====================================================================================
# callbacks
# =====================================================================================


def on_a2_change(state):
    (state.k, state.f_weekly, state.f_conf, state.f_err, state.f_thr, state.f_scores) = build_a2(
        float(state.threshold), state.crit_sel, state.err_dim)


def reset_threshold(state):
    state.threshold = WORK_THRESHOLD
    on_a2_change(state)


def on_a3_global(state):
    state.f_global = fig_global(state.a3_split, state.a3_crit)


def on_case(state):
    eid = CASES[state.case_sel]
    state.card_id = str(eid)
    state.f_card, state.card_info = fig_card(eid)


def on_card_id(state):
    try:
        eid = int(str(state.card_id).strip())
    except ValueError:
        notify(state, "warning", "Введите числовой ID карточки")
        return
    state.f_card, state.card_info = fig_card(eid)


# =====================================================================================
# страницы
# =====================================================================================
root = """
<|navbar|>
"""

page_a2 = """
# Можно ли доверять модели? <small>(A2, модель wlarf-dec-jun-v3, период <|{period_txt}|text|>)</small>

Модель сортирует карточки по оценке «вероятности инцидента». Карточки с оценкой выше порога идут аналитику первыми.
**Главный вопрос для SOC — сколько реальных инцидентов модель пропускает.**

<|layout|columns=1 1 1 1 1|gap=12px|
<|card|
**Пропущено инцидентов**
<|{k["missed"]}|text|class_name=h3 kpi-accent|>
<|{k["miss_rate"]}|text|> реальных инцидентов
|>
<|card|
**Находит инцидентов (recall)**
<|{k["recall"]}|text|class_name=h3|>
|>
<|card|
**Точность «тревог» (precision)**
<|{k["precision"]}|text|class_name=h3|>
|>
<|card|
**Отправлено аналитику**
<|{k["flagged"]}|text|class_name=h3|>
карточек потока
|>
<|card|
**Совпадение с аналитиком**
<|{k["agree"]}|text|class_name=h3|>
из <|{k["n"]}|text|> размеченных
|>
|>

<|layout|columns=2 1 1|gap=16px|
Порог модели: <|{threshold}|slider|min=0.02|max=0.95|step=0.01|on_change=on_a2_change|continuous=False|width=100%|> <|{threshold}|text|format=%.2f|>
<|Вернуть рабочий порог 0,18|button|on_action=reset_threshold|>

Критичность: <|{crit_sel}|selector|lov={crit_options}|dropdown|on_change=on_a2_change|>
|>

<|layout|columns=3 2|gap=16px|
<|chart|figure={f_weekly}|>

<|chart|figure={f_conf}|>
|>

<|layout|columns=1 1|gap=16px|
<|part|
Разрез ошибок: <|{err_dim}|toggle|lov={err_dims}|on_change=on_a2_change|>
<|chart|figure={f_err}|>
|>
<|part|
<|chart|figure={f_thr}|>
<|chart|figure={f_scores}|>
|>
|>

**Эксплуатация:** медианная задержка ответа модели <|{latency_txt}|text|>.
Метрики считаются только по размеченным карточкам (вердикт FP или «Решён»); спам, дубликаты и карточки без вердикта исключены.
"""

page_a3 = """
# Почему модель так решила? <small>(A3, SHAP, модель lgbm_gate1, порог 0,0193)</small>

Каждый признак карточки сдвигает оценку модели вверх (к «инциденту», оранжевый) или вниз (к «ложному», синий).
Объяснение показано на трёх уровнях: весь поток → группа похожих карточек → одна карточка.

## 1–2. Весь поток и группа карточек
<|layout|columns=1 1 3|gap=12px|
Срез: <|{a3_split}|toggle|lov={a3_splits}|on_change=on_a3_global|>

Группа (критичность): <|{a3_crit}|selector|lov={a3_crits}|dropdown|on_change=on_a3_global|>
|>
<|chart|figure={f_global}|>

## 3. Одна карточка
<|layout|columns=2 1 1|gap=12px|
Готовые случаи: <|{case_sel}|selector|lov={case_lov}|dropdown|on_change=on_case|width=100%|>

ID карточки: <|{card_id}|input|on_action=on_card_id|>

<|Показать|button|on_action=on_card_id|>
|>
<|layout|columns=3 1|gap=16px|
<|chart|figure={f_card}|>

<|card|
<|{card_info}|text|mode=markdown|>
|>
|>

## Где объяснение подтверждается, а где вызывает сомнение

<|layout|columns=1 1|gap=16px|
<|card|
### ✔ Подтверждается — карточка 520456
Главный вклад (+4,1 лог-шанса) даёт **текст выполненной команды**. Аналитик подтвердил инцидент («Решён»).
Это совпадает с практикой SOC: подозрительная командная строка — сильнейший поведенческий признак (лекция 1.2).
Среди реальных инцидентов, где команда — главный признак, модель права в 38 случаях из 68.
|>
<|card|
### ⚠ Сомнительно — признак «дата создания карточки»
Для карточки **541125** решение «инцидент» (+2,8) почти целиком дала **дата создания**, а аналитик поставил FP.
Для **538620** та же дата **утянула вниз** (−2,7) реальный инцидент — модель его пропустила.
Дата не описывает атаку: модель запомнила период обучения. Из-за этого доля «инцидентов» у модели растёт
от месяца к месяцу, хотя реальная доля не растёт (график ниже). Временные признаки дают 12% всех вкладов.
Ещё один подозрительный признак — «Организация»: по словарю полей она единая для всех карточек, а значит, не может отличать атаку от нормы.
|>
|>

<|chart|figure={f_drift}|>
"""

page_about = """
# О приложении

**Трек:** ML-инжиниринг (Taipy). Задания A2 «Инференс модели» и A3 «SHAP-датасет».

| Страница | Данные | Модель | Порог |
|---|---|---|---|
| Доверие модели (A2) | `MODEL_PREDICTIONS_target.parquet`, 19 393 прогноза, 15 839 размечено | wlarf-dec-jun-v3 | 0,18 (= 1 − 0,82) |
| Объяснение (A3) | BI-набор: `fact_shap`, `fact_score`, `dim_cards` | lgbm_gate1__v001 | 0,019259 |

Это **разные модели**: метрики A2 и вклады A3 сравнивать между собой нельзя.

- Факт: `y` = 1 — «Решён» (реальный инцидент), 0 — False Positive. Спам/дубликаты/без вердикта исключены.
- Проверка SHAP: σ(base + Σ вкладов) = score с точностью 1,5·10⁻⁷.
- Цвета: оранжевый — «к инциденту» и пропуски (то, что требует внимания), синий — «к ложному» и пойманное.
"""

pages = {"/": root, "Доверие_модели_A2": page_a2, "Объяснение_SHAP_A3": page_a3, "О_приложении": page_about}

CSS = """
.kpi-accent { color: #eb6834 !important; }
.h3 { font-size: 1.9rem; font-weight: 700; display: block; }
"""

if __name__ == "__main__":
    css_path = Path(__file__).with_name("app.css")
    css_path.write_text(CSS, encoding="utf-8")
    Gui(pages=pages).run(  # app.css рядом с app.py Taipy подключает автоматическиtitle="Советчик SOC", port=5000, dark_mode=False,
                                                  run_browser=False, use_reloader=False)
