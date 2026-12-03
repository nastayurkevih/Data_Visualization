"""A2 — Инференс модели."""
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from taipy.gui import Gui

D = Path(__file__).resolve().parents[1] / "taipy_app" / "data"

# ---------- палитра (нейтральная база + акценты) ----------
TEAL, RUST, GRAY = "#025F67", "#AF492E", "#BCC5CC"
LIGHT, INK2 = "#E5E9E8", "#486574"
LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Segoe UI, Arial", size=13, color="#063154"),
    margin=dict(l=20, r=20, t=22, b=55),
    legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"),
    hoverlabel=dict(bgcolor="white"),
)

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
    positive = df.y == 1
    predicted = df.proba >= t
    g = df.assign(TP=positive & predicted, FN=positive & ~predicted)
    g = g.groupby("week", as_index=False)[["TP", "FN"]].sum()

    g = g[(g.TP + g.FN) > 0]
    fig = go.Figure()
    fig.add_bar(x=g.week, y=g.TP, name="Найдено", marker_color=TEAL,
                hovertemplate="Неделя %{x|%d.%m}<br>Поймано: %{y}<extra></extra>")
    fig.add_bar(x=g.week, y=g.FN, name="Пропущено", marker_color=RUST,
                hovertemplate="Неделя %{x|%d.%m}<br>Пропущено: %{y}<extra></extra>")
    fig.update_layout(**LAYOUT, barmode="stack", height=300, bargap=.25)
    fig.update_layout(margin=dict(l=56, r=20, t=50, b=50))
    fig.update_xaxes(tickformat="%d.%m", fixedrange=True, nticks=8)
    fig.update_yaxes(title="Инциденты", gridcolor=LIGHT, fixedrange=True, rangemode="tozero")
    return fig


def format_count(value):
    return f"{value:,}".replace(",", " ")


def fig_confusion(df, t):
    tp, fn, fp, tn = confusion(df, t)
    outcomes = [
        (0, 0, tp, "Найден инцидент", "#025F67", "#ffffff"),
        (1, 0, fn, "Пропущен инцидент", RUST, "#ffffff"),
        (0, 1, fp, "Ложная тревога", "#BCC5CC", "#063154"),
        (1, 1, tn, "Верно отсеяно", "#F7F6F2", "#063154"),
    ]
    fig = go.Figure()
    for x, y, count, label, fill, ink in outcomes:
        fig.add_shape(type="rect", x0=x - .48, x1=x + .48, y0=y - .46, y1=y + .46,
                      fillcolor=fill, line_width=0)
        fig.add_annotation(x=x, y=y, showarrow=False, align="center", font=dict(color=ink),
                           text=f"<b>{format_count(count)}</b><br>{label}")
    fig.update_xaxes(tickvals=[0, 1], ticktext=["В приоритете", "Ниже порога"], range=[-.5, 1.5],
                     fixedrange=True, showgrid=False, zeroline=False, side="top")
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Инцидент", "Ложное"], range=[1.5, -.5],
                     fixedrange=True, showgrid=False, zeroline=False, automargin=True)
    fig.update_layout(**LAYOUT, height=300)
    return fig


def fig_errors_by(df, t, col):
    pos = df[df.y == 1].assign(miss=lambda x: x.proba < t)
    g = pos.groupby(col).agg(n=("miss", "size"), missed=("miss", "sum"), rate=("miss", "mean")).reset_index()
    g = g[g.n >= 15].sort_values("rate", ascending=False)
    fig = go.Figure()
    fig.update_layout(**LAYOUT, height=max(250, 62 * len(g) + 60))
    if g.empty:
        message = "В срезе нет реальных инцидентов" if pos.empty else "Нет групп с 15 и более инцидентами"
        fig.add_annotation(x=.5, y=.5, xref="paper", yref="paper", text=message, showarrow=False)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    overall = pos.miss.mean()
    rows = list(range(len(g)))
    names = ["<br>".join(wrap(str(name), width=34)) for name in g[col]]
    stats = [f"{rate:.0%} · {format_count(missed)} из {format_count(total)}"
             for rate, missed, total in zip(g.rate, g.missed, g.n)]
    fig.add_bar(x=g.rate, y=rows, orientation="h", width=.52,
                marker_color=[RUST if rate >= 1.5 * overall and rate > 0 else GRAY for rate in g.rate],
                customdata=list(zip(g[col], stats)), hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>")
    fig.add_vline(x=overall, line_dash="dot", line_color=INK2, layer="below")
    for row, stat in zip(rows, stats):
        fig.add_annotation(x=1.01, y=row, xref="paper", xanchor="left", text=stat, showarrow=False)
    fig.update_layout(margin=dict(l=20, r=152, t=38, b=48))
    fig.add_annotation(x=0, y=1.04, xref="paper", yref="paper", xanchor="left",
                       text=f"Среднее по срезу · {overall:.0%}", showarrow=False)
    fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=.25, gridcolor=LIGHT, fixedrange=True)
    fig.update_yaxes(tickvals=rows, ticktext=names, autorange="reversed", automargin=True, fixedrange=True)
    return fig


def fig_threshold(df, t):
    ts = np.round(np.arange(0.02, 0.96, 0.01), 2)
    missed, load = [], []
    for threshold in ts:
        tp, fn, fp, _ = confusion(df, threshold)
        missed.append(fn / (tp + fn) if tp + fn else None)
        load.append((tp + fp) / len(df) if len(df) else None)

    fig = go.Figure()
    for name, values, color, dash in [
        ("Инциденты ниже порога", missed, RUST, "solid"),
        ("Карточки в приоритете", load, TEAL, "dash"),
    ]:
        fig.add_scatter(x=ts, y=values, name=name, line=dict(color=color, width=3, dash=dash),
                        hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>")
    if not np.isclose(t, WORK_THRESHOLD):
        fig.add_vline(x=WORK_THRESHOLD, line_dash="dot", line_color=GRAY, layer="below")
    fig.add_vline(x=t, line_width=1, line_color=INK2, layer="below")
    tp, fn, fp, _ = confusion(df, t)
    for value, color in [(fn / (tp + fn) if tp + fn else None, RUST),
                         ((tp + fp) / len(df) if len(df) else None, TEAL)]:
        if value is not None:
            fig.add_scatter(x=[t], y=[value], mode="markers", marker=dict(color=color, size=9),
                            showlegend=False, hoverinfo="skip")
    fig.update_layout(**LAYOUT, height=330, hovermode="x unified")
    fig.update_layout(margin=dict(l=58, r=24, t=55, b=64))
    fig.update_xaxes(title="Порог модели", tickformat=".2f", dtick=.2, fixedrange=True, showgrid=False)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=.25, gridcolor=LIGHT, fixedrange=True)
    return fig


def fig_scores(df):
    edges = np.linspace(0, 1, 11)
    labels = [f"{lo:.1f}–{hi:.1f}" for lo, hi in zip(edges[:-1], edges[1:])]
    fig = go.Figure()
    for verdict, name, color in [(0, "Ложная тревога", GRAY), (1, "Инцидент", TEAL)]:
        scores = df.loc[df.y == verdict, "proba"].dropna()
        counts, _ = np.histogram(scores, bins=edges)
        shares = counts / len(scores) if len(scores) else [None] * len(counts)
        fig.add_bar(x=labels, y=shares, name=name, marker_color=color, customdata=counts,
                    hovertemplate="%{x}<br>%{y:.1%} · %{customdata} карточек<extra>%{fullData.name}</extra>")
    fig.update_layout(**LAYOUT, height=340, barmode="group")
    fig.update_layout(margin=dict(l=58, r=20, t=55, b=70))
    fig.update_xaxes(title="Оценка модели", fixedrange=True, automargin=True)
    fig.update_yaxes(title="Доля внутри группы", tickformat=".0%", gridcolor=LIGHT, fixedrange=True)
    return fig


# состояние A2
threshold = WORK_THRESHOLD
crit_options = ["Все"] + sorted(LAB.crit.unique().tolist())
crit_sel = "Все"
err_dims = ["Категория IRP", "Критичность", "Правило корреляции"]
err_dim = "Категория IRP"
ERR_COL = {"Категория IRP": "irp", "Критичность": "crit", "Правило корреляции": "rule"}


def a2_df(crit):
    return LAB if crit == "Все" else LAB[LAB.crit == crit]


def build_a2(t, crit, dim):
    df = a2_df(crit)
    return (kpis(df, t), fig_weekly(df, t), fig_confusion(df, t), fig_errors_by(df, t, ERR_COL[dim]),
            fig_threshold(df, t), fig_scores(df))


k, f_weekly, f_conf, f_err, f_thr, f_scores = build_a2(threshold, crit_sel, err_dim)


def on_a2_change(state):
    (state.k, state.f_weekly, state.f_conf, state.f_err, state.f_thr, state.f_scores) = build_a2(
        float(state.threshold), state.crit_sel, state.err_dim)


def reset_threshold(state):
    state.threshold = WORK_THRESHOLD
    on_a2_change(state)


page_a2 = """
<|part|class_name=a2-page|
# Можно ли доверять модели?

<|layout|columns=1.5 1 1 1 1|gap=12px|class_name=a2-kpis|
<|part|class_name=a2-missed|
Пропущено инцидентов
<|{k["missed"]}|text|class_name=h3|>
<|{k["miss_rate"]}|text|> реальных инцидентов
|>
<|card|
Найдено инцидентов
<|{k["recall"]}|text|class_name=h3|>
|>
<|card|
Подтвердилось тревог
<|{k["precision"]}|text|class_name=h3|>
|>
<|card|
Карточки в приоритете
<|{k["flagged"]}|text|class_name=h3|>
|>
<|card|
Совпадение с аналитиком
<|{k["agree"]}|text|class_name=h3|>
|>
|>

<|layout|columns=2 1 1|gap=16px|class_name=a2-controls|
<|part|
Порог <|{threshold}|text|format=%.2f|>
<|{threshold}|slider|min=0.02|max=0.95|step=0.01|on_change=on_a2_change|continuous=False|width=100%|>
|>
<|Вернуть порог 0,18|button|on_action=reset_threshold|>
<|{crit_sel}|selector|label=Критичность|lov={crit_options}|dropdown|on_change=on_a2_change|>
|>

<|layout|columns=1.2 1|gap=16px|class_name=a2-grid|
<|part|class_name=a2-panel|
## Инциденты по неделям
<|chart|figure={f_weekly}|config={chart_config}|>
|>
<|part|class_name=a2-panel|
## Согласие с аналитиками
<|chart|figure={f_conf}|config={chart_config}|>
|>
|>

<|part|class_name=a2-panel|
## Где чаще пропускают инциденты
<|{err_dim}|selector|label=Разрез|lov={err_dims}|dropdown|on_change=on_a2_change|>
<|chart|figure={f_err}|config={chart_config}|>
|>

<|layout|columns=1 1|gap=16px|class_name=a2-grid|
<|part|class_name=a2-panel|
## Что меняет порог
Слева риск пропуска ниже, карточек для проверки больше.
<|chart|figure={f_thr}|config={chart_config}|>
|>
<|part|class_name=a2-panel|
## Как различаются оценки
Каждый цвет показывает долю карточек внутри своего вердикта.
<|chart|figure={f_scores}|config={chart_config}|>
|>
|>
|>
"""

chart_config = dict(displayModeBar=False, scrollZoom=False)


if __name__ == "__main__":
    Gui(page=page_a2).run(
        title="A2 — Инференс модели",
        port=5000,
        dark_mode=False,
        run_browser=False,
        use_reloader=False,
    )
