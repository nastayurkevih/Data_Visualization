"""Четыре визуализации карточек SOC. Запуск из корня: python card_soc/charts.py."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dataset" / "iavd_incidents_raw_target.parquet"
if not DATA_PATH.is_file():
    DATA_PATH = ROOT / "Dataset/задание1 датасет карточек сок +календарь" / DATA_PATH.name
SEVERITY = ["Критическая", "Высокая", "Средняя", "Низкая", "Отсутствует"]
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
SLA = "SLA просрочен (взятие в работу)"
RULE = "Правило корреляции SIEM"
RED, GRAY, BLUE = "#B43737", "#84909E", "#376A9C"


def load_data(path=DATA_PATH):
    """Загружает только поля, нужные для дашборда; исходный файл не меняется."""
    cols = ["EntityId", "Создан", "Вердикт", "Критичность", "Тип инцидента",
            RULE, "Дата взятия в работу", SLA]
    df = pd.read_parquet(path, columns=cols)
    if not df["EntityId"].is_unique:
        raise ValueError("Обнаружены повторяющиеся EntityId")
    df["created_msk"] = df["Создан"].dt.tz_convert("Europe/Moscow")
    df["hour"] = df["created_msk"].dt.hour
    df["weekday"] = df["created_msk"].dt.dayofweek
    df["severity"] = df["Критичность"].fillna("Отсутствует")
    df["type"] = df["Тип инцидента"].fillna("Не указан")
    verdict = df["Вердикт"].astype("string").str.strip()
    df["known_verdict"] = (verdict.notna() & verdict.ne("Не указан") & verdict.ne("")).fillna(False)
    df["is_fp"] = verdict.eq("False Positive").fillna(False)
    df["sla"] = df[SLA].astype("string").str.strip().str.lower().map({"true": 1, "false": 0})
    reaction = (df["Дата взятия в работу"] - df["Создан"]).dt.total_seconds() / 60
    df["reaction_min"] = reaction.where(reaction >= 0)
    return df


def style(fig, title, x_title, y_title, height=350):
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_white",
                      font=dict(family="Segoe UI, Arial, sans-serif", size=12),
                      height=height, margin=dict(l=60, r=24, t=66, b=55),
                      xaxis_title=x_title, yaxis_title=y_title,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=10)),
                      hoverlabel=dict(namelength=-1))
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#ECEEF0", zeroline=False, automargin=True)
    return fig


def empty(title, message="Нет данных при выбранных фильтрах"):
    fig = style(go.Figure(), title, "", "")
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def severity_chart(df):
    title = "Соблюдение SLA и полнота вердиктов по критичности"
    if df.empty:
        return empty(title)
    g = df.groupby("severity").agg(total=("EntityId", "size"),
        known=("sla", "count"), violations=("sla", "sum"), verdicts=("known_verdict", "sum"))
    g = g.reindex([s for s in SEVERITY if s in g.index])
    g["sla_pct"] = 100 * g.violations / g.known.where(g.known > 0)
    g["unknown_pct"] = 100 * (g.total - g.verdicts) / g.total
    fig = go.Figure()
    fig.add_bar(x=g.index, y=g.sla_pct, name="SLA просрочен¹", marker_color=RED, text=[f"{v:.1f}%" if pd.notna(v) else "" for v in g.sla_pct], textposition="outside", cliponaxis=False,
        customdata=g[["violations", "known", "total"]].to_numpy(),
        hovertemplate="%{x}<br>Просрочено: %{y:.1f}%<br>Нарушений: %{customdata[0]:.0f}<br>Известный SLA: %{customdata[1]:.0f} из %{customdata[2]:.0f}<extra></extra>")
    fig.add_bar(x=g.index, y=g.unknown_pct, name="Вердикт не указан²", marker_color=GRAY, text=[f"{v:.1f}%" for v in g.unknown_pct], textposition="outside", cliponaxis=False,
        customdata=g.assign(unknown=g.total-g.verdicts)[["unknown", "total"]].to_numpy(),
        hovertemplate="%{x}<br>Без вердикта: %{y:.1f}%<br>%{customdata[0]:.0f} из %{customdata[1]:.0f}<extra></extra>")
    style(fig, title, "Критичность", "Доля, %", 350)
    fig.update_layout(barmode="group", margin=dict(l=65, r=30, t=90, b=55))
    fig.update_yaxes(range=[0, 100], ticksuffix="%", dtick=25)
    fig.update_traces(textfont=dict(size=11), constraintext="none")
    return fig


def sla_heatmap(df):
    title = "Когда чаще нарушается SLA взятия в работу?"
    if df.empty:
        return empty(title)
    idx = pd.MultiIndex.from_product([range(7), range(24)], names=["weekday", "hour"])
    g = df.groupby(["weekday", "hour"]).agg(total=("EntityId", "size"), known=("sla", "count"),
        violations=("sla", "sum")).reindex(idx, fill_value=0)
    # Минимум 30 карточек с известным SLA в ячейке — наш порог отображения.
    g["pct"] = 100 * g.violations / g.known.where(g.known >= 30)
    fig = go.Figure(go.Heatmap(x=list(range(24)), y=DAYS,
        z=g.pct.to_numpy().reshape(7, 24),
        customdata=g[["total", "known", "violations"]].to_numpy().reshape(7, 24, 3),
        zmin=0, zmax=100, colorscale=[[0, "#FFF5F0"], [.25, "#F4D2C7"], [.5, "#DE8B78"], [.7, "#B43737"], [1, "#721820"]],
        colorbar=dict(title="Доля, %"), hoverongaps=False,
        hovertemplate="%{y}, %{x}:00 МСК<br>Нарушения: %{z:.1f}%<br>Всего: %{customdata[0]:.0f}<br>Известный SLA: %{customdata[1]:.0f}<br>Нарушений: %{customdata[2]:.0f}<extra></extra>"))
    style(fig, title, "Час создания (МСК)", "День недели", 350)
    fig.update_xaxes(dtick=2, ticksuffix=":00")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def rules_chart(df):
    title = "Какие правила SIEM создают больше всего ложных тревог?"
    g = df.dropna(subset=[RULE]).groupby(RULE).agg(total=("EntityId", "size"),
        known=("known_verdict", "sum"), fp=("is_fp", "sum"))
    g = g[g.known >= 100].copy()
    if g.empty:
        return empty(title, "Нет правил со 100 указанными вердиктами")
    g["fp_pct"] = 100 * g.fp / g.known
    g["coverage"] = 100 * g.known / g.total
    fig = go.Figure(go.Scatter(x=g.fp, y=g.fp_pct, mode="markers", text=g.index,
        marker=dict(color=[BLUE if r in g.fp.nlargest(5).index else "#A4B1BE" for r in g.index], size=[11 if r in g.fp.nlargest(5).index else 7 for r in g.index], opacity=.85),
        customdata=g[["total", "known", "coverage"]].to_numpy(),
        hovertemplate="%{text}<br>FP: %{x}<br>Доля FP: %{y:.1f}%<br>Всего: %{customdata[0]:.0f}<br>Указанных вердиктов: %{customdata[1]:.0f} (%{customdata[2]:.1f}%)<extra></extra>"))
    style(fig, title, "Количество карточек с вердиктом FP", "FP среди указанных, %", 350)
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    fig.update_xaxes(rangemode="tozero")
    for i, (name, row) in enumerate(g.sort_values("fp", ascending=False).head(2).iterrows()):
        short = name if len(name) <= 27 else name[:24] + "…"
        fig.add_annotation(x=row.fp, y=row.fp_pct, text=short, showarrow=True,
                           arrowhead=0, ax=-45 if i == 0 else 30,
                           ay=-22 if row.fp_pct < 85 else 30,
                           font=dict(size=10, color=BLUE), bgcolor="rgba(255,255,255,0.8)")
    return fig


def reaction_chart(df):
    title = "Соответствует ли время реакции критичности?"
    g = df.groupby("severity").agg(total=("EntityId", "size"), valid=("reaction_min", "count"),
        median=("reaction_min", "median"), p90=("reaction_min", lambda s: s.quantile(.9)))
    g = g.reindex([s for s in SEVERITY if s in g.index])
    g = g[g.valid > 0].copy()
    if g.empty:
        return empty(title, "Нет пригодных значений времени реакции")
    g["coverage"] = 100 * g.valid / g.total
    labels = [f"{s} ({p:.1f}% пригодны)" for s, p in zip(g.index, g.coverage)]
    colors = [RED if s == "Критическая" else BLUE for s in g.index]
    fig = go.Figure()
    for i, (_, r) in enumerate(g.iterrows()):
        fig.add_scatter(x=[r["median"], r.p90], y=[labels[i]] * 2, mode="lines",
            line=dict(color=colors[i], width=2), hoverinfo="skip", showlegend=False)
    for metric, label, symbol in [("median", "Медиана", "circle"), ("p90", "90-й перцентиль", "circle-open")]:
        fig.add_scatter(x=g[metric], y=labels, mode="markers", name=label,
            marker=dict(color=colors, size=10, symbol=symbol, line=dict(width=2)),
            customdata=g[["valid", "total", "coverage"]].to_numpy(),
            hovertemplate="%{y}<br>Время: %{x:.2f} мин<br>Пригодных: %{customdata[0]:.0f} из %{customdata[1]:.0f}<extra></extra>")
    style(fig, title, "Минуты от создания до взятия в работу", "", 350)
    fig.update_xaxes(rangemode="tozero", showgrid=True, gridcolor="#ECEEF0")
    fig.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    return fig


def build_figures(df):
    return severity_chart(df), sla_heatmap(df), rules_chart(df), reaction_chart(df)


if __name__ == "__main__":
    df = load_data()
    figures = build_figures(df)
    # Локальная проверка графиков; сырые карточки в HTML не записываются.
    output = Path(__file__).resolve().parent / "out" / "preview.html"
    output.parent.mkdir(exist_ok=True)
    parts = [to_html(fig, full_html=False, include_plotlyjs=(i == 0))
             for i, fig in enumerate(figures)]
    output.write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>SOC — графики</title><body>'
                      + '\n'.join(parts) + '</body></html>', encoding="utf-8")
    print(f"Карточек: {len(df)}. Графиков: {len(figures)}")
    print(output)
