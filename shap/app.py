"""A3 — SHAP-датасет."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from taipy.gui import Gui, notify

D = Path(__file__).resolve().parents[1] / "taipy_app" / "data"

# ---------- палитра (нейтральная база + акценты) ----------
BLUE, ORANGE, AQUA, GRAY, LIGHT, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#9b9a94", "#d6d5cf", "#52514e"
RED = "#d03b3b"
LAYOUT = dict(template="plotly_white", font=dict(family="Segoe UI, Arial", size=12),
              margin=dict(l=10, r=10, t=50, b=10), title_x=0.01, title_font_size=15, hoverlabel=dict(bgcolor="white"))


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


if __name__ == "__main__":
    Gui(page=page_a3).run(
        title="A3 — SHAP-датасет",
        port=5001,
        dark_mode=False,
        run_browser=False,
        use_reloader=False,
    )
