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
    all_rows = SH[SH.split == split]
    selected = all_rows

    if crit != "Все":
        ids = SC[
            (SC.split == split) &
            (SC.criticality == crit)
        ].entity_id

        selected = all_rows[
            all_rows.entity_id.isin(ids)
        ]

    def aggregate(rows):
        return (
            rows.assign(a=rows.shap.abs())
            .groupby("source_column")
            .a.mean()
        )

    g = aggregate(selected).nlargest(15).sort_values()

    fig = go.Figure()

    if crit != "Все":
        baseline = aggregate(all_rows).reindex(g.index)

        fig.add_bar(
            x=baseline,
            y=[ru(f) for f in g.index],
            orientation="h",
            name="Весь поток",
            marker_color=GRAY
        )

    fig.add_bar(
        x=g,
        y=[ru(f) for f in g.index],
        orientation="h",
        name=f"{crit}: {selected.entity_id.nunique()} карточек",
        marker_color=INK2 if crit == "Все" else AQUA,
        text=[f"{v:.3f}" for v in g],
        textposition="auto"
    )

    fig.update_layout(
        **LAYOUT,
        height=500,
        barmode="group",
        xaxis_title=(
            "Средний абсолютный вклад "
            "(логарифм шансов)"
        ),
        title="Какие поля оказывают наибольшее влияние?",
        showlegend=crit != "Все",
        yaxis=dict(automargin=True)
    )

    return fig



def fig_card(eid, split="productive"):
    s = SH[
        (SH.entity_id == eid) &
        (SH.split == split)
    ].copy()

    rows = SC[
        (SC.entity_id == eid) &
        (SC.split == split)
    ]

    if s.empty or len(rows) != 1:
        return (
            go.Figure().update_layout(
                **LAYOUT,
                title="Карточка не найдена или ID неоднозначен"
            ),
            "—"
        )

    row = rows.iloc[0]

    base = float(row.base)
    total = base + float(s.shap.sum())

    reconstructed = float(
        np.exp(-np.logaddexp(0, -total))
    )

    score = float(row.score)
    delta = abs(reconstructed - score)

    s["a"] = s.shap.abs()
    top = s.sort_values(
        "a", ascending=False
    ).head(10)

    rest = s.shap.sum() - top.shap.sum()

    labels = (
        ["Базовая линия"] +
        [ru(f) for f in top.source_column] +
        ["Остальные признаки", "Итог"]
    )

    vals = (
        [base] +
        top.shap.tolist() +
        [rest, 0]
    )

    measures = (
        ["absolute"] +
        ["relative"] * (len(top) + 1) +
        ["total"]
    )

    fig = go.Figure(go.Waterfall(
        orientation="h",
        y=labels,
        x=vals,
        measure=measures,
        increasing=dict(marker_color=ORANGE),
        decreasing=dict(marker_color=BLUE),
        totals=dict(marker_color=GRAY),
        connector=dict(line=dict(color=LIGHT)),
        text=[
            f"{base:.3f}",
            *[f"{v:+.3f}" for v in top.shap],
            f"{rest:+.3f}",
            f"{total:.3f}"
        ],
        textposition="auto"
    ))

    fig.add_vline(
        x=float(np.log(TAU / (1 - TAU))),
        line_dash="dash",
        line_color=INK2,
        annotation_text="Порог модели"
    )

    verdict = (
        row.verdict
        if isinstance(row.verdict, str)
        else "—"
    )

    prediction = (
        "Инцидент" if row.y_pred == 1
        else "Ложное срабатывание"
        if row.y_pred == 0 else "Неизвестно"
    )

    fig.update_layout(
        **LAYOUT,
        height=550,
        xaxis_title="Логарифм шансов инцидента",
        title=f"Почему модель так оценила карточку {eid}?",
        yaxis=dict(
            autorange="reversed",
            automargin=True
        ),
        showlegend=False
    )

    check = (
        "Пройдена"
        if delta <= 1e-6
        else "Обнаружено расхождение"
    )

    info = (
        f"**ID карточки:** {eid}  \n"
        f"**Выборка:** {split}  \n"
        f"**Правило:** {row.rule}  \n"
        f"**Критичность:** {row.criticality}  \n"
        f"**Создана:** {pd.Timestamp(row.created)}  \n"
        f"**Решение модели:** {prediction}  \n"
        f"**Вердикт аналитика:** {verdict}  \n"
        f"**Оценка модели:** {score:.6f}  \n"
        f"**Порог:** {TAU}  \n\n"
        f"### Проверка SHAP\n"
        f"**Базовая линия:** {base:.6f}  \n"
        f"**Сумма вкладов:** {s.shap.sum():.6f}  \n"
        f"**Итог в лог-шансах:** {total:.6f}  \n"
        f"**Восстановленная оценка:** {reconstructed:.6f}  \n"
        f"**Расхождение оценок:** {delta:.2e}  \n"
        f"**Проверка оценок:** {check}"
    )

    return fig, info


    # row = rows.iloc[0]
    # if s.empty:
    #     return go.Figure().update_layout(**LAYOUT, title="Карточка не найдена"), "—"
    # row = SC[SC.entity_id == eid].iloc[0]
    # s["a"] = s.shap.abs()
    # top = s.sort_values("a", ascending=False).head(10)
    # rest = s.shap.sum() - top.shap.sum()
    # top = top.iloc[::-1]
    # labels = ["Остальные признаки"] + [ru(f) for f in top.source_column]
    # vals = [rest] + top.shap.tolist()
    # fig = go.Figure(go.Waterfall(orientation="h", y=labels, x=vals, base=float(row.base),
    #                              increasing=dict(marker_color=ORANGE), decreasing=dict(marker_color=BLUE),
    #                              connector=dict(line=dict(color=LIGHT)),
    #                              hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    # fig.add_vline(x=float(np.log(TAU / (1 - TAU))), line_dash="dash", line_color=INK2, annotation_text="порог")
    # verdict = row.verdict if isinstance(row.verdict, str) else "—"
    # fig.update_layout(**LAYOUT, height=470, xaxis_title="Лог-шансы инцидента (от базовой линии к итогу)",
    #                   title=f"Карточка {eid}: оценка {row.score:.4f} → {'«Инцидент»' if row.y_pred else '«Ложное»'}; аналитик: {verdict}")
    # info = (f"**Правило:** {row.rule}  \n**Критичность:** {row.criticality}  \n"
    #         f"**Создана:** {pd.Timestamp(row.created):%d.%m.%Y %H:%M}  \n**Оценка модели:** {row.score:.4f} (порог {TAU})")
    # return fig, info


def fig_time_drift():
    s = SC[
        (SC.split == "productive") &
        SC.y.isin([0, 1]) &
        SC.y_pred.isin([0, 1])
    ].copy()

    s["Месяц"] = (
        pd.to_datetime(s.created)
        .dt.tz_localize(None)
        .dt.to_period("M")
        .astype(str)
    )

    g = s.groupby("Месяц").agg(
        n=("y_pred", "size"),
        pred=("y_pred", "mean"),
        real=("y", "mean")
    ).reset_index()

    g = g[g.n > 100]

    fig = go.Figure()

    fig.add_bar(
        x=g["Месяц"],
        y=g.pred,
        name="Прогноз модели",
        marker_color=BLUE,
        customdata=g.n,
        hovertemplate=(
            "Месяц: %{x}<br>"
            "Доля: %{y:.1%}<br>"
            "Карточек: %{customdata}<extra></extra>"
        )
    )

    fig.add_bar(
        x=g["Месяц"],
        y=g.real,
        name="Фактическая доля по разметке",
        marker_color=GRAY,
        customdata=g.n,
        hovertemplate=(
            "Месяц: %{x}<br>"
            "Доля: %{y:.1%}<br>"
            "Карточек: %{customdata}<extra></extra>"
        )
    )

    fig.update_layout(
        **LAYOUT,
        barmode="group",
        height=340,
        yaxis_tickformat=".0%",
        yaxis_title="Доля инцидентов",
        xaxis_type="category",
        legend=dict(
            orientation="h",
            y=1.15,
            x=1,
            xanchor="right"
        ),
        title="Динамика прогнозируемой и фактической доли инцидентов"
    )

    return fig

def fig_date_dependence():
    d = SH[
        (SH.split == "productive") &
        (SH.source_column == "Создан")
    ].merge(
        SC[[
            "entity_id",
            "split",
            "created",
            "y",
            "y_pred"
        ]],
        on=["split", "entity_id"],
        how="inner"
    )

    d = d[
        d.y.isin([0, 1]) &
        d.y_pred.isin([0, 1])
    ].dropna(subset=["created", "shap"])

    fig = go.Figure()

    groups = [
        (0, 0, "TN — верно отсеяно", GRAY),
        (1, 1, "TP — найдено", AQUA),
        (0, 1, "FP — ложная тревога", ORANGE),
        (1, 0, "FN — пропуск", RED)
    ]

    for y, pred, name, color in groups:
        g = d[
            (d.y == y) &
            (d.y_pred == pred)
        ]

        fig.add_scattergl(
            x=g.created,
            y=g.shap,
            mode="markers",
            name=f"{name} (n={len(g)})",
            marker=dict(
                color=color,
                size=5,
                opacity=0.55
            ),
            customdata=g.entity_id,
            hovertemplate=(
                "ID: %{customdata}<br>"
                "Дата: %{x}<br>"
                "Вклад: %{y:+.3f}<extra></extra>"
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color=GRAY
    )

    fig.update_layout(
        **LAYOUT,
        height=430,
        title="Как дата создания связана с вкладом SHAP?",
        xaxis_title="Дата создания карточки",
        yaxis_title="SHAP-вклад (логарифм шансов)"
    )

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
card_split = "productive"
f_card, card_info = fig_card(520456, card_split)
f_drift = fig_time_drift()
f_date = fig_date_dependence()


def on_a3_global(state):
    state.f_global = fig_global(state.a3_split, state.a3_crit)


def on_case(state):
    eid = CASES[state.case_sel]
    state.card_id = str(eid)
    state.card_split = "productive"

    state.f_card, state.card_info = fig_card(
        eid,
        state.card_split
    )


def on_card_id(state):
    try:
        eid = int(str(state.card_id).strip())
    except ValueError:
        notify(
            state,
            "warning",
            "Введите числовой ID карточки"
        )
        return

    state.f_card, state.card_info = fig_card(
        eid,
        state.card_split
    )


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

Выборка карточки: <|{card_split}|selector|lov={a3_splits}|dropdown|on_change=on_card_id|>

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
### Кандидат на подтверждение — карточка 520456

Наибольший вклад в повышение оценки модели
даёт поле **«Команда»** (+4,1 лог-шанса).

Модель классифицировала карточку как инцидент,
что согласуется с вердиктом аналитика «Решён».

Однако для подтверждения обоснованности
объяснения необходимо проверить фактическую
командную строку и контекст события.

Совпадение прогноза с фактической меткой
само по себе не доказывает правильность
рассуждений модели.
|>
<|card|
### Сомнительное объяснение — дата создания

В карточке **541125** дата создания внесла
положительный вклад (+2,8), при этом аналитик
поставил вердикт False Positive.

В карточке **538620** дата создания внесла
отрицательный вклад (-2,7), а модель пропустила
инцидент.

Значительное влияние абсолютной даты может
указывать на зависимость модели от временных
особенностей обучающих данных.

Для проверки этой гипотезы необходимо
исследовать зависимость SHAP-вкладов от даты
создания карточек.

SHAP выявляет потенциальную проблему,
но не доказывает наличие утечки данных.
|>
|>


<|chart|figure={f_date}|>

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
