"""Дашборд руководителя SOC. Запуск: python -m poetry run python a1/app.py."""
import math

import pandas as pd
from taipy.gui import Gui
from charts import load_data, build_figures, SEVERITY, DAYS, RULE

ALL = 'Все'


def as_date(value):
    """Дата фильтра без времени; границы включительны."""
    return pd.Timestamp(value).date()


def select_data(data, period, severity, incident_type, rule=ALL, day=ALL, hour=ALL):
    if not period or len(period) != 2 or any(v is None for v in period):
        return data.iloc[:0]
    start, end = [as_date(v) for v in period]
    dates = data['created_msk'].dt.date
    mask = dates.between(start, end)
    if severity != ALL:
        mask &= data['severity'].eq(severity)
    if incident_type != ALL:
        mask &= data['type'].eq(incident_type)
    if rule != ALL:
        mask &= data[RULE].eq(rule)
    if day != ALL:
        mask &= data["weekday"].eq(DAYS.index(day))
    if hour != ALL:
        mask &= data["hour"].eq(int(hour))
    return data.loc[mask]


def fmt(value):
    return f'{int(value):,}'.replace(',', ' ')


def pct(numerator, denominator):
    return f'{100 * numerator / denominator:.1f}%'.replace('.', ',') if denominator else '—'


def summarize(data):
    total = len(data)
    fp = int(data['is_fp'].sum())
    known_sla = int(data['sla'].count())
    overdue = int(data['sla'].sum())
    critical = int(data['severity'].eq('Критическая').sum())
    valid = int(data['reaction_min'].count())
    return {
        'total': fmt(total), 'fp': pct(fp, total),
        'fp_note': f'{fmt(fp)} из {fmt(total)} карточек',
        'sla': pct(overdue, known_sla),
        'sla_note': f'{fmt(overdue)} из {fmt(known_sla)} с известным SLA',
        'critical': fmt(critical),
        'quality': (f'Статус SLA известен у {pct(known_sla, total)} карточек; '
                    f'неотрицательное время реакции — у {pct(valid, total)}. '
                    f'Пропуски не заменяются нулём.')
    }


DF = load_data()
DEFAULT_DATES = [DF['created_msk'].min().date(), DF['created_msk'].max().date()]
severity_options = [ALL] + SEVERITY
incident_options = [ALL] + sorted(DF['type'].unique().tolist())
dates = list(DEFAULT_DATES)
severity = ALL
incident_type = ALL
rule = day = hour = ALL
rule_options = [ALL] + sorted(DF[RULE].dropna().unique().tolist())
day_options = [ALL] + DAYS
hour_options = [ALL] + [str(h) for h in range(24)]
selection_note = 'Дополнительные фильтры не выбраны'
initial = summarize(DF)
k_total, k_fp, k_sla, k_critical = (initial[k] for k in ('total', 'fp', 'sla', 'critical'))
fp_note, sla_note, quality_note = (initial[k] for k in ('fp_note', 'sla_note', 'quality'))
f_severity, f_heatmap, f_rules, f_reaction = build_figures(DF)
plot_config = {'displayModeBar': False, 'responsive': True}


def refresh(state):
    filtered = select_data(DF, state.dates, state.severity, state.incident_type,
                           state.rule, state.day, state.hour)
    parts = []
    if state.rule != ALL:
        parts.append('Правило: ' + state.rule)
    if state.day != ALL:
        parts.append('День: ' + state.day)
    if state.hour != ALL:
        parts.append('Час: ' + state.hour + ':00 МСК')
    state.selection_note = ' · '.join(parts) or 'Дополнительные фильтры не выбраны' 
    k = summarize(filtered)
    state.k_total, state.k_fp, state.k_sla, state.k_critical = (
        k['total'], k['fp'], k['sla'], k['critical'])
    state.fp_note, state.sla_note, state.quality_note = k['fp_note'], k['sla_note'], k['quality']
    state.f_severity, state.f_heatmap, state.f_rules, state.f_reaction = build_figures(filtered)


def on_change(state, var_name, value):
    if var_name in ('dates', 'severity', 'incident_type', 'rule', 'day', 'hour'):
        refresh(state)


def reset_filters(state):
    state.dates = list(DEFAULT_DATES)
    state.severity = ALL
    state.incident_type = ALL
    state.rule = state.day = state.hour = ALL
    refresh(state)


def clear_details(state):
    state.rule = state.day = state.hour = ALL
    refresh(state)


def category(value, categories):
    """Taipy может вернуть название категории или координату на оси."""
    if isinstance(value, str) and value in categories:
        return value
    try:
        n = float(value)
        if math.isfinite(n) and -0.5 <= n < len(categories) - 0.5:
            return categories[math.floor(n + 0.5)]
    except (ValueError, TypeError):
        pass
    return None


def click_severity(state, id, payload):
    if not state.f_severity.data:
        return
    labels = list(state.f_severity.data[0].x)
    value = category(payload.get('x'), labels)
    if value in SEVERITY:
        state.severity = ALL if state.severity == value else value
        refresh(state)


def click_heatmap(state, id, payload):
    if not state.f_heatmap.data:
        return
    d = category(payload.get('y'), DAYS)
    h = category(payload.get('x'), list(range(24)))
    if d is None or h is None:
        return
    z = state.f_heatmap.data[0].z[DAYS.index(d)][h]
    if pd.isna(z):  # Не выбираем скрытые малые выборки.
        return
    if state.day == d and state.hour == str(h):
        state.day = state.hour = ALL
    else:
        state.day, state.hour = d, str(h)
    refresh(state)


def click_rule(state, id, payload):
    # on_click передает координаты. Ищем ближайшую видимую точку;
    # если клик далеко от точек или выбор неоднозначен, ничего не меняем.
    if not state.f_rules.data:
        return
    trace = state.f_rules.data[0]
    try:
        x, y = float(payload.get('x')), float(payload.get('y'))
    except (TypeError, ValueError):
        return
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    scale_x = max(max(trace.x), 1)
    distances = sorted(((float(a)-x)**2/scale_x**2 + (float(b)-y)**2/105**2, str(r))
                       for a, b, r in zip(trace.x, trace.y, trace.text))
    if not distances or distances[0][0] > .025**2:
        return
    if len(distances) > 1 and abs(distances[1][0] - distances[0][0]) < 1e-10:
        return
    selected = distances[0][1]
    state.rule = ALL if state.rule == selected else selected
    refresh(state)


page = """
# Анализ операционной эффективности SOC

<|part|class_name=subtitle|
Карточки SOC · историческая выгрузка · время МСК
|>

<|layout|columns=2 1 2 1|gap=12px|class_name=filter_row|
<|part|
<|{dates}|date_range|format=dd.MM.yyyy|label_start=Создано с|label_end=по|>
|>
<|part|
<|{severity}|selector|lov={severity_options}|dropdown|label=Критичность|width=100%|>
|>
<|part|
<|{incident_type}|selector|lov={incident_options}|dropdown|filter|label=Тип инцидента|width=100%|>
|>
<|part|
<|Сбросить фильтры|button|on_action=reset_filters|>
|>
|>

<|layout|columns=1 1 1 1|gap=12px|class_name=kpi_row|
<|part|class_name=kpi|
<|text|value=Всего карточек|class_name=kpi_label|>
<|{k_total}|text|class_name=kpi_value|>
<|text|value=С учётом всех фильтров|class_name=kpi_note|>
|>
<|part|class_name=kpi|
<|text|value=False Positive|class_name=kpi_label|>
<|{k_fp}|text|class_name=kpi_value|>
<|{fp_note}|text|class_name=kpi_note|>
|>
<|part|class_name=kpi|
<|text|value=Нарушения SLA взятия|class_name=kpi_label|>
<|{k_sla}|text|class_name=kpi_value danger|>
<|{sla_note}|text|class_name=kpi_note|>
|>
<|part|class_name=kpi|
<|text|value=Критические карточки|class_name=kpi_label|>
<|{k_critical}|text|class_name=kpi_value|>
<|text|value=По полю критичности|class_name=kpi_note|>
|>
|>

<|layout|columns=4 1 1 2|gap=12px|class_name=filter_row|
<|part|
<|{rule}|selector|lov={rule_options}|dropdown|filter|label=Правило SIEM|width=100%|>
|>
<|part|
<|{day}|selector|lov={day_options}|dropdown|label=День недели|width=100%|>
|>
<|part|
<|{hour}|selector|lov={hour_options}|dropdown|label=Час МСК|width=100%|>
|>
<|part|
<|Снять детализацию|button|on_action=clear_details|>
|>
|>
<|{selection_note}|text|class_name=selection_note|>
<|{quality_note}|text|class_name=quality_note|>

<|layout|columns=1 1|gap=18px|class_name=charts_row|
<|part|class_name=chart_panel|
<|chart|figure={f_severity}|on_click=click_severity|plot_config={plot_config}|height=350px|>
<|text|value=¹ Среди карточек с известным SLA. ² Среди всех карточек соответствующей критичности.|class_name=chart_note|>
|>
<|part|class_name=chart_panel|
<|chart|figure={f_heatmap}|on_click=click_heatmap|plot_config={plot_config}|height=350px|>
<|text|value=Пустая ячейка: менее 30 известных статусов SLA. Наведение показывает число наблюдений.|class_name=chart_note|>
|>
|>

<|layout|columns=1 1|gap=18px|class_name=charts_row|
<|part|class_name=chart_panel|
<|chart|figure={f_rules}|on_click=click_rule|plot_config={plot_config}|height=350px|>
<|text|value=Правила со 100 и более указанными вердиктами. Синим выделен топ-5 по числу FP; карточки без правила исключены.|class_name=chart_note|>
|>
<|part|class_name=chart_panel|
<|chart|figure={f_reaction}|plot_config={plot_config}|height=350px|>
<|text|value=Только неотрицательные длительности. В скобках доля пригодных наблюдений в каждой категории.|class_name=chart_note|>
|>
|>
"""

if __name__ == '__main__':
    Gui(page=page).run(
        title='SOC — операционная эффективность', host='127.0.0.1', port=5080,
        dark_mode=False, use_reloader=False)
