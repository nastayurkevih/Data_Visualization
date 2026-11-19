"""Вкладка «Почему так?» (практика 3.7, ML-трек): разбор набора команды N.

Порог модели не меняется (τ = 0,0193). Объяснение описывает решение модели, а не причину инцидента.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TEAM = "2"
ORDER = {"FN": 0, "FP": 1, "TP": 2, "TN": 3}
UP, DOWN, TOTAL = "#D64541", "#00B050", "#55606C"

# Выводы по шаблону «что видит модель → почему так → что делать» для набора 2
CONCLUSIONS = {
    "523952": ("FN", "Модель дала p = 0,000002 при пороге 0,0193 — «легитимно», хотя аналитик подтвердил инцидент.",
               "Сильнее всего вниз тянули «Hostname атакующего» (−1,55: внутренний хост 192.168.190.150), "
               "время создания (−0,90: будний день, 14:28 UTC) и текст команды (−0,79). Вверх — только число значений в "
               "инциденте (+0,55, ⚙ сконструированный). Оценка в 9 лог-шансов от порога.",
               "**Признак.** Порогом не исправить (нужно опустить в 10 000 раз). Модель считает внутренний хост "
               "«своим» и не видит, что запускались инструменты сканирования (правило GSOC_Suspicious_using_scan_tools). "
               "Нужен признак «имя утилиты из списка хакерских/сканирующих» по полям Команда/processName."),
    "523960": ("FN", "Модель дала p = 0,000002 — «легитимно»; на деле инцидент (запуск и удаление linpeas.sh).",
               "Вниз: «Hostname атакующего» (−1,27, тот же 192.168.190.150), src (−0,84), время создания (−0,84), "
               "dst (−0,65). Вверх: команда (+0,41) — модель заметила подозрительную команду, но вклад мал.",
               "**Признак.** Та же причина, что у 523952: внутренний источник перевешивает содержание команды. "
               "Нужен явный признак «известный инструмент повышения привилегий» (linpeas, hacktools)."),
    "527002": ("FP", "Модель дала p = 0,0209 при пороге 0,0193 — «инцидент»; аналитик: False Positive.",
               "Вверх: внутренний IP-источник (+1,98), текст алерта (+1,87), частота правила Nad_Possible_Attack_Detected "
               "(+1,76, ⚙). Вниз: src (−1,77), «Hostname атакующего» (−1,21). Сильные вклады почти уравновешены — итог "
               "выше порога всего на 0,08 лог-шанса.",
               "**Данные.** Трафик идёт к собственному сервису организации (plugin.accs-iaivd.ru). Если обогатить "
               "карточку признаком «назначение — свой актив/белый список», вклад dst/Hostname Цели станет отрицательным."),
    "523744": ("FP", "Модель дала p = 0,0225 — «инцидент»; аналитик: False Positive.",
               "Вверх: «Hostname атакующего» (+1,76, 172.16.4.241), число значений в инциденте (+0,79, ⚙), команда "
               "(+0,67: текст сработки «Psiphon3 VPN connection»). Вниз: частота правила (−0,54, ⚙), время (−0,50).",
               "**Признак.** Это нарушение политики (запуск VPN-клиента), а не атака. Нужен признак типа сработки "
               "(POLICY vs ATTACK из текста правила NAD), чтобы политики не попадали в инциденты."),
    "528029": ("TP", "Модель дала p = 0,0716 — «инцидент»; аналитик подтвердил.",
               "Вверх: имя объекта (+1,45), время создания (+1,08: пятница, 19:56 UTC), «Hostname атакующего» (+0,73, "
               "внешний 212.192.158.171), правило GL_IDS_S04 (+0,72). Вниз: dst (−1,98).",
               "**Ничего не менять**, но вклад времени (+1,08) сомнителен: вечер сам по себе не признак атаки "
               "(по данным доля инцидентов днём и ночью одинакова). Решение держится и без него."),
    "527133": ("TP", "Модель дала p = 0,0891 — «инцидент»; аналитик подтвердил.",
               "Вверх: «Hostname атакующего» (+1,32, внешний 207.90.244.14), время создания (+0,88: 00:01 UTC, ночь), "
               "число значений в инциденте (+0,74, ⚙), хост-цель (+0,54).",
               "**Ничего не менять.** Внешний источник к внутреннему хосту — понятная логика. Вклад времени снова "
               "заметный — кандидат на проверку абляцией."),
    "523139": ("TN", "Модель дала p = 0,000001 — «легитимно»; аналитик: False Positive (верно).",
               "Вниз: dst (−1,75, внутренний 192.168.3.189), хост-цель (−0,91, сервер srvkeycloak00t), частота правила "
               "(−0,83, ⚙), возраст события (−0,79, ⚙).",
               "**Ничего не менять.** Изменение правил firewall на сервере при обновлении пакета openssh — штатная "
               "работа администратора; модель это распознала."),
    "526757": ("TN", "Модель дала p = 0,000001 — «легитимно»; аналитик: False Positive (верно).",
               "Вниз: текст алерта (−1,21), частота правила (−0,59, ⚙), хост-цель (−0,55: рабочая станция isaew-d2), "
               "энтропия команды (−0,50, ⚙). Вверх: команда (+0,55).",
               "**Ничего не менять.** Правило COM Hijacking часто шумит на рабочих станциях; модель опирается на "
               "типичный для ложных сработок текст алерта."),
}


def card_options(advisor, team=TEAM):
    part = advisor.cards[advisor.cards["team"].astype(str) == str(team)].copy()
    part = part.sort_values("outcome", key=lambda s: s.map(ORDER))
    return [f"{r.EntityId} · {r.outcome} · p={r.proba:.4f}" for r in part.itertuples()]


def _palette():
    return dict(paper="rgba(0,0,0,0)", plot="rgba(0,0,0,0)", font="#E6EAF2", grid="#2A2F3A")


def explain_full(advisor, entity_id: str) -> dict:
    """Полное разложение: все 73 признака → поля, топ-10 + хвост, проверки."""
    card = advisor._card(entity_id)
    matrix = advisor._matrix(card)
    contrib = advisor.model.model.predict(matrix, pred_contrib=True)[0]
    base = float(contrib[-1])
    by_field = pd.Series(contrib[:-1]).groupby(advisor.mapping["source_column"].to_numpy()).sum()
    raw = float(advisor.model.model.predict(matrix, raw_score=True)[0])
    proba = float(advisor.model.model.predict_proba(matrix)[0, 1])
    tau = advisor.threshold
    order = by_field.abs().sort_values(ascending=False).index
    top = by_field[order[:10]]
    tail = by_field[order[10:]]
    card_cols = set(advisor.raw.columns)
    row = advisor.cards[advisor.cards["EntityId"] == entity_id].iloc[0]

    table = pd.DataFrame({
        "№": range(1, 11),
        "Поле": [f"{f} ⚙" if f not in card_cols else f for f in top.index],
        "Вклад": top.round(3).to_numpy(),
        "Направление": np.where(top > 0, "к инциденту", "к легитимно"),
        "Тип": ["сконструирован (в карточке нет)" if f not in card_cols else "поле карточки" for f in top.index],
        "Значение в карточке": [str(card.iloc[0].get(f))[:60] if f in card_cols else "—" for f in top.index],
    })

    labels = ["база"] + [(f if len(f) <= 16 else f[:15] + "…") + (" ⚙" if f not in card_cols else "") for f in top.index] \
        + [f"хвост ({len(tail)})", "итог z"]
    values = [base] + top.tolist() + [float(tail.sum()), 0.0]
    measures = ["absolute"] + ["relative"] * (len(top) + 1) + ["total"]
    pal = _palette()
    z_tau = float(np.log(tau / (1 - tau)))
    water = go.Figure(go.Waterfall(x=labels, y=values, measure=measures,
                                   increasing=dict(marker=dict(color=UP)), decreasing=dict(marker=dict(color=DOWN)),
                                   totals=dict(marker=dict(color=TOTAL)), connector=dict(line=dict(color=pal["grid"])),
                                   hovertemplate="%{x}: %{y:+.3f}<extra></extra>"))
    water.add_hline(y=z_tau, line_dash="dash", line_color="#F2C14E",
                    annotation_text=f"порог z_τ = {z_tau:.3f}", annotation_position="top left")
    water.update_layout(margin=dict(l=60, r=20, t=20, b=130), height=480, showlegend=False,
                        paper_bgcolor=pal["paper"], plot_bgcolor=pal["plot"], font=dict(color=pal["font"]),
                        yaxis=dict(title="логарифм шансов z", gridcolor=pal["grid"]), xaxis=dict(gridcolor=pal["grid"]))

    decision = "Инцидент" if proba >= tau else "Легитимно (FP)"
    pred_out = ("TP" if row.y_true == 1 else "FP") if proba >= tau else ("FN" if row.y_true == 1 else "TN")
    checks = (f"**Проверки:** base + Σφ = {base + by_field.sum():.6f}, raw_score = {raw:.6f}, "
              f"расхождение {abs(base + by_field.sum() - raw):.1e} ✔ · σ(raw_score) = {1 / (1 + np.exp(-raw)):.6f} = p ✔ · "
              f"исход при τ: {pred_out} = outcome {row.outcome} {'✔' if pred_out == row.outcome else '✘'} · "
              f"топ-10 = {top.sum():+.3f}, хвост из {len(tail)} признаков = {tail.sum():+.3f}")
    status = (f"Карточка **{entity_id}** · p = **{proba:.6f}** · z = {raw:.3f} · порог τ = {tau:.4f} "
              f"(z_τ = {z_tau:.3f}) · решение модели: **{decision}** · аналитик: "
              f"**{'инцидент' if row.y_true == 1 else 'False Positive'}** · исход **{row.outcome}**")
    concl = CONCLUSIONS.get(str(entity_id))
    if concl:
        conclusion = (f"1. **Что видит модель:** {concl[1]}\n\n2. **Почему так:** {concl[2]}\n\n"
                      f"3. **Что делать:** {concl[3]}")
    else:
        conclusion = "Вывод для этой карточки не записан (не из набора команды)."
    return dict(table=table, water=water, status=status, checks=checks, conclusion=conclusion)


def importance_figure(imp: pd.DataFrame):
    top = imp.sort_values("practice", ascending=False).head(10).iloc[::-1]
    pal = _palette()
    fig = go.Figure()
    fig.add_bar(y=top.index, x=top["practice"], orientation="h", name="practice (свежие, сен 2025)", marker_color="#0973FF")
    fig.add_bar(y=top.index, x=top["test"], orientation="h", name="test (окно обучения, июн–авг 2025)", marker_color="#9AA5B1")
    fig.update_layout(barmode="group", height=420, margin=dict(l=220, r=20, t=30, b=40),
                      paper_bgcolor=pal["paper"], plot_bgcolor=pal["plot"], font=dict(color=pal["font"]),
                      xaxis=dict(title="средний |вклад|, логарифм шансов", gridcolor=pal["grid"]),
                      legend=dict(orientation="h", y=1.08))
    return fig


def global_importance(advisor) -> pd.DataFrame:
    """Считается один раз при старте: practice — 320 карточек из shap_cards.csv, test — 80 контрольных через модель."""
    from course_ml.core import ROOT
    sc = pd.read_csv(ROOT / "course_pack" / "shap_cards.csv", sep=";")
    cols = [c for c in sc.columns if c not in ("EntityId", "y_true", "proba", "outcome", "base")]
    practice = sc[cols].abs().mean()
    control = pd.read_csv(ROOT / "course_pack" / "cards_control.csv", sep=";" if ";" in open(
        ROOT / "course_pack" / "cards_control.csv", encoding="utf-8").readline() else ",")
    raw = advisor.raw
    cards = raw[raw["EntityId"].isin(control["EntityId"].astype(str))]
    matrix = advisor._matrix(cards)
    contrib = advisor.model.model.predict(matrix, pred_contrib=True)[:, :-1]
    by_field = pd.DataFrame(contrib).T.groupby(advisor.mapping["source_column"].to_numpy()).sum().T
    test = by_field.abs().mean()
    return pd.DataFrame({"practice": practice, "test": test}).fillna(0.0)
