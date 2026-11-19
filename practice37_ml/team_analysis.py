"""Разбор набора команды: 8 карточек через модель курса + глобальная важность practice vs test.

Запуск (из practice37_ml):  .venv\\Scripts\\python.exe team_analysis.py [N]
Выход: team_out/team<N>_cards.csv, team<N>_shap.csv, importance.csv, checks.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_ml  # noqa: E402,F401  # LightGBM до pandas
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.controller import Advisor  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
N = sys.argv[1] if len(sys.argv) > 1 else "2"
OUT = Path(__file__).resolve().parent / "team_out"
OUT.mkdir(exist_ok=True)
adv = Advisor()
TAU = adv.threshold
lines = [f"Набор N = {N}; модель lgbm_gate1__v001; порог τ = {TAU}"]


def full_contrib(entity):
    card = adv._card(entity)
    m = adv._matrix(card)
    c = adv.model.model.predict(m, pred_contrib=True)[0]
    vals, base = c[:-1], float(c[-1])
    by_field = pd.Series(vals).groupby(adv.mapping["source_column"].to_numpy()).sum()
    raw = float(adv.model.model.predict(m, raw_score=True)[0])
    p = float(adv.model.model.predict_proba(m)[0, 1])
    return by_field, base, raw, p, card


team = adv.cards[adv.cards["team"].astype(str) == N].copy()
order = {"FN": 0, "FP": 1, "TP": 2, "TN": 3}
team = team.sort_values(by="outcome", key=lambda s: s.map(order))
rows, shap_rows = [], []
for r in team.itertuples():
    f, base, raw, p, card = full_contrib(r.EntityId)
    s = base + f.sum()
    dec = "Инцидент" if p >= TAU else "Легитимно"
    pred_outcome = ("TP" if r.y_true == 1 else "FP") if p >= TAU else ("FN" if r.y_true == 1 else "TN")
    top = f.reindex(f.abs().sort_values(ascending=False).index)
    rows.append(dict(EntityId=r.EntityId, outcome=r.outcome, y_true=r.y_true, proba_file=r.proba, proba=p,
                     raw_score=raw, base=base, sum_phi=f.sum(), additivity=abs(s - raw),
                     sigma_check=abs(1 / (1 + np.exp(-raw)) - p), decision=dec,
                     outcome_match=pred_outcome == r.outcome, top10_sum=top.head(10).sum(),
                     tail_sum=top.iloc[10:].sum(), tail_n=len(top) - 10,
                     **{k: str(card.iloc[0].get(k))[:120] for k in
                        ["Наименование", "Пиктограмма IRP", "Критичность", "Hostname атакующего", "Hostname Цели",
                         "src", "dst", "Команда", "Алерт", "Создан"]}))
    for rank, (feat, v) in enumerate(top.items(), 1):
        shap_rows.append(dict(EntityId=r.EntityId, outcome=r.outcome, rank=rank, field=feat, shap=v))
cards = pd.DataFrame(rows)
shap = pd.DataFrame(shap_rows)
cards.to_csv(OUT / f"team{N}_cards.csv", sep=";", index=False, encoding="utf-8-sig")
shap.to_csv(OUT / f"team{N}_shap.csv", sep=";", index=False, encoding="utf-8-sig")

lines += [f"Карточек: {len(cards)}; исходы: {cards.outcome.value_counts().to_dict()}",
          f"Решение при τ совпадает с outcome: {cards.outcome_match.all()} ({cards.outcome_match.sum()}/8)",
          f"Аддитивность max|base+Σφ − raw_score| = {cards.additivity.max():.2e}",
          f"max|σ(raw_score) − proba| = {cards.sigma_check.max():.2e}",
          f"max|proba(модель) − proba(файл)| = {(cards.proba - cards.proba_file).abs().max():.2e}"]
for c in cards.itertuples():
    lines.append(f"{c.EntityId} {c.outcome}: p={c.proba:.6f} z={c.raw_score:.3f} base={c.base:.3f} "
                 f"топ-10={c.top10_sum:+.3f} хвост({c.tail_n})={c.tail_sum:+.3f}")

# глобальная важность: practice (320) — из shap_cards.csv; test (80 контрольных) — через модель
sc = pd.read_csv(Path(__file__).resolve().parent / "course_pack/shap_cards.csv", sep=";")
feat_cols = [c for c in sc.columns if c not in ("EntityId", "y_true", "proba", "outcome", "base")]
imp_p = sc[feat_cols].abs().mean()
adv.load_set("test")
test_rows = [full_contrib(e)[0] for e in adv.cards["EntityId"]]
imp_t = pd.concat(test_rows, axis=1).abs().mean(axis=1)
adv.load_set("fresh")
imp = pd.DataFrame({"practice": imp_p, "test": imp_t}).fillna(0)
imp["rank_practice"] = imp.practice.rank(ascending=False).astype(int)
imp["rank_test"] = imp.test.rank(ascending=False).astype(int)
imp = imp.sort_values("practice", ascending=False)
imp.to_csv(OUT / "importance.csv", sep=";", encoding="utf-8-sig", index_label="field")
lines.append("Топ-5 practice: " + ", ".join(f"{k} ({v:.2f})" for k, v in imp.practice.head(5).items()))
lines.append("Топ-5 test: " + ", ".join(f"{k} ({v:.2f})" for k, v in imp.test.sort_values(ascending=False).head(5).items()))
(OUT / "checks.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(cards[["EntityId", "outcome", "Наименование", "Hostname атакующего", "Hostname Цели", "src", "dst", "Команда", "Создан"]].to_string())
