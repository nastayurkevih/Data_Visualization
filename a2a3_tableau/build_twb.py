"""Черновые книги Tableau: out/A2_model_trust.twb и out/A3_shap.twb (ссылаются на .hyper из out/)."""
from pathlib import Path
from xml.sax.saxutils import quoteattr as q

OUT = Path(__file__).resolve().parent / "out"

# --------------------------------------------------------------------------- helpers
PARAM_DS = """
  <datasource hasconnection='false' inline='true' name='Parameters' version='18.1'>
   <aliases enabled='yes' />
   <column caption='Порог модели' datatype='real' name='[Parameter 1]' param-domain-type='range' role='measure' type='quantitative' value='0.18'>
    <calculation class='tableau' formula='0.18' />
    <range granularity='0.01' max='0.95' min='0.02' />
   </column>
  </datasource>"""


def ds(name, hyper, calcs=()):
    cols = "".join(
        f"<column caption={q(cap)} datatype='{dt}' name='[{cid}]' role='{role}' type='{typ}'>"
        f"<calculation class='tableau' formula={q(f)} /></column>"
        for cid, cap, dt, role, typ, f in calcs)
    short = name.split(".", 1)[1]
    return f"""
  <datasource caption={q(hyper.stem)} inline='true' name='{name}' version='18.1'>
   <connection class='federated'>
    <named-connections>
     <named-connection caption={q(hyper.stem)} name='hyper.{short}'>
      <connection authentication='auth-none' author-locale='ru_RU' class='hyper' dbname={q(str(hyper))} default-settings='yes' schema='Extract' sslmode='' tablename='Extract' username='tableau_internal_user' />
     </named-connection>
    </named-connections>
    <relation connection='hyper.{short}' name='Extract' table='[Extract].[Extract]' type='table' />
   </connection>{cols}
  </datasource>"""


class F:
    """Поле листа: колонка + способ использования."""
    PFX = {"None": "none", "Sum": "sum", "Count": "cnt", "Week-Trunc": "twk", "User": "usr", "Avg": "avg"}

    def __init__(self, col, dt, role, typ, der="None", disc=True):
        self.col, self.dt, self.role, self.typ, self.der = col, dt, role, typ, der
        quant = (der in ("Sum", "Count", "User", "Avg")) or not disc
        self.itype = "quantitative" if quant else ("ordinal" if typ == "ordinal" or der == "Week-Trunc" else "nominal")
        suf = "qk" if quant else ("ok" if self.itype == "ordinal" else "nk")
        self.inst = f"{self.PFX[der]}:{col}:{suf}"


def sheet(name, ds_name, mark, rows=(), cols=(), enc=(), qfilters=(), uses_param=False):
    fields = list(rows) + list(cols) + [f for _, f in enc] + [f for f, _, _ in qfilters]
    decl, inst, seen = [], [], set()
    for f in fields:
        if f.col not in seen:
            seen.add(f.col)
            decl.append(f"<column datatype='{f.dt}' name='[{f.col}]' role='{f.role}' type='{f.typ}' />")
        i = f"<column-instance column='[{f.col}]' derivation='{f.der}' name='[{f.inst}]' pivot='key' type='{f.itype}' />"
        if i not in inst:
            inst.append(i)
    ref = lambda f: f"[{ds_name}].[{f.inst}]"
    flt = "".join(
        f"<filter class='quantitative' column='{ref(f)}' included-values='in-range'>"
        + (f"<min>{lo}</min>" if lo is not None else "") + (f"<max>{hi}</max>" if hi is not None else "") + "</filter>"
        for f, lo, hi in qfilters)
    pds = "<datasource name='Parameters' />" if uses_param else ""
    pdep = ("<datasource-dependencies datasource='Parameters'><column caption='Порог модели' datatype='real' "
            "name='[Parameter 1]' param-domain-type='range' role='measure' type='quantitative' value='0.18'>"
            "<calculation class='tableau' formula='0.18' /><range granularity='0.01' max='0.95' min='0.02' />"
            "</column></datasource-dependencies>") if uses_param else ""
    encs = "".join(f"<{t} column='{ref(f)}' />" for t, f in enc)
    shelf = lambda fs: " / ".join(ref(f) for f in fs)
    return f"""
  <worksheet name={q(name)}>
   <table>
    <view>
     <datasources>{pds}<datasource name='{ds_name}' /></datasources>
     {pdep}<datasource-dependencies datasource='{ds_name}'>{''.join(decl)}{''.join(inst)}</datasource-dependencies>
     {flt}
     <aggregation value='true' />
    </view>
    <style />
    <panes>
     <pane selection-relaxation-option='selection-relaxation-allow'>
      <view><breakdown value='auto' /></view>
      <mark class='{mark}' />
      <encodings>{encs}</encodings>
     </pane>
    </panes>
    <rows>{shelf(rows)}</rows>
    <cols>{shelf(cols)}</cols>
   </table>
  </worksheet>"""


def dashboard(name, layout):
    zones = "".join(f"<zone h='{h}' id='{i + 2}' name={q(n)} w='{w}' x='{x}' y='{y}' />"
                    for i, (n, x, y, w, h) in enumerate(layout))
    return f"""
  <dashboard name={q(name)}>
   <style />
   <size maxheight='1000' maxwidth='1600' minheight='1000' minwidth='1600' />
   <zones><zone h='100000' id='1' type-v2='layout-basic' w='100000' x='0' y='0'>{zones}</zone></zones>
  </dashboard>"""


def workbook(path, datasources, sheets, dashboards):
    xml = f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook original-version='18.1' source-build='2026.2.0 (20262.26.0000.0000)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
 <datasources>{''.join(datasources)}
 </datasources>
 <worksheets>{''.join(sheets)}
 </worksheets>
 <dashboards>{''.join(dashboards)}
 </dashboards>
</workbook>
"""
    path.write_text(xml, encoding="utf-8")
    print("written", path)


# --------------------------------------------------------------------------- A2
P = "[Parameters].[Parameter 1]"
A2 = "federated.a2pred"
A2S = "federated.a2sweep"
a2_calcs = [
    ("c_outcome", "Исход", "string", "dimension", "nominal",
     f"IF [y]=1 AND [Оценка модели]>={P} THEN 'Поймано (TP)' ELSEIF [y]=1 THEN 'Пропущено (FN)' "
     f"ELSEIF [Оценка модели]>={P} THEN 'Лишняя проверка (FP)' ELSE 'Верно отсеяно (TN)' END"),
    ("c_model", "Модель говорит", "string", "dimension", "nominal", f"IIF([Оценка модели]>={P}, 'Инцидент', 'Ложное')"),
    ("c_analyst", "Аналитик говорит", "string", "dimension", "nominal", "IIF([y]=1, 'Инцидент', 'Ложное')"),
    ("c_fn", "Пропущено инцидентов", "integer", "measure", "quantitative", f"SUM(IIF([y]=1 AND [Оценка модели]<{P},1,0))"),
    ("c_miss", "Доля пропущенных", "real", "measure", "quantitative",
     f"SUM(IIF([y]=1 AND [Оценка модели]<{P},1,0)) / SUM([y])"),
    ("c_recall", "Находит инцидентов (recall)", "real", "measure", "quantitative",
     f"SUM(IIF([y]=1 AND [Оценка модели]>={P},1,0)) / SUM([y])"),
    ("c_prec", "Точность тревог", "real", "measure", "quantitative",
     f"SUM(IIF([y]=1 AND [Оценка модели]>={P},1,0)) / SUM(IIF([Оценка модели]>={P},1,0))"),
    ("c_flag", "Доля на проверку", "real", "measure", "quantitative", f"AVG(IIF([Оценка модели]>={P},1,0))"),
    ("c_bin", "Корзина оценки", "real", "dimension", "ordinal", "FLOOR([Оценка модели]*50)/50"),
    ("c_share_cls", "% карточек своего класса", "real", "measure", "quantitative",
     "COUNT([ID]) / MIN({FIXED [y]: COUNT([ID])})"),
]
f = {
    "week": F("Неделя", "datetime", "dimension", "ordinal", "Week-Trunc"),
    "cnt": F("ID", "integer", "dimension", "ordinal", "Count"),
    "y": F("y", "integer", "dimension", "ordinal", "None", disc=False),
    "outcome": F("c_outcome", "string", "dimension", "nominal"),
    "model": F("c_model", "string", "dimension", "nominal"),
    "analyst": F("c_analyst", "string", "dimension", "nominal"),
    "fn": F("c_fn", "integer", "measure", "quantitative", "User"),
    "miss": F("c_miss", "real", "measure", "quantitative", "User"),
    "recall": F("c_recall", "real", "measure", "quantitative", "User"),
    "prec": F("c_prec", "real", "measure", "quantitative", "User"),
    "flag": F("c_flag", "real", "measure", "quantitative", "User"),
    "irp": F("Категория IRP", "string", "dimension", "nominal"),
    "bin": F("c_bin", "real", "dimension", "ordinal", "None"),
    "share": F("c_share_cls", "real", "measure", "quantitative", "User"),
    "thr": F("Порог", "real", "dimension", "ordinal", "None", disc=False),
    "val": F("Значение", "real", "measure", "quantitative", "Sum"),
    "metric": F("Метрика", "string", "dimension", "nominal"),
}
a2_sheets = [
    sheet("A2 KPI", A2, "Text", enc=[("text", f["fn"]), ("text", f["miss"]), ("text", f["recall"]), ("text", f["prec"]), ("text", f["flag"])], uses_param=True),
    sheet("A2-1 Инциденты по неделям", A2, "Bar", rows=[f["cnt"]], cols=[f["week"]], enc=[("color", f["outcome"])],
          qfilters=[(f["y"], 1, 1)], uses_param=True),
    sheet("A2-2 Согласие с аналитиком", A2, "Square", rows=[f["analyst"]], cols=[f["model"]],
          enc=[("color", f["outcome"]), ("text", f["cnt"])], uses_param=True),
    sheet("A2-3 Где пропуски систематические", A2, "Bar", rows=[f["irp"]], cols=[f["miss"]], uses_param=True),
    sheet("A2-4 Цена порога", A2S, "Line", rows=[f["val"]], cols=[f["thr"]], enc=[("color", f["metric"])]),
    sheet("A2-5 Распределение оценок", A2, "Line", rows=[f["share"]], cols=[f["bin"]], enc=[("color", f["analyst"])]),
]
a2_dash = dashboard("A2 Можно ли доверять модели", [
    ("A2 KPI", 0, 0, 100000, 14000),
    ("A2-1 Инциденты по неделям", 0, 14000, 60000, 30000),
    ("A2-2 Согласие с аналитиком", 60000, 14000, 40000, 30000),
    ("A2-3 Где пропуски систематические", 0, 44000, 50000, 56000),
    ("A2-4 Цена порога", 50000, 44000, 50000, 28000),
    ("A2-5 Распределение оценок", 50000, 72000, 50000, 28000),
])
workbook(OUT / "A2_model_trust.twb",
         [PARAM_DS, ds(A2, OUT / "a2_predictions.hyper", a2_calcs), ds(A2S, OUT / "a2_sweep.hyper")],
         a2_sheets, [a2_dash])

# --------------------------------------------------------------------------- A3
I, G, C, DR = "federated.a3imp", "federated.a3grp", "federated.a3cases", "federated.a3drift"
g = {
    "rank": F("Ранг", "integer", "dimension", "ordinal", "None"),
    "feat": F("Признак", "string", "dimension", "nominal"),
    "imp": F("Средний |вклад|", "real", "measure", "quantitative", "Sum"),
    "doubt": F("Под сомнением", "string", "dimension", "nominal"),
    "crit": F("Критичность", "string", "dimension", "nominal"),
    "case": F("Случай", "string", "dimension", "nominal"),
    "order": F("Порядок", "integer", "dimension", "ordinal", "None"),
    "contrib": F("Вклад", "real", "measure", "quantitative", "Sum"),
    "dir": F("Направление", "string", "dimension", "nominal"),
    "month": F("Месяц", "string", "dimension", "nominal"),
    "metric": F("Метрика", "string", "dimension", "nominal"),
    "share": F("Доля", "real", "measure", "quantitative", "Sum"),
}
a3_sheets = [
    sheet("A3-1 На что смотрит модель (поток)", I, "Bar", rows=[g["rank"], g["feat"]], cols=[g["imp"]], enc=[("color", g["doubt"])]),
    sheet("A3-2 Признаки по группам", G, "Square", rows=[g["rank"], g["feat"]], cols=[g["crit"]],
          enc=[("color", g["imp"]), ("text", g["imp"])]),
    sheet("A3-3 Разбор карточек", C, "Bar", rows=[g["case"], g["order"], g["feat"]], cols=[g["contrib"]], enc=[("color", g["dir"])]),
    sheet("A3-4 Проверка: дрейф по времени", DR, "Bar", rows=[g["share"]], cols=[g["month"], g["metric"]], enc=[("color", g["metric"])]),
]
a3_dash = dashboard("A3 Почему модель так решила", [
    ("A3-1 На что смотрит модель (поток)", 0, 0, 50000, 50000),
    ("A3-2 Признаки по группам", 50000, 0, 50000, 50000),
    ("A3-3 Разбор карточек", 0, 50000, 60000, 50000),
    ("A3-4 Проверка: дрейф по времени", 60000, 50000, 40000, 50000),
])
workbook(OUT / "A3_shap.twb",
         [ds(I, OUT / "a3_importance.hyper"), ds(G, OUT / "a3_groups.hyper"), ds(C, OUT / "a3_cases.hyper"),
          ds(DR, OUT / "a3_drift.hyper")],
         a3_sheets, [a3_dash])
