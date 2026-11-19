"""A1: генерация черновой книги Tableau (a1/out/A1_SOC_cards.twb).

Книга ссылается на a1_cards.hyper и a1_rules.hyper абсолютными путями.
Если Tableau не найдёт файл, он предложит указать его заново — просто выберите .hyper.
"""
from pathlib import Path
from xml.sax.saxutils import quoteattr

OUT = Path(__file__).resolve().parent / "out"
CARDS, RULES = "federated.a1cards", "federated.a1rules"


def ds_xml(name, caption, hyper, calcs):
    cols = "".join(
        f"<column caption={quoteattr(cap)} datatype='{dt}' name='[{cid}]' role='measure' type='quantitative'>"
        f"<calculation class='tableau' formula={quoteattr(f)} /></column>"
        for cid, cap, dt, f in calcs)
    return f"""
  <datasource caption={quoteattr(caption)} inline='true' name='{name}' version='18.1'>
   <connection class='federated'>
    <named-connections>
     <named-connection caption={quoteattr(caption)} name='hyper.{name[10:]}'>
      <connection authentication='auth-none' author-locale='ru_RU' class='hyper' dbname={quoteattr(str(hyper))} default-settings='yes' schema='Extract' sslmode='' tablename='Extract' username='tableau_internal_user' />
     </named-connection>
    </named-connections>
    <relation connection='hyper.{name[10:]}' name='Extract' table='[Extract].[Extract]' type='table' />
   </connection>{cols}
  </datasource>"""


CARD_CALCS = [
    ("Calc_share_crit", "Доля внутри критичности", "real",
     "COUNT([EntityId]) / MIN({FIXED [Критичность]: COUNT([EntityId])})"),
    ("Calc_sla_breach", "Доля просрочки SLA", "real",
     "SUM(IIF([SLA взятия]='Просрочен',1,0)) / SUM(IIF([SLA взятия]<>'Нет данных',1,0))"),
    ("Calc_fp_share", "Доля FP", "real", "AVG([is_FP])"),
    ("Calc_tp_share", "Доля реальных инцидентов", "real", "AVG([is_TP])"),
    ("Calc_cards", "Карточек", "integer", "COUNT([EntityId])"),
]

# описание листов: (имя, источник, mark, rows, cols, encodings{тип: поле}, зависимости)
# зависимость: (column, datatype, role, type, derivation, instance_name, inst_type)


def dep(col, dt, role, typ, der, inst, itype):
    return col, dt, role, typ, der, inst, itype


D = {
    "grp": dep("Группа вердикта", "string", "dimension", "nominal", "None", "none:Группа вердикта:nk", "nominal"),
    "month": dep("Создан (МСК)", "datetime", "dimension", "ordinal", "Month-Trunc", "tmn:Создан (МСК):ok", "ordinal"),
    "cnt": dep("EntityId", "integer", "dimension", "ordinal", "Count", "cnt:EntityId:qk", "quantitative"),
    "crit": dep("Критичность", "string", "dimension", "nominal", "None", "none:Критичность:nk", "nominal"),
    "share": dep("Calc_share_crit", "real", "measure", "quantitative", "User", "usr:Calc_share_crit:qk", "quantitative"),
    "hour": dep("Час", "integer", "dimension", "ordinal", "None", "none:Час:ok", "ordinal"),
    "wd": dep("День недели №", "integer", "dimension", "ordinal", "None", "none:День недели №:ok", "ordinal"),
    "sla": dep("Calc_sla_breach", "real", "measure", "quantitative", "User", "usr:Calc_sla_breach:qk", "quantitative"),
    "kcards": dep("Calc_cards", "integer", "measure", "quantitative", "User", "usr:Calc_cards:qk", "quantitative"),
    "kfp": dep("Calc_fp_share", "real", "measure", "quantitative", "User", "usr:Calc_fp_share:qk", "quantitative"),
    "ktp": dep("Calc_tp_share", "real", "measure", "quantitative", "User", "usr:Calc_tp_share:qk", "quantitative"),
    # rules
    "rank": dep("Ранг по FP", "integer", "dimension", "ordinal", "None", "none:Ранг по FP:ok", "ordinal"),
    "rankq": dep("Ранг по FP", "integer", "dimension", "ordinal", "None", "none:Ранг по FP:qk", "quantitative"),
    "rule": dep("Правило", "string", "dimension", "nominal", "None", "none:Правило:nk", "nominal"),
    "fp": dep("FP", "integer", "measure", "quantitative", "Sum", "sum:FP:qk", "quantitative"),
    "n": dep("Карточек", "integer", "measure", "quantitative", "Sum", "sum:Карточек:qk", "quantitative"),
    "fprate": dep("Доля FP", "real", "measure", "quantitative", "Sum", "sum:Доля FP:qk", "quantitative"),
    "tp": dep("Решён", "integer", "measure", "quantitative", "Sum", "sum:Решён:qk", "quantitative"),
    "rec": dep("Рекомендация", "string", "dimension", "nominal", "None", "none:Рекомендация:nk", "nominal"),
}

SHEETS = [
    ("KPI", CARDS, "Text", [], [], [("text", "kcards"), ("text", "kfp"), ("text", "ktp"), ("text", "sla")], None),
    ("Q1 Состав потока", CARDS, "Bar", ["cnt"], ["month"], [("color", "grp")], None),
    ("Q2 Правила-шумогенераторы", RULES, "Bar", ["rank", "rule"], ["fp"], [], ("rankq", 15)),
    ("Q3 Что делать с правилом", RULES, "Circle", ["fprate"], ["n"],
     [("color", "rec"), ("size", "tp"), ("lod", "rule")], None),
    ("Q4 Критичность и вердикт", CARDS, "Bar", ["crit"], ["share"], [("color", "grp")], None),
    ("Q5 Просрочка SLA", CARDS, "Square", ["wd"], ["hour"], [("color", "sla")], None),
]


def ref(ds, key):
    return f"[{ds}].[{D[key][5]}]"


def sheet_xml(name, ds, mark, rows, cols, enc, flt):
    keys = list(dict.fromkeys(rows + cols + [k for _, k in enc] + ([flt[0]] if flt else [])))
    cols_decl, inst_decl, seen = [], [], set()
    for k in keys:
        col, dt, role, typ, der, inst, itype = D[k]
        if col not in seen:
            seen.add(col)
            cols_decl.append(f"<column datatype='{dt}' name='[{col}]' role='{role}' type='{typ}' />")
        inst_decl.append(f"<column-instance column='[{col}]' derivation='{der}' name='[{inst}]' pivot='key' type='{itype}' />")
    filt = ""
    if flt:
        filt = (f"<filter class='quantitative' column='{ref(ds, flt[0])}' included-values='in-range'>"
                f"<min>1</min><max>{flt[1]}</max></filter>")
    encs = "".join(f"<{t} column='{ref(ds, k)}' />" for t, k in enc)
    shelf = lambda ks: " / ".join(ref(ds, k) for k in ks)
    return f"""
  <worksheet name={quoteattr(name)}>
   <table>
    <view>
     <datasources><datasource name='{ds}' /></datasources>
     <datasource-dependencies datasource='{ds}'>{''.join(cols_decl)}{''.join(inst_decl)}</datasource-dependencies>
     {filt}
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


# раскладка дашборда (единицы 0..100000), Z-паттерн: KPI слева сверху → динамика → правила → детали
LAYOUT = [
    ("KPI", 0, 0, 25000, 30000),
    ("Q1 Состав потока", 25000, 0, 75000, 30000),
    ("Q2 Правила-шумогенераторы", 0, 30000, 50000, 37000),
    ("Q3 Что делать с правилом", 50000, 30000, 50000, 37000),
    ("Q4 Критичность и вердикт", 0, 67000, 50000, 33000),
    ("Q5 Просрочка SLA", 50000, 67000, 50000, 33000),
]
zones = "".join(f"<zone h='{h}' id='{i + 2}' name={quoteattr(n)} w='{w}' x='{x}' y='{y}' />"
                for i, (n, x, y, w, h) in enumerate(LAYOUT))

twb = f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook original-version='18.1' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
 <datasources>{ds_xml(CARDS, 'a1_cards', OUT / 'a1_cards.hyper', CARD_CALCS)}{ds_xml(RULES, 'a1_rules', OUT / 'a1_rules.hyper', [])}
 </datasources>
 <worksheets>{''.join(sheet_xml(*s) for s in SHEETS)}
 </worksheets>
 <dashboards>
  <dashboard name='A1 Поток карточек SOC'>
   <style />
   <size maxheight='1000' maxwidth='1600' minheight='1000' minwidth='1600' />
   <zones>
    <zone h='100000' id='1' type-v2='layout-basic' w='100000' x='0' y='0'>{zones}</zone>
   </zones>
  </dashboard>
 </dashboards>
</workbook>
"""
(OUT / "A1_SOC_cards.twb").write_text(twb, encoding="utf-8")
print("written", OUT / "A1_SOC_cards.twb")
