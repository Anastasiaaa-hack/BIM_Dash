import io
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

import pilot_logic as L

# ----------------------------------------------------------------------------
# Данные (один раз при старте)
# ----------------------------------------------------------------------------
JOURNAL_FILE = os.environ.get("JOURNAL_FILE")
SEG_WINDOW = int(os.environ.get("SEGMENT_WINDOW_DAYS", 180))
if JOURNAL_FILE:
    print("Читаю журнал:", JOURNAL_FILE)
    RAW, SOURCE = L.read_journal(JOURNAL_FILE), os.path.basename(JOURNAL_FILE)
else:
    print("JOURNAL_FILE не задан — демо-данные")
    RAW, SOURCE = L.make_demo_journal(), "демо-данные"
P = L.prepare(RAW)
del RAW

_ext0 = L.extended_segments(P, SEG_WINDOW, 2)
SEG_DF = _ext0["seg"] if "error" not in _ext0 else None
SEG_MAP = SEG_DF.segment.to_dict() if SEG_DF is not None else {}
ALL_USERS = sorted(P.presence.user_id.unique())
ALL_FUNCS = sorted(P.work.func.dropna().unique())
print(f"Готово: {len(P.journal):,} записей, {len(ALL_USERS)} пользователей, период {P.START.date()} – {P.END.date()}")

PALETTE = ["#087877", "#D9822B", "#6654A3", "#4D6072", "#C44E52", "#8C8C8C"]
SEG_COLORS = dict(zip(L.SEGMENTS, PALETTE[:4] + ["#B5B5B5"]))
SEG_COLORS[L.NO_SEG] = "#D0D0D0"
FREQ_COLORS = dict(zip(L.FREQ_ORDER, ["#087877", "#4FA3A2", "#D9822B", "#B5B5B5"]))
LAYOUT = dict(margin=dict(l=40, r=20, t=50, b=40), template="plotly_white", font=dict(size=13))
DEFAULT_PRESET = 180


# ----------------------------------------------------------------------------
# Контекст фильтров: cur — выбранный период, prev — предыдущий такой же длины,
# hist — вся история до конца периода (для удержания)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _ctx(start, end, funcs, segs, role, users):
    cur = L.filter_data(P, start, end, funcs, users, segs, role, SEG_MAP)
    length = cur.END - cur.START + L.DAY
    prev = L.filter_data(P, cur.START - length, cur.START - L.DAY, funcs, users, segs, role, SEG_MAP)
    hist = L.filter_data(P, None, end, funcs, users, segs, role, SEG_MAP)
    return cur, prev, hist


def get_ctx(start, end, funcs, segs, role, users):
    return _ctx(start or None, end or None, tuple(funcs or ()), tuple(segs or ()), role or "all", tuple(users or ()))


@lru_cache(maxsize=16)
def get_ext(window, min_days):
    return L.extended_segments(P, window, min_days)


@lru_cache(maxsize=16)
def get_base(lookback, min_days, k):
    return L.base_clusters(P, lookback, min_days, k)


def preset_range(preset):
    if preset == "all":
        return P.START.date().isoformat(), P.END.date().isoformat()
    start = max(P.START, P.END - pd.Timedelta(days=int(preset) - 1))
    return start.date().isoformat(), P.END.date().isoformat()


# ----------------------------------------------------------------------------
# UI-хелперы
# ----------------------------------------------------------------------------
def fmt(v):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", " ")
    if isinstance(v, (float, np.floating)):
        return f"{v:,.1f}".replace(",", " ").rstrip("0").rstrip(".") if v != int(v) else f"{int(v):,}".replace(",", " ")
    return v


def card(title, value, cur=None, prev=None, hint=None):
    delta = None
    if cur is not None and prev:
        d = (cur - prev) / prev * 100
        color = "#1a7f4b" if d > 0 else "#b3261e" if d < 0 else "#777"
        delta = html.Div(f"{'▲' if d > 0 else '▼' if d < 0 else '■'} {abs(d):.0f}% к пред. периоду (было {fmt(prev)})",
                         className="card-delta", style={"color": color})
    elif cur is not None:
        delta = html.Div("нет данных за пред. период", className="card-delta", style={"color": "#999"})
    return html.Div(className="card", title=hint, children=[
        html.Div(title, className="card-title"), html.Div(fmt(value), className="card-value"), delta])


def howto(text):
    return html.Details(className="howto", children=[html.Summary("ⓘ Как читать"), html.Div(text)])


def note(text):
    return html.Div(text, className="note")


def section(title, *children, sub=None):
    return html.Div(className="section", children=[html.H4(title), html.Div(sub, className="muted") if sub else None, *children])


def empty_fig(msg="Нет данных для выбранных фильтров"):
    f = go.Figure()
    f.add_annotation(text=msg, showarrow=False, font=dict(size=14, color="#888"))
    f.update_layout(**LAYOUT, xaxis_visible=False, yaxis_visible=False, height=320)
    return f


def table(df, page_size=12, names=None, cond=None, index_name=None):
    df = df.copy()
    if index_name:
        df.index.name = index_name
    df = df.reset_index()
    names = names or {}
    return dash_table.DataTable(
        data=df.round(2).replace({np.nan: None}).to_dict("records"),
        columns=[{"name": names.get(str(c), str(c)), "id": str(c)} for c in df.columns],
        page_size=page_size, sort_action="native", filter_action="native", export_format="csv",
        style_table={"overflowX": "auto"}, style_header={"fontWeight": 600, "background": "#F0F5F9"},
        style_cell={"fontSize": 13, "padding": "6px 10px", "textAlign": "left"},
        style_data_conditional=cond or [])


def heatmap(df, title, zmid=None, scale="YlGnBu", fmt_=".0f", height=420, log=False):
    z = np.log1p(df) if log else df
    f = px.imshow(z, aspect="auto", color_continuous_scale=scale, title=title)
    f.update_traces(text=df.values, texttemplate="%{text:" + fmt_ + "}", hovertemplate="%{y} · %{x}: %{text}<extra></extra>")
    if zmid is not None:
        f.update_coloraxes(cmid=zmid)
    f.update_coloraxes(showscale=False) if log else None
    f.update_layout(**LAYOUT, height=height)
    return f


def slider(id_, lo, hi, step, val, marks=None):
    marks = marks or {v: str(v) for v in range(lo, hi + 1, step)}
    return dcc.Slider(id=id_, min=lo, max=hi, step=step, value=val, marks=marks, tooltip={"placement": "bottom"})


def control(label, comp, hint=None):
    return html.Div(className="control", title=hint, children=[html.Label(label), comp])


# ----------------------------------------------------------------------------
# Фигуры (общие для дашборда и отчёта)
# ----------------------------------------------------------------------------
def fig_mau(cur):
    m = L.mau_table(cur, 36)
    if m.empty:
        return empty_fig()
    f = px.line(m, markers=True, color_discrete_sequence=PALETTE[:2], title="Активные пользователи по месяцам (MAU)")
    f.update_layout(**LAYOUT, yaxis_title="Пользователей", xaxis_title=None, legend_title=None, height=380)
    return f


def fig_adoption(ad):
    if ad.empty:
        return empty_fig("Нет правок в выбранных функциях/периоде")
    d = ad.sort_values("share_pct")
    f = go.Figure(go.Bar(
        x=d.share_pct, y=d.index, orientation="h", marker_color=PALETTE[0],
        text=[f"{int(u)} чел." for u in d.users], textposition="outside",
        customdata=np.c_[d.users, d.events, d.delta_pct.fillna(np.nan)],
        hovertemplate="%{y}<br>охват: %{x:.0f}% (%{customdata[0]} чел.)<br>правок: %{customdata[1]}<br>Δ пользователей: %{customdata[2]:.0f}%<extra></extra>"))
    f.update_layout(**LAYOUT, title="Охват функций: % пользователей, вносящих изменения", xaxis_title="%",
                    height=380, xaxis_range=[0, max(100, d.share_pct.max() * 1.15)])
    return f


def fig_seg_dist(fr):
    if fr.empty:
        return empty_fig()
    c = fr.segment.value_counts().reindex(L.SEGMENTS + [L.NO_SEG]).dropna().reset_index()
    c.columns = ["segment", "n"]
    f = px.bar(c, x="n", y="segment", orientation="h", color="segment", color_discrete_map=SEG_COLORS,
               text="n", title="Пользователи по сегментам")
    f.update_layout(**LAYOUT, height=380, showlegend=False, xaxis_title="Пользователей", yaxis_title=None,
                    yaxis=dict(autorange="reversed"))
    return f


def fig_freq(fr):
    if fr.empty:
        return empty_fig()
    c = fr.freq.value_counts().reindex(L.FREQ_ORDER).fillna(0).reset_index()
    c.columns = ["freq", "n"]
    f = px.bar(c, x="n", y="freq", orientation="h", color="freq", color_discrete_map=FREQ_COLORS, text="n",
               title="Как часто пользуются (доля рабочих дней периода)")
    f.update_layout(**LAYOUT, height=380, showlegend=False, xaxis_title="Пользователей", yaxis_title=None,
                    yaxis=dict(autorange="reversed"))
    return f


def fig_hist(fr):
    if fr.empty:
        return empty_fig()
    f = px.histogram(fr.reset_index(), x="active_days", color="role", nbins=30, barmode="stack",
                     color_discrete_sequence=PALETTE, title="Распределение пользователей по числу активных дней")
    f.update_layout(**LAYOUT, height=380, xaxis_title="Активных дней в периоде", yaxis_title="Пользователей", legend_title=None)
    return f


def fig_freq_seg(fr):
    if fr.empty:
        return empty_fig()
    c = fr.groupby(["segment", "freq"]).size().reset_index(name="n")
    f = px.bar(c, x="segment", y="n", color="freq", color_discrete_map=FREQ_COLORS, title="Частота использования внутри сегментов",
               category_orders={"segment": L.SEGMENTS + [L.NO_SEG], "freq": L.FREQ_ORDER})
    f.update_layout(**LAYOUT, height=380, xaxis_title=None, yaxis_title="Пользователей", legend_title=None)
    return f


def fig_km(hist, gap):
    curves, _ = L.retention(hist, gap) if len(hist.presence) > 10 else ({}, None)
    if not curves:
        return empty_fig("Недостаточно данных для кривой удержания")
    f = go.Figure()
    for (g, c), col in zip(curves.items(), PALETTE):
        f.add_trace(go.Scatter(x=c["t"], y=c["s"], mode="lines", line=dict(shape="hv", width=3, color=col), name=f"{g} (n={c['n']})"))
    f.add_hline(y=50, line_dash="dot", line_color="#999")
    f.update_layout(**LAYOUT, title=f"Удержание (Каплан–Мейер): уход = {gap}+ дн. без активности", xaxis_title="Дней с первой активности",
                    yaxis_title="Ещё не ушли, %", yaxis_range=[0, 102], height=400)
    return f


def fig_cohorts(hist, gap):
    try:
        _, ret = L.retention(hist, gap)
    except Exception:
        ret = pd.DataFrame()
    if ret is None or ret.empty:
        return empty_fig("Недостаточно данных для когорт (нужны когорты n ≥ 5)")
    return heatmap(ret, "Когорты: % активных по кварталам после первого входа", height=400)


# ----------------------------------------------------------------------------
# Раскладка: фильтры
# ----------------------------------------------------------------------------
_s0, _e0 = preset_range(DEFAULT_PRESET)
FILTERS = [Input("f-period", "start_date"), Input("f-period", "end_date"), Input("f-funcs", "value"),
           Input("f-segs", "value"), Input("f-role", "value"), Input("f-users", "value")]
FILTER_STATE = [State(i.component_id, i.component_property) for i in FILTERS]

filters_bar = html.Div(className="filters", children=[
    html.Div(className="filters-row", children=[
        html.Div(className="f", children=[html.Label("Быстрый период"), dcc.Dropdown(
            id="f-preset", clearable=False, value=DEFAULT_PRESET, style={"width": 150},
            options=[{"label": "30 дней", "value": 30}, {"label": "90 дней", "value": 90}, {"label": "180 дней", "value": 180},
                     {"label": "365 дней", "value": 365}, {"label": "Весь журнал", "value": "all"}])]),
        html.Div(className="f", children=[html.Label("Период"), dcc.DatePickerRange(
            id="f-period", start_date=_s0, end_date=_e0, min_date_allowed=P.START.date(), max_date_allowed=P.END.date(),
            display_format="DD.MM.YYYY", start_date_placeholder_text="с", end_date_placeholder_text="по")]),
        html.Div(className="f", title="При выборе функции учитываются только правки в ней (сессии к функциям не привязать)",
                 children=[html.Label("Функция системы"), dcc.Dropdown(id="f-funcs", multi=True, options=ALL_FUNCS, placeholder="Все", style={"minWidth": 220})]),
        html.Div(className="f", title="Сегмент рассчитан по последним %d дням и не зависит от периода" % SEG_WINDOW,
                 children=[html.Label("Сегмент"), dcc.Dropdown(id="f-segs", multi=True, options=L.SEGMENTS + [L.NO_SEG], placeholder="Все", style={"minWidth": 220})]),
        html.Div(className="f", children=[html.Label("Тип пользователя"), dcc.Dropdown(
            id="f-role", clearable=False, value="all", style={"width": 180},
            options=[{"label": v, "value": k} for k, v in L.ROLE_OPTIONS.items()])]),
        html.Div(className="f", children=[html.Label("Пользователи"), dcc.Dropdown(id="f-users", multi=True, options=ALL_USERS, placeholder="Все (поиск по имени)", style={"minWidth": 240})]),
        html.Div(className="f", children=[html.Label(" "), html.Button("✕ Очистить фильтры", id="f-clear", n_clicks=0, className="btn")]),
    ]),
    dcc.Loading(id="filter-loading", type="dot", color=PALETTE[0],
                children=html.Div(id="f-summary", className="f-summary")),
])

# ----------------------------------------------------------------------------
# Раскладка: D · A · R
# ----------------------------------------------------------------------------
tab_dash = dcc.Tab(label="1 · Дашборд", value="dash", children=[html.Div(className="pane", children=[
    html.Div(id="d-kpi", className="grid"),
    html.Div(className="row", children=[
        html.Div(className="half", children=[dcc.Graph(id="d-mau"), howto(
            "Сколько уникальных пользователей были активны в каждом месяце. «Все активные» — вошли или правили, «Вносят изменения» — только правили. "
            "Разрыв между линиями — доля потребителей информации. Последний месяц может быть неполным.")]),
        html.Div(className="half", children=[dcc.Graph(id="d-func"), howto(
            "Какая доля пользователей, вносящих изменения, работала с каждой функцией. Подсказка при наведении показывает число правок и динамику к "
            "предыдущему периоду. Низкий охват — повод проверить обучение или ценность функции.")]),
    ]),
    html.Div(className="row", children=[
        html.Div(className="half", children=[dcc.Graph(id="d-freq"), howto(
            "Как часто пользователи появляются в системе: активные дни / рабочие дни периода."
            )]),
        html.Div(className="half", children=[dcc.Graph(id="d-seg"), howto(
            "Поведенческие сегменты (по последним %d дням). Показывает, из каких типов пользователей состоит выборка. Подробности — Анализ → Сегменты." % SEG_WINDOW)]),
    ]),
])])

_an = lambda *c: html.Div(className="pane", children=list(c))
tab_an_who = dcc.Tab(label="Кто чем пользуется", value="who", children=_an(
    section("Внедрение функций", html.Div(id="a-adopt-table"), howto(
        "По строке на функцию: сколько пользователей с ней работало, какая доля это от вносящих изменения, сколько правок и сколько активных дней "
        "у типичного пользователя функции. Δ — изменение числа пользователей к предыдущему периоду (красное ≤ −20%, зелёное ≥ +20%).")),
    section("Кто работает с какими функциями", control("Показать пользователей (топ по правкам)", slider("a-top", 10, 60, 10, 30)),
            dcc.Graph(id="a-ufm"), howto(
        "Строки — самые активные пользователи, столбцы — функции, в ячейке число правок. "
        "Позволяет увидеть «универсалов» и узких специалистов.")),
    section("Какая доля сегмента использует функцию", dcc.Graph(id="a-sfm"), howto(
        "Для каждого сегмента — % его пользователей, работавших с функцией. Помогает понять, какая функция чья."))))

tab_an_freq = dcc.Tab(label="Как часто", value="freq", children=_an(
    html.Div(className="row", children=[
        html.Div(className="half", children=[dcc.Graph(id="a-hist"), howto("Сколько пользователей работало 1, 2, 3… дней за период. Левый «хвост» — эпизодические, правый — ядро регулярных пользователей.")]),
        html.Div(className="half", children=[dcc.Graph(id="a-freqseg"), howto("Состав каждого сегмента по частоте. Должен подтверждать, что сегменты — это действительно разная частота работы.")]),
    ]),
    section("Когда работают", dcc.Graph(id="a-wh"), howto("Количество событий (входы и правки) по дню недели и часу. Полезно для окон обслуживания и планирования обучений.")),
    section("Пользователи", html.Div(id="a-users-table"))))

tab_an_life = dcc.Tab(label="Жизненный цикл", value="life", children=_an(
    html.Div(className="controls", children=[control("Уход = дней без активности", slider("a-gap", 30, 180, 30, 60, {30: "30", 60: "60", 90: "90", 120: "120", 180: "180"}))]),
    html.Div(className="row", children=[
        html.Div(className="half", children=[dcc.Graph(id="a-new"), howto("Сколько пользователей впервые появилось в системе в каждом месяце периода (первая активность за всю историю журнала).")]),
        html.Div(className="half", children=[dcc.Graph(id="a-km"), howto("Какая доля новых пользователей остаётся в системе через N дней.")]),
    ]),
    dcc.Graph(id="a-coh"), howto("Строка — когорта (квартал первого входа), столбец — сколько кварталов прошло. Ячейка — % когорты, активной в этом квартале. "
                                 "Когорты n<5 и неполный квартал скрыты. Удержание считается по всей истории до конца периода (начало периода не обрезает историю)."),
    section("Зона риска", html.Div(id="a-risk"), howto(
        "Пользователи с ≥5 активными днями в предыдущие 90 дней, которых нет последние 30 дней (относительно конца периода)."
        ))))

tab_an_seg = dcc.Tab(label="Сегменты", value="seg", children=_an(
    note("Сегментация считается по всему журналу и не зависит от фильтров выше."),
    html.Div(className="controls", children=[
        control("Окно анализа, дней", slider("seg-window", 60, 365, 30, SEG_WINDOW, {60: "60", 120: "120", 180: "180", 270: "270", 365: "365"})),
        control("Мин. активных дней", slider("seg-min", 1, 10, 1, 2))]),
    html.Div(id="seg-kpi", className="grid"),
    html.Div(className="row", children=[html.Div(className="half", children=[dcc.Graph(id="seg-pca"), howto("Каждая точка — пользователь, расстояние — схожесть поведения (проекция PCA). Чётко разделённые облака — хорошие сегменты.")]),
                                        html.Div(className="half", children=[dcc.Graph(id="seg-profile"), howto("Среднее значение признака в сегменте относительно всех: синий — выше среднего, красный — ниже.")])]),
    html.Div(className="row", children=[html.Div(className="half", children=[dcc.Graph(id="seg-sil"), howto("Сравнение методов кластеризации по силуэту: чем выше, тем лучше разделение. Пунктир — выбранное k.")]),
                                        html.Div(className="half", id="seg-summary")]),
    html.Div(id="seg-users")))

tab_an_base = dcc.Tab(label="Кластеры по правкам", value="base", children=_an(
    note("Только пользователи, вносящие изменения, независимо от фильтров выше."),
    html.Div(className="controls", children=[
        control("Период, дней", slider("b-look", 30, 365, 30, 90, {30: "30", 90: "90", 180: "180", 270: "270", 365: "365"})),
        control("Мин. активных дней", slider("b-min", 1, 10, 1, 2)), control("Число кластеров", slider("b-k", 2, 6, 1, 3))]),
    html.Div(id="b-kpi", className="grid"),
    html.Div(className="row", children=[dcc.Graph(id="b-pca", className="half"), dcc.Graph(id="b-profile", className="half")]),
    html.Div(id="b-summary"),
    note("Кластеры различаются прежде всего интенсивностью и регулярностью, а не специализацией.")))

tab_an_net = dcc.Tab(label="Сотрудничество", value="net", children=_an(
    html.Div(className="controls", children=[
        control("Окно, дней", slider("n-window", 90, 730, 90, 365, {90: "90", 180: "180", 365: "365", 730: "730"})),
        control("Мин. общих объектов", slider("n-min", 1, 10, 1, 3))]),
    html.Div(id="n-kpi", className="grid"), dcc.Graph(id="g-net", style={"height": "680px"}),
    howto("Связь — общие изменённые объекты (объекты, правленные >15 людьми, исключены). Размер узла — число правок, цвет — сегмент. "
          "Модулярность ≈0 — рабочих групп нет, >0,3 — группы выражены. Учитывает фильтры выше.")))

tab_an_user = dcc.Tab(label="Карточка пользователя", value="user", children=_an(
    control("Пользователь", dcc.Dropdown(id="uc-user", placeholder="Выберите пользователя (список зависит от фильтров)", style={"width": 420})),
    html.Div(id="uc-kpi", className="grid"),
    html.Div(className="row", children=[dcc.Graph(id="uc-month", className="half"), dcc.Graph(id="uc-func", className="half")])))

tab_analysis = dcc.Tab(label="2 · Анализ", value="analysis", children=[html.Div(className="pane", children=[
    dcc.Tabs(id="an-tabs", value="who", className="subtabs", children=[tab_an_who, tab_an_freq, tab_an_life, tab_an_seg, tab_an_base, tab_an_net, tab_an_user])])])

tab_report = dcc.Tab(label="3 · Отчёт", value="report", children=[html.Div(className="pane", children=[
    html.Div(className="row", style={"alignItems": "center", "gap": "12px"}, children=[
        html.H4("Выводы по текущим фильтрам", style={"margin": 0}),
        html.Button("⬇ Excel", id="r-xlsx", n_clicks=0, className="btn"),
        html.Button("⬇ HTML-отчёт", id="r-html", n_clicks=0, className="btn"),
        dcc.Download(id="r-dl")]),
    html.Div(id="r-filters", className="muted", style={"margin": "6px 0 12px"}),
    html.Div(id="r-findings"),
    note("Выводы формируются автоматически по правилам (динамика к предыдущему периоду, охват функций, концентрация, зона риска)."),
    html.H4("Расшифровки и методология"),
    *[html.Details(className="howto", children=[html.Summary(t), html.Div(d)]) for t, d in L.GLOSSARY],
    html.H4("Ограничения данных"),
    html.Ul([html.Li("Журнал фиксирует входы и изменения; просмотр без правок в функциях не виден — «только заходят» не значит «ничего не делают»."),
             html.Li("Количество событий не равно времени работы; пакетные операции (скрипты, плагины) завышают «правки»."),
             html.Li("Сегменты и кластеры — статистическая группировка, а не должности; при низком силуэте интерпретировать осторожно."),
             html.Li("При фильтре по функции сессии лицензий не учитываются — активностью считаются только правки в выбранных функциях.")]),
])])

app = Dash(__name__, title="Анализ поведения пользователей", suppress_callback_exceptions=True)
app.layout = html.Div(className="page", children=[
    html.Div(className="header", children=[
        html.Div([html.H2("Анализ поведения пользователей")]),
        html.Div(f"Источник: {SOURCE} · журнал {P.START:%d.%m.%Y} – {P.END:%d.%m.%Y}", className="muted")]),
    filters_bar,
    dcc.Loading(
        id="main-loading", type="circle", color=PALETTE[0],
        children=dcc.Tabs(id="main-tabs", value="dash", children=[tab_dash, tab_analysis, tab_report],
                          colors={"primary": PALETTE[0]})
    ),
])

app.index_string = app.index_string.replace("</head>", """
<style>
 body{font-family:Inter,Segoe UI,Arial,sans-serif;background:#fff;color:#18293B;margin:0}
 .page{max-width:1450px;margin:0 auto;padding:0 24px 24px}
 .header{display:flex;justify-content:space-between;align-items:flex-end;padding-top:12px}
 .header h2{margin:0}.muted{color:#6b7a8a;font-size:13px}
 .filters{position:sticky;top:0;z-index:100;background:#fff;border-bottom:1px solid #e3e9ef;padding:10px 0 6px;margin-bottom:8px}
 .filters-row{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}
 .f label{display:block;font-size:12px;color:#5b6b7b;margin-bottom:3px}
 .f-summary{font-size:12.5px;color:#34495e;margin-top:8px;background:#F0F5F9;border-radius:6px;padding:6px 10px}
 .btn{background:#fff;border:1px solid #087877;color:#087877;border-radius:6px;padding:7px 14px;cursor:pointer;font-size:13px}
 .btn:hover{background:#087877;color:#fff}
 .pane{padding-top:10px}.grid{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0}
 .card{border:1px solid #dfe6ee;border-radius:10px;padding:12px 18px;min-width:180px;background:#F0F5F9}
 .card-title{font-size:12px;color:#5b6b7b}.card-value{font-size:26px;font-weight:600}.card-delta{font-size:11.5px;margin-top:2px}
 .row{display:flex;flex-wrap:wrap;gap:8px}.half{flex:1;min-width:470px}
 .controls{display:flex;gap:40px;flex-wrap:wrap;margin:14px 0 6px}.control{width:320px}.control label{font-size:13px;color:#5b6b7b}
 .note{font-size:12px;color:#6b7a8a;margin:8px 0 14px;max-width:950px}
 .howto{font-size:12.5px;color:#4a5a6a;margin:2px 0 14px}.howto summary{cursor:pointer;color:#087877}.howto div{padding:4px 0 0 16px;max-width:900px}
 .section{margin:18px 0}.error{background:#fff4e5;border:1px solid #f0c27b;border-radius:8px;padding:12px;margin:12px 0}
 .finding{border-left:4px solid #4D6072;background:#F7F9FB;padding:8px 12px;margin:8px 0;max-width:1000px;border-radius:0 6px 6px 0}
 .finding.good{border-color:#1a7f4b}.finding.warn{border-color:#D9822B;background:#FFF8EF}
 .subtabs{margin-top:4px}
</style></head>""")


# ----------------------------------------------------------------------------
# Колбэки: фильтры
# ----------------------------------------------------------------------------
@app.callback(
    Output("f-preset", "value"), Output("f-period", "start_date"), Output("f-period", "end_date"),
    Output("f-funcs", "value"), Output("f-segs", "value"), Output("f-role", "value"), Output("f-users", "value"),
    Input("f-clear", "n_clicks"), Input("f-preset", "value"), prevent_initial_call=True)
def reset_or_preset(_, preset):
    if ctx.triggered_id == "f-clear":
        s, e = preset_range(DEFAULT_PRESET)
        return DEFAULT_PRESET, s, e, [], [], "all", []
    s, e = preset_range(preset)
    return no_update, s, e, no_update, no_update, no_update, no_update


def describe_filters(start, end, funcs, segs, role, users):
    s = pd.Timestamp(start).strftime("%d.%m.%Y") if start else P.START.strftime("%d.%m.%Y")
    e = pd.Timestamp(end).strftime("%d.%m.%Y") if end else P.END.strftime("%d.%m.%Y")
    return (f"Период: {s} – {e} · Функции: {', '.join(funcs) if funcs else 'все'} · Сегменты: {', '.join(segs) if segs else 'все'} · "
            f"Тип: {L.ROLE_OPTIONS.get(role or 'all')} · Пользователи: {len(users) if users else 'все'}")


@app.callback(Output("f-summary", "children"), *FILTERS)
def update_summary(start, end, funcs, segs, role, users):
    cur, prev, _ = get_ctx(start, end, funcs, segs, role, users)
    n = cur.presence.user_id.nunique()
    msg = f"Применено → {describe_filters(start, end, funcs, segs, role, users)}  |  В выборке: {n} из {len(ALL_USERS)} пользователей"
    if n == 0:
        msg += "  ⚠ Нет данных — ослабьте фильтры или нажмите «Очистить фильтры»."
    return msg


# ----------------------------------------------------------------------------
# Колбэки: Dashboard
# ----------------------------------------------------------------------------
@app.callback(Output("d-kpi", "children"), Output("d-mau", "figure"), Output("d-func", "figure"),
              Output("d-freq", "figure"), Output("d-seg", "figure"), *FILTERS)
def update_dashboard(start, end, funcs, segs, role, users):
    cur, prev, _ = get_ctx(start, end, funcs, segs, role, users)
    m, pm = L.period_metrics(cur), L.period_metrics(prev)
    hints = {"Липкость DAU/MAU, %": "Среднее число уникальных пользователей в рабочий день / уникальные за 30 дней. Чем выше, тем чаще возвращаются.",
             "Медиана активных дней": "Типичное число дней с активностью на одного пользователя за период.",
             "Вносят изменения": "Пользователи с рабочими действиями (создание, правка, удаление).",
             "Правок на пользователя": "Среднее число правок на пользователя, вносящего изменения."}
    kp = [card(k, v, v, pm[k], hints.get(k)) for k, v in m.items()]
    ad = L.function_adoption(cur, prev)
    fr = L.user_frequency(cur, SEG_MAP)
    return kp, fig_mau(cur), fig_adoption(ad), fig_freq(fr), fig_seg_dist(fr)


# ----------------------------------------------------------------------------
# Колбэки: Analysis
# ----------------------------------------------------------------------------
@app.callback(Output("a-adopt-table", "children"), Output("a-ufm", "figure"), Output("a-sfm", "figure"),
              *FILTERS, Input("a-top", "value"))
def update_who(start, end, funcs, segs, role, users, top):
    cur, prev, _ = get_ctx(start, end, funcs, segs, role, users)
    ad = L.function_adoption(cur, prev)
    names = {"users": "Пользователей", "share_pct": "% вносящих изм.", "events": "Правок", "events_per_user": "Правок на польз.",
             "med_days": "Мед. активных дней", "users_prev": "Было в пред. периоде", "delta_pct": "Δ пользователей, %"}
    cond = [{"if": {"filter_query": "{delta_pct} <= -20", "column_id": "delta_pct"}, "color": "#b3261e", "fontWeight": 600},
            {"if": {"filter_query": "{delta_pct} >= 20", "column_id": "delta_pct"}, "color": "#1a7f4b", "fontWeight": 600}]
    tbl = table(ad, 12, names, cond, "Функция") if not ad.empty else note("Нет правок при выбранных фильтрах.")
    um = L.user_function_matrix(cur, top)
    ufm = heatmap(um, "Правки по пользователям и функциям", scale="Blues", height=max(380, 22 * len(um) + 120), log=True) if not um.empty else empty_fig()
    sf = L.segment_function_share(cur, SEG_MAP)
    sfm = heatmap(sf, "% пользователей сегмента, работавших с функцией", height=380) if not sf.empty else empty_fig()
    return tbl, ufm, sfm


@app.callback(Output("a-hist", "figure"), Output("a-freqseg", "figure"), Output("a-wh", "figure"), Output("a-users-table", "children"), *FILTERS)
def update_freq(start, end, funcs, segs, role, users):
    cur, _, _ = get_ctx(start, end, funcs, segs, role, users)
    fr = L.user_frequency(cur, SEG_MAP)
    wh = L.weekday_hour(cur)
    names = {"active_days": "Активных дней", "active_weeks": "Активных недель", "share": "Доля раб. дней", "freq": "Частота",
             "segment": "Сегмент", "role": "Тип", "events": "Правок", "sessions": "Сессий"}
    tbl = table(fr.sort_values("active_days", ascending=False), 12, names) if not fr.empty else note("Нет данных.")
    return fig_hist(fr), fig_freq_seg(fr), (heatmap(wh, "События по дню недели и часу", scale="Greens", height=330) if not wh.empty else empty_fig()), tbl


@app.callback(Output("a-new", "figure"), Output("a-km", "figure"), Output("a-coh", "figure"), Output("a-risk", "children"),
              *FILTERS, Input("a-gap", "value"))
def update_life(start, end, funcs, segs, role, users, gap):
    cur, _, hist = get_ctx(start, end, funcs, segs, role, users)
    nu = L.new_users_by_month(P, cur)
    f_new = empty_fig("Нет новых пользователей в периоде") if nu.empty else px.bar(
        x=nu.index, y=nu.values, color_discrete_sequence=[PALETTE[0]], title="Новые пользователи по месяцам").update_layout(
        **LAYOUT, height=400, xaxis_title=None, yaxis_title="Новых пользователей")
    rk = L.at_risk(cur)
    rt = table(rk, 10) if len(rk) else note("Пользователей в зоне риска не найдено (или период короче 120 дней).")
    return f_new, fig_km(hist, gap), fig_cohorts(hist, gap), rt


@app.callback(
    Output("seg-kpi", "children"), Output("seg-pca", "figure"), Output("seg-profile", "figure"), Output("seg-sil", "figure"),
    Output("seg-summary", "children"), Output("seg-users", "children"), Input("seg-window", "value"), Input("seg-min", "value"))
def update_segments(window, min_days):
    r = get_ext(window, min_days)
    if "error" in r:
        e = empty_fig(r["error"])
        return [html.Div(r["error"], className="error")], e, e, e, None, None
    seg, ev = r["seg"], r["explained"]
    kp = [card("Пользователей в сегментации", len(seg)), card("Силуэт k-means (k=4)", f"{r['silhouette']:.2f}",
          hint="<0,25 слабая структура, 0,25–0,5 умеренная, >0,5 хорошая"), card("Окно", f"{window} дн.")]
    pca = px.scatter(seg.reset_index(), x="pc1", y="pc2", color="segment", color_discrete_map=SEG_COLORS,
                     category_orders={"segment": L.SEGMENTS}, hover_name="user_id",
                     hover_data={"pc1": False, "pc2": False, "active_days": True, "work_events": True}, title="Сегменты пользователей (PCA)")
    pca.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    pca.update_layout(**LAYOUT, height=480, legend_title=None, xaxis_title=f"PCA 1 ({ev[0]:.0f}%)", yaxis_title=f"PCA 2 ({ev[1]:.0f}%)")
    prof = heatmap(r["profile"], "Профили: синий — выше среднего, красный — ниже", zmid=0, scale="RdBu", fmt_=".1f", height=480)
    prof.update_coloraxes(cmin=-2, cmax=2)
    prof.update_xaxes(tickangle=-45)
    sil = px.line(r["compare"], markers=True, color_discrete_sequence=PALETTE, title="Силуэт: сравнение методов")
    sil.add_vline(x=4, line_dash="dash", line_color="#888")
    sil.update_layout(**LAYOUT, height=340, xaxis_title="Число кластеров k", yaxis_title="Силуэт", legend_title=None)
    users = seg[["segment"] + list(L.SEG_FEATURES)].rename(columns=L.SEG_FEATURES).rename_axis("Пользователь")
    return kp, pca, prof, sil, table(r["summary"], 6, index_name="Сегмент"), table(users)


@app.callback(Output("b-kpi", "children"), Output("b-pca", "figure"), Output("b-profile", "figure"), Output("b-summary", "children"),
              Input("b-look", "value"), Input("b-min", "value"), Input("b-k", "value"))
def update_base(look, min_days, k):
    r = get_base(look, min_days, k)
    if "error" in r:
        e = empty_fig(r["error"])
        return [html.Div(r["error"], className="error")], e, e, None
    f, names = r["features"].copy(), (L.BASE_NAMES if k == 3 else {})
    f["Кластер"] = f.cluster.map(lambda c: names.get(c, f"Кластер {c}"))
    kp = [card("Пользователей", len(f)), card("Силуэт", f"{r['silhouette']:.2f}"), card("Период", f"{r['period'][0]:%d.%m} – {r['period'][1]:%d.%m.%Y}")]
    pca = px.scatter(f.reset_index(), x="pc1", y="pc2", color="Кластер", hover_name="user_id",
                     hover_data={"pc1": False, "pc2": False, "active_days": True, "total_events": True},
                     color_discrete_sequence=PALETTE, title="Поведенческие кластеры (PCA)")
    pca.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    pca.update_layout(**LAYOUT, height=460, legend_title=None)
    prof = r["profile"].copy()
    prof.index = [names.get(c, f"Кластер {c}") for c in prof.index]
    ph = heatmap(prof, "Профили кластеров (стандартизированные значения)", zmid=0, scale="RdBu", fmt_=".1f", height=460)
    ph.update_coloraxes(cmin=-2, cmax=2)
    ph.update_xaxes(tickangle=-45)
    summ = r["summary"].copy()
    summ.index = [names.get(c, f"Кластер {c}") for c in summ.index]
    return kp, pca, ph, [html.H4("Медианы по кластерам"), table(summ, 8, index_name="Кластер")]


@app.callback(Output("n-kpi", "children"), Output("g-net", "figure"), *FILTERS, Input("n-window", "value"), Input("n-min", "value"))
def update_net(start, end, funcs, segs, role, users, window, min_shared):
    cur, _, _ = get_ctx(start, end, funcs, segs, role, users)
    r = L.collaboration_network(cur, SEG_DF, window, min_shared)
    if "error" in r:
        return [html.Div(r["error"], className="error")], empty_fig(r["error"])
    kp = [card("Узлов", len(r["nodes"]), hint=f"из {r['n_writers']} с правками"), card("Связей", r["n_edges"]),
          card("Сообществ (Louvain)", r["n_comm"]), card("Модулярность", f"{r['modularity']:.2f}")]
    wmax = max(w for *_, w in r["edges"])
    fig = go.Figure()
    for (x0, y0), (x1, y1), w in r["edges"]:
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="rgba(150,150,150,.45)", width=max(.8, 4 * w / wmax))))
    nodes, vmax = r["nodes"], (r["nodes"].edits.max() or 1)
    for s in L.SEGMENTS + [L.NO_SEG]:
        d = nodes[nodes.segment == s]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d.x, y=d.y, mode="markers+text", name=f"{s} ({len(d)})", text=d.user, textposition="middle right",
                                 textfont=dict(size=9), customdata=np.c_[d.edits, d.degree],
                                 hovertemplate="%{text}<br>правок: %{customdata[0]}<br>связность: %{customdata[1]}<extra></extra>",
                                 marker=dict(color=SEG_COLORS[s], size=10 + 32 * np.sqrt(d.edits / vmax), line=dict(width=1, color="white"))))
    fig.update_layout(**LAYOUT, xaxis_visible=False, yaxis_visible=False, legend=dict(orientation="h", y=-0.02),
                      title=f"Сеть совместной работы (модулярность {r['modularity']:.2f})")
    return kp, fig


@app.callback(Output("uc-user", "options"), *FILTERS)
def user_options(start, end, funcs, segs, role, users):
    cur, _, _ = get_ctx(start, end, funcs, segs, role, users)
    return sorted(cur.presence.user_id.unique())


@app.callback(Output("uc-kpi", "children"), Output("uc-month", "figure"), Output("uc-func", "figure"),
              Input("uc-user", "value"), *FILTER_STATE)
def update_user(user, start, end, funcs, segs, role, users):
    if not user:
        e = empty_fig("Выберите пользователя")
        return [], e, e
    cur, _, _ = get_ctx(start, end, funcs, segs, role, users)
    c = L.user_card(P, cur, user)
    kp = [card("Сегмент", SEG_MAP.get(user, L.NO_SEG))] + [card(k, v) for k, v in c["kpi"].items()]
    m = c["monthly"]
    fm = empty_fig("Нет активности в периоде") if m.empty else px.bar(x=m.index, y=m.values, color_discrete_sequence=[PALETTE[0]],
        title=f"{user}: активных дней по месяцам").update_layout(**LAYOUT, height=360, xaxis_title=None, yaxis_title="Дней")
    ff = c["func"]
    fg = empty_fig("Нет правок в периоде") if ff.empty else px.bar(x=ff.values, y=ff.index, orientation="h", color_discrete_sequence=[PALETTE[2]],
        title="Правки по функциям").update_layout(**LAYOUT, height=360, xaxis_title="Правок", yaxis_title=None, yaxis=dict(autorange="reversed"))
    return kp, fm, fg


# ----------------------------------------------------------------------------
# Колбэки: Reporting
# ----------------------------------------------------------------------------
def build_findings(start, end, funcs, segs, role, users):
    cur, prev, _ = get_ctx(start, end, funcs, segs, role, users)
    ad = L.function_adoption(cur, prev)
    fr = L.user_frequency(cur, SEG_MAP)
    rk = L.at_risk(cur)
    return cur, prev, ad, fr, rk, L.findings(cur, prev, ad, fr, rk, _ext0 if "error" not in _ext0 else None)


@app.callback(Output("r-filters", "children"), Output("r-findings", "children"), *FILTERS)
def update_report(start, end, funcs, segs, role, users):
    *_, fnd = build_findings(start, end, funcs, segs, role, users)
    return describe_filters(start, end, funcs, segs, role, users), [html.Div(t, className=f"finding {lv}") for lv, t in fnd]


def make_excel(buf, args):
    cur, prev, ad, fr, rk, fnd = build_findings(*args)
    m, pm = L.period_metrics(cur), L.period_metrics(prev)
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"Фильтры": [describe_filters(*args)]}).to_excel(w, sheet_name="Фильтры", index=False)
        pd.DataFrame({"Показатель": list(m), "Период": list(m.values()), "Пред. период": [pm[k] for k in m]}).to_excel(w, sheet_name="KPI", index=False)
        pd.DataFrame(fnd, columns=["Уровень", "Вывод"]).to_excel(w, sheet_name="Выводы", index=False)
        ad.rename(columns={"users": "Пользователей", "share_pct": "% вносящих изм.", "events": "Правок", "events_per_user": "Правок на польз.",
                           "med_days": "Мед. активных дней", "users_prev": "Было в пред. периоде", "delta_pct": "Δ пользователей, %"}).to_excel(w, sheet_name="Функции")
        fr.rename(columns={"active_days": "Активных дней", "active_weeks": "Активных недель", "share": "Доля раб. дней", "freq": "Частота",
                           "segment": "Сегмент", "role": "Тип", "events": "Правок", "sessions": "Сессий"}).to_excel(w, sheet_name="Пользователи")
        rk.to_excel(w, sheet_name="Зона риска")
        if SEG_DF is not None:
            _ext0["summary"].to_excel(w, sheet_name="Сегменты")


def make_html(args):
    cur, prev, ad, fr, rk, fnd = build_findings(*args)
    m, pm = L.period_metrics(cur), L.period_metrics(prev)
    figs = [fig_mau(cur), fig_adoption(ad), fig_freq(fr), fig_seg_dist(fr)]
    parts = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False) for i, f in enumerate(figs)]
    kpi = "".join(f"<tr><td>{k}</td><td>{fmt(v)}</td><td>{fmt(pm[k])}</td></tr>" for k, v in m.items())
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;color:#18293B}"
           "table{border-collapse:collapse}td,th{border:1px solid #dfe6ee;padding:5px 10px;font-size:13px;text-align:left}"
           ".f{border-left:4px solid #4D6072;background:#F7F9FB;padding:8px 12px;margin:8px 0}.good{border-color:#1a7f4b}.warn{border-color:#D9822B;background:#FFF8EF}")
    body = "".join(f"<div class='f {lv}'>{t}</div>" for lv, t in fnd)
    rk_html = rk.to_html(border=0) if len(rk) else "<p>Не найдено.</p>"
    return (f"<html><head><meta charset='utf-8'><style>{css}</style><title>Отчёт Pilot BIM</title></head><body>"
            f"<h1>Анализ поведения пользователей</h1><p>{describe_filters(*args)}<br>Источник: {SOURCE}. Сформировано {pd.Timestamp.now():%d.%m.%Y %H:%M}.</p>"
            f"<h2>Выводы</h2>{body}<h2>Ключевые показатели</h2><table><tr><th>Показатель</th><th>Период</th><th>Пред. период</th></tr>{kpi}</table>"
            f"<h2>Графики</h2>{''.join(parts)}<h2>Функции</h2>{ad.round(1).to_html(border=0)}<h2>Зона риска</h2>{rk_html}</body></html>")


@app.callback(Output("r-dl", "data"), Input("r-xlsx", "n_clicks"), Input("r-html", "n_clicks"), *FILTER_STATE, prevent_initial_call=True)
def download(_x, _h, *args):
    stamp = f"{pd.Timestamp.now():%Y%m%d_%H%M}"
    if ctx.triggered_id == "r-xlsx":
        return dcc.send_bytes(lambda b: make_excel(b, args), f"pilot_report_{stamp}.xlsx")
    if ctx.triggered_id == "r-html":
        return dcc.send_string(make_html(args), f"pilot_report_{stamp}.html")
    return no_update


if __name__ == "__main__":
    app.run(debug=True, port=8050)
