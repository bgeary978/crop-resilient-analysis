"""Sprint 2 - Cork crop & weather dashboard (Display Data epic, APPG5-24).

Run:   pip install -r requirements.txt
       python app.py
Open:  http://127.0.0.1:8050

Sidebar pages map to the Sprint 2 stories:
  Data      -> APPG5-25 Display Raw Data, APPG5-31 Display Processed Data
  Weather   -> APPG5-37 Visualise Weather Data
  Crops     -> APPG5-43 Visualise Crop Yield Data
  Compare   -> APPG5-49 Compare Weather and Crop Yield
"""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, Input, Output, dash_table, dcc, html
from plotly.subplots import make_subplots

import data_loader as dl
import predict as pr
import rf_model as rm
import munster as mu
from functools import lru_cache
import threading

# ---------------------------------------------------------------- data
RAW_WEATHER = dl.load_raw_weather()
WEATHER = dl.load_weather()
CROPS = dl.load_crops()

STATIONS = sorted(WEATHER["station_name"].unique())
CROP_NAMES = sorted(CROPS["crop"].unique())
W_MIN, W_MAX = int(WEATHER["year"].min()), int(WEATHER["year"].max())
C_MIN, C_MAX = int(CROPS["year"].min()), int(CROPS["year"].max())

# Plotly Express isn't thread-safe: several charts built at the same moment (as on first load)
# can crash with "ValueError: Invalid value". This lock builds one at a time.
PX_LOCK = threading.Lock()

# Theme colours (match assets/style.css)
TEAL, BLUE, AMBER, RED, PURPLE = "#1abb9c", "#3b82f6", "#f5a524", "#e5484d", "#a855f7"
GREEN = TEAL  # kept so older code using GREEN still works
COLOURS = [TEAL, BLUE, AMBER, PURPLE, RED, "#0ea5e9"]
FONT = "Inter, Segoe UI, Roboto, Arial, sans-serif"
GRAPH_CONFIG = {"displaylogo": False}

# Axes for the cluster chart: only the seasonal measures the clusters are built from
CLUSTER_AXES = {k: v for k, v in dl.COMPARE_WEATHER.items() if k in dl.CLUSTER_FEATURES}

DATASETS = {
    "crops": "Crop yields with each season's weather (cleaned)",
    "weather": "Monthly weather, all three stations (cleaned)",
    "raw_weather": "Original weather files (Met Éireann)",
    "raw_cso": "Original crop figures (CSO)",
    "raw_fao": "Original crop figures (FAO, United Nations)",
}

PAGES = {
    "data": ("Data", "ico-table", "All the weather and crop records behind this app. Search, filter and download them."),
    "weather": ("Weather", "ico-cloud", "Rain, temperature and sunshine in Cork over the years"),
    "crops": ("Crops", "ico-sprout", "How much each crop yields in Ireland, year by year"),
    "compare": ("Compare", "ico-chart", "Does the weather make a difference to the harvest?"),
    "predict": ("Predict", "ico-target", "What if the season is wetter, drier, warmer or cooler? Two machine-learning "
                "models (linear regression and a decision tree) estimate the yield."),
    "model": ("Yield model", "ico-forest",
              "A random forest model predicts whether a season's yield will be Low, Normal or High, and shows how far "
              "you can trust it."),
    "munster": ("Munster map", "ico-map", "How each Munster county farms, from the Census of Agriculture (2000–2020)"),
}
# Small heading above each page title (sprint stories are listed in the docstring at the top)
OVERLINES = {"data": "Your data", "weather": "Weather & crops", "crops": "Weather & crops",
             "compare": "Weather & crops", "predict": "Forecasts · machine learning", "model": "Forecasts · machine learning", "munster": "Your region"}

MUNSTER_DF = mu.load()
MUNSTER_GEO = mu.geojson()
IRELAND_GEO = mu.context_geojson()
MUNSTER_COLOURS = ["#2c3e66", "#3d4a85", "#5b4a9a", "#7d4a9e", "#a24b9a", "#c64f8e", "#e05a7b", "#f06f63",
                   "#f78b4b", "#f9a93a"]  # dark blue -> purple -> pink -> orange, like the design reference

# Crops with enough years to train on (about 50+ seasons each)
PREDICT_CROPS = [c for c in CROP_NAMES if len(pr.crop_data(CROPS, c)) >= 45]

TABLE_HEADER = {"backgroundColor": "#f8fafc", "color": "#64748b", "fontWeight": "600",
                "fontSize": 11, "textTransform": "uppercase", "letterSpacing": ".04em",
                "border": "none", "borderBottom": "1px solid #e9edf2", "fontFamily": FONT}
TABLE_CELL = {"fontFamily": FONT, "fontSize": 13, "padding": "9px 12px", "color": "#1f2937",
              "border": "none", "borderBottom": "1px solid #f1f4f7", "textAlign": "left",
              "minWidth": 70, "maxWidth": 240, "whiteSpace": "normal"}


# ------------------------------------------------------ reusable pieces
def year_slider(id_, lo, hi, start=None):
    """One year-range control, reused on every page."""
    marks = {y: str(y) for y in range(lo, hi + 1) if y % 10 == 0}
    for end in (lo, hi):  # show the ends too, unless they'd crowd a decade label
        if all(abs(end - y) >= 6 for y in marks):
            marks[end] = str(end)
    return dcc.RangeSlider(id=id_, min=lo, max=hi, step=1, value=[start or lo, hi],
                           marks=marks, tooltip={"placement": "bottom"}, allowCross=False)


def control(label, component):
    return html.Div([html.Label(label, className="label"), component], className="control")


def explain(*points, title="How to read this chart"):
    """Collapsible explanation under a chart: closed by default, click to open."""
    return html.Details([
        html.Summary(title),
        html.Ul([html.Li(p) for p in points]),
    ], className="explain")


def card(title, children, subtitle=None, extra=None):
    """White content card with a title row, like the panels in the design."""
    head = [html.Div([html.H3(title), html.P(subtitle, className="card-sub") if subtitle else None])]
    if extra is not None:
        head.append(extra)
    return html.Div([html.Div(head, className="card-head"), *children], className="card")


def styled_fig(fig, y_title):
    with PX_LOCK:  # applying the shared template is not thread-safe either
        _style(fig, y_title)
    return fig


def _style(fig, y_title):
    fig.update_layout(template="plotly_white", margin=dict(l=48, r=20, t=36, b=40),
                      font=dict(family=FONT, color="#475569", size=12),
                      hoverlabel=dict(font_family=FONT, bgcolor="white"),
                      legend=dict(orientation="h", y=1.1, x=0, title=None),
                      hovermode="x unified", yaxis_title=y_title, xaxis_title=None, height=420,
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(showgrid=False, linecolor="#e2e8f0", ticks="outside", tickcolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#eef2f6", zeroline=False, griddash="dot")
    return fig


def empty_fig(message):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=15, color="#94a3b8", family=FONT))
    fig.update_layout(template="plotly_white", xaxis_visible=False, yaxis_visible=False, height=420)
    return fig


# ------------------------------------------------------------ stat cards
def delta_pill(change, unit="%", decimals=0):
    up = change >= 0
    return html.Span(f"{'▲' if up else '▼'} {abs(change):.{decimals}f}{unit}",
                     className="delta up" if up else "delta down")


def sparkline(values, colour):
    """Tiny bar chart made of divs: no extra chart needed."""
    lo, hi = min(values), max(values)
    bars = [html.Span(style={"height": f"{30 + 70 * (v - lo) / ((hi - lo) or 1):.0f}%",
                             "background": colour, "opacity": 0.35 + 0.65 * (i + 1) / len(values)})
            for i, v in enumerate(values)]
    return html.Div(bars, className="spark", title="Last 10 years")


def stat_card(label, value, unit, icon, tone, sub, delta=None, spark=None, progress=None):
    body = [html.Div(html.Span(className=f"ico {icon}"), className=f"stat-icon tone-{tone}"),
            html.Div([html.Div(label, className="stat-label"),
                      html.Div([html.Span(value, className="stat-value"),
                                html.Span(unit, className="stat-unit"), delta],
                               className="stat-line"),
                      html.Div(sub, className="stat-sub")], className="stat-text")]
    if spark is not None:
        body.append(spark)
    children = [html.Div(body, className="stat-body")]
    if progress is not None:
        pct, colour = progress
        children.append(html.Div(html.Div(style={"width": f"{pct:.0f}%", "background": colour}),
                                 className="progress", title=f"{pct:.0f}%"))
    return html.Div(children, className="stat-card")


def build_stats():
    """Six headline numbers worked out from the real data."""
    airport = WEATHER[WEATHER["station_name"] == "Cork Airport"]
    yearly = airport.groupby("year")["rain"].agg(["sum", "count"])
    rain = yearly[yearly["count"] == 12]["sum"]
    rain_last, rain_avg = rain.iloc[-1], rain.mean()

    barley = CROPS[CROPS["crop"] == "Barley"].sort_values("year")
    temp_last, temp_avg = barley["summer_temp"].iloc[-1], barley["summer_temp"].mean()
    hottest = barley.loc[barley["summer_temp"].idxmax()]
    best = barley.loc[barley["yield_t_per_ha"].idxmax()]
    last = barley.iloc[-1]

    complete = WEATHER["rain"].notna().mean() * 100
    summer_avg = barley["summer_rain_mm"].mean()
    rain_2018 = barley.loc[barley["year"] == 2018, "summer_rain_mm"].iloc[0]

    return [
        stat_card("Annual rainfall", f"{rain_last:,.0f}", "mm", "ico-drop", "teal",
                  f"Cork Airport {int(rain.index[-1])} · avg {rain_avg:,.0f} mm",
                  delta_pill((rain_last / rain_avg - 1) * 100),
                  spark=sparkline(rain.iloc[-10:].tolist(), TEAL)),
        stat_card("Summer temperature", f"{temp_last:.1f}", "°C", "ico-thermo", "blue",
                  f"Hottest: {int(hottest['year'])} at {hottest['summer_temp']:.1f}°C",
                  delta_pill(temp_last - temp_avg, "°C", 1),
                  spark=sparkline(barley["summer_temp"].iloc[-10:].tolist(), BLUE)),
        stat_card("Barley yield", f"{last['yield_t_per_ha']:.1f}", "t/ha", "ico-wheat", "amber",
                  f"Record {best['yield_t_per_ha']:.1f} t/ha in {int(best['year'])}",
                  delta_pill(last["yield_vs_trend_pct"]),
                  spark=sparkline(barley["yield_t_per_ha"].iloc[-10:].tolist(), AMBER)),
        stat_card("Weather records", f"{len(WEATHER):,}", "months", "ico-db", "green",
                  f"3 Cork stations · rainfall recorded for {complete:.0f}% of months",
                  progress=(complete, "#22a447")),
        stat_card("Crops tracked", f"{CROPS['crop'].nunique()}", "crops", "ico-layers", "purple",
                  f"{len(CROPS):,} yearly records · {C_MIN}–{C_MAX}",
                  progress=(100 * CROPS["yield_vs_trend_pct"].notna().mean(), PURPLE)),
        stat_card("2018 drought", f"{rain_2018:.0f}", "mm", "ico-sun", "red",
                  f"Summer rain, against {summer_avg:.0f} mm in a normal summer",
                  delta_pill((rain_2018 / summer_avg - 1) * 100),
                  progress=(100 * rain_2018 / summer_avg, RED)),
    ]


# --------------------------------------------------------------- pages
data_page = card("Records", subtitle="Search, filter and sort the records, or download them as a spreadsheet (Export)", children=[
    html.Div([
        control("Records to show", dcc.Dropdown(id="data-set", options=DATASETS, value="crops", clearable=False)),
        control("Search", dcc.Input(id="data-search", type="text", debounce=True,
                                    placeholder="e.g. barley, Cork Airport, 2018")),
    ], className="row"),
    html.Div([
        control("Weather station or crop", dcc.Dropdown(id="data-category", multi=True, placeholder="All")),
        control("Years", year_slider("data-years", C_MIN, C_MAX)),
    ], className="row"),
    html.P(id="data-count", className="note"),
    dash_table.DataTable(
        id="data-table", page_size=15, sort_action="native", filter_action="native",
        export_format="csv", export_headers="display",
        style_table={"overflowX": "auto"}, style_header=TABLE_HEADER, style_cell=TABLE_CELL,
        style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#fbfcfd"}],
    ),
])

weather_page = card("Weather over time", subtitle="Met Éireann records from three weather stations in Co. Cork",
                    extra=dcc.RadioItems(id="w-period", options=["Yearly", "Monthly"], value="Yearly",
                                         inline=True, className="seg"),
                    children=[
    html.Div([
        control("Show", dcc.Dropdown(id="w-metric", options=dl.WEATHER_METRICS,
                                        value="rain", clearable=False)),
        control("Stations", dcc.Dropdown(id="w-stations", options=STATIONS, value=STATIONS, multi=True)),
    ], className="row"),
    control("Years", year_slider("w-years", W_MIN, W_MAX, start=1990)),
    dcc.Graph(id="w-chart", config=GRAPH_CONFIG),
    explain(
        ["Each line is one Met Éireann station in Co. Cork: ", html.B("Cork Airport"), ", ",
         html.B("Moore Park"), " (near Fermoy, inland) and ", html.B("Roches Point"), " (on the coast at Cork Harbour)."],
        ["In the ", html.B("Yearly"), " view each point is one year. Rainfall and sunshine are the ", html.B("total"),
         " for the year; temperatures are the ", html.B("average"), " of the 12 months. Years with a missing month "
         "are left out, so a gap in the records never shows up as a falsely dry or dull year."],
        ["The ", html.B("Monthly"), " view shows the seasons: rain peaks in winter, temperature and sunshine in summer. "
         "Narrow the year slider to see individual years more clearly."],
        "Things to look for: long-term changes (it has been getting warmer since the 1990s) and stand-out years "
        "such as 2018, the hot, dry summer that cut cereal yields across Ireland.",
    ),
    html.P(id="w-note", className="note"),
])

crops_page = card("Crop yields", subtitle="Figures for all of Ireland, from the CSO (2008–2025) and the UN's FAO (1961–2024)",
                  children=[
    html.Div([
        control("Crops", dcc.Dropdown(id="c-crops", options=CROP_NAMES,
                                      value=["Barley", "Wheat", "Oats"], multi=True)),
        control("Show", dcc.Dropdown(id="c-metric", options=dl.CROP_METRICS,
                                        value="yield_t_per_ha", clearable=False)),
    ], className="row"),
    control("Years", year_slider("c-years", C_MIN, C_MAX)),
    dcc.Graph(id="c-chart", config=GRAPH_CONFIG),
    explain(
        "Each line is one crop. These are figures for the whole of Ireland: from the UN's FAO for 1961–2024 and the "
        "CSO (Central Statistics Office) for 2008–2025.",
        [html.B("Yield"), " is tonnes harvested per hectare. It has climbed steadily over the years, mostly because "
         "of better varieties, fertiliser and machinery, not the weather."],
        [html.B("Yield vs normal"), " (a ", html.I("detrended"), " yield) allows for that climb: a trend line is "
         "fitted through the years, and each year is compared with it. 0% is a normal year for that crop at the time, +10% is "
         "10% better than normal, −10% is 10% worse. The Compare and forecast pages use this, because it shows good "
         "and bad seasons fairly across the decades."],
        "Area grown and production only come from the CSO, so they start in 2008.",
    ),
    html.P("Area and production figures only go back to 2008. "
           "'Yield vs normal' compares each year with a normal year for that crop at the time.", className="note"),
])

compare_page = html.Div([
    card("Weather and yield, year by year", subtitle="One kind of weather (bars) against the crop's yield (line)", children=[
        html.Div([
            control("Crop", dcc.Dropdown(id="x-crop", options=CROP_NAMES, value="Barley", clearable=False)),
            control("Weather", dcc.Dropdown(id="x-weather", options=dl.COMPARE_WEATHER,
                                                    value="summer_rain_mm", clearable=False)),
        ], className="row"),
        control("Years", year_slider("x-years", C_MIN, C_MAX)),
        dcc.Graph(id="x-chart", config=GRAPH_CONFIG),
        explain(
            [html.B("Each year has a bar and a point on the line. "), "The bars are the weather you picked, measured "
             "in Cork (left scale). The line is the crop's yield for all of Ireland, in tonnes per hectare (right scale)."],
            [html.B("Two scales: "), "rain and yield are measured differently, so don't compare their heights. Look at "
             "how they ", html.I("move"), " together from year to year."],
            [html.B("Spotting a link: "), "if wet summers hurt the crop, the tall bars will line up with dips in the "
             "line. If tall and short bars sit under both the highs and the lows, there's little link."],
            [html.B("The line climbs anyway. "), "Yields have roughly doubled since the 1960s thanks to better "
             "varieties and machinery. The green box allows for that by comparing each year with a normal year at the "
             "time."],
            [html.B("Correlation "), "measures how closely two things move together, on a scale from −1 to +1. "
             "0 means no link; +1 means they always rise together; −1 means one always falls as the other rises. "
             "Roughly: under 0.1 is almost no link, 0.1–0.3 weak, 0.3–0.5 moderate, over 0.5 strong. For barley and "
             "summer rain it's close to 0: summer rain on its own doesn't decide a good or bad barley year."],
            [html.B("Keep in mind: "), "correlation is not causation (a link doesn't prove the weather caused it), the weather is from Cork while the "
             "yields are for all of Ireland, and this chart looks at one kind of weather at a time. The chart below "
             "and the forecast pages look at several together."],
        ),
        html.P(id="x-summary", className="summary"),
        html.P("The weather is from three Cork stations, but the yields are for all of Ireland, so links "
               "between the two will look weaker than they would on a single farm.",
               className="note"),
    ]),
    card("Clustering: which kinds of season give good or poor harvests?",
         subtitle="K-means clustering sorts past years into groups (clusters) of seasons with similar weather, using "
                  "the weather that matters most for the crop chosen above. Then we check how the crop did in each group.",
         children=[
        html.Div([
            control("Weather used to sort the years", dcc.Dropdown(id="k-features", options=CLUSTER_AXES, multi=True,
                                                   value=dl.default_features("Barley")[0])),
            control("Number of clusters (k)", dcc.Slider(id="k-groups", min=2, max=5, step=1, value=3,
                                                   marks={i: str(i) for i in range(2, 6)})),
            control("Weather along the bottom", dcc.Dropdown(id="k-x", options=CLUSTER_AXES, value="spring_rain_mm",
                                           clearable=False)),
        ], className="row"),
        html.P(id="k-why", className="note"),
        html.P(id="k-headline", className="summary takeaway"),
        dcc.Graph(id="k-chart", config=GRAPH_CONFIG),
        html.P("Source: Met Éireann weather for Cork; CSO and FAO crop yields for Ireland. 0% = a normal year "
               "for the crop at the time.", className="source"),
        explain(
            [html.B("Each dot is one year. "), "Higher up means a better harvest than normal; 0% is a normal year. "
             "Along the bottom is one kind of weather, which you can change."],
            [html.B("Colour shows the group of similar seasons. "), html.B("Teal"), " is the group with the best "
             "harvests, ", html.B("red"), " the worst, grey in between. The dashed line in each colour is that group's "
             "average, so you can read straight off the chart whether that kind of season was good or bad for the crop. "
             "The best year and the two worst years are labelled."],
            [html.B("What to look for: "), "teal dots mostly high and red dots mostly low means the type of season "
             "really matters for this crop. If the colours are mixed at every height, it doesn't."],
            [html.B("Which weather is used: "), "only the weather that matters for this crop, with the reason shown "
             "above the chart. For barley that's spring and summer rain, because wet springs delay sowing and wet "
             "summers hurt grain fill. Mixing in all six kinds of weather blurs the groups, so they say almost "
             "nothing about the harvest. You can add or remove weather in the box at the top."],
            [html.B("How k-means clustering works: "), "you choose how many groups you want (k). The computer drops k "
             "starting points among the years, puts each year in the group of its nearest point, moves each point to the "
             "middle of its group, and repeats until nothing changes. Seasons with similar weather end up together."],
            [html.B("Standardising: "), "before grouping, each kind of weather is converted to 'how far from its usual "
             "level' (in standard deviations, the typical amount it varies). That way 100 mm of rain doesn't count for "
             "more than 1°C just because the number is bigger. A fixed random seed gives the same groups every time."],
            [html.B("The two scores in the green box: "), html.I("Share of the ups and downs"), " (also called variance "
             "explained) is how much of the year-to-year change in yield lines up with the groups: 0% none, 100% all. ",
             html.I("Silhouette score"), " (−1 to 1) says how well separated the groups are: over 0.5 clearly separate, "
             "0.25–0.5 fairly distinct, under 0.25 overlapping."],
            [html.B("The harvest isn't used to make the groups. "), "It's only checked afterwards, so the chart is a "
             "fair test. Group 1 is always the group with the best harvests."],
            [html.B("Group names "), "describe the weather that stands out in that group, like ", html.I("wet spring"),
             " or ", html.I("sunny summer"), "."],
            [html.B("Keep in mind: "), "46 seasons isn't many, and the weather is from Cork while the yields are for "
             "all of Ireland. The table shows the best and worst year in each group, so you can see how much they vary."],
        ),
        dash_table.DataTable(
            id="k-table",
            columns=[{"name": "Group", "id": "group"}, {"name": "Years", "id": "years"},
                     {"name": "Average vs normal (%)", "id": "yield_vs_normal"},
                     {"name": "Worst year (%)", "id": "worst"},
                     {"name": "Best year (%)", "id": "best"},
                     {"name": "Recent examples", "id": "example_years"}],
            style_header=TABLE_HEADER, style_cell=TABLE_CELL,
        ),
    ]),
])

def pct_slider(id_, lo, hi, step, unit):
    return dcc.Slider(id=id_, min=lo, max=hi, step=step, value=0,
                      marks={v: f"{v:+g}{unit}" if v else "0" for v in (lo, lo / 2, 0, hi / 2, hi)},
                      tooltip={"placement": "bottom"})


predict_page = html.Div([
    card("What if the weather changes?",
         subtitle="Start from an average season (the last 10 years), move the sliders, and see what yield each model "
                  "predicts. Each prediction shows its typical error from testing.",
         children=[
        html.Div([
            control("Crop", dcc.Dropdown(id="p-crop", options=PREDICT_CROPS, value="Barley", clearable=False)),
            control("Rainfall (spring, summer, harvest)", pct_slider("p-rain", -50, 50, 10, "%")),
        ], className="row"),
        html.Div([
            control("Temperature (spring, summer)", pct_slider("p-temp", -2, 2, 0.5, "°C")),
            control("Summer sunshine", pct_slider("p-sun", -30, 30, 10, "%")),
        ], className="row"),
        html.Div(id="p-results", className="result-grid"),
        html.P(id="p-sentence", className="summary"),
    ]),
    card("How accurate are the models? (back-test)",
         subtitle="A back-test replays the past: for each of the last 20 years, each model learned only from the years "
                  "before it, then predicted that year, just as it would be used for real. The baseline simply "
                  "assumes a normal year, for comparison.",
         children=[
        dash_table.DataTable(
            id="p-score",
            columns=[{"name": "Model", "id": "model"},
                     {"name": "Mean absolute error: typically off by (% points)", "id": "avg_error"},
                     {"name": "Improvement on baseline (%)", "id": "vs_baseline"}],
            style_header=TABLE_HEADER, style_cell=TABLE_CELL,
            style_data_conditional=[
                {"if": {"filter_query": "{vs_baseline} > 0", "column_id": "vs_baseline"},
                 "color": "#16a34a", "fontWeight": "600"},
                {"if": {"filter_query": "{vs_baseline} < 0", "column_id": "vs_baseline"},
                 "color": "#e5484d", "fontWeight": "600"}],
        ),
        dcc.Graph(id="p-backtest", config=GRAPH_CONFIG),
        explain(
            [html.B("Black line: "), "what really happened each year, compared with a normal year."],
            [html.B("Dashed lines: "), "what each forecast said beforehand, using only the years before it."],
            [html.B("Grey line at 0: "), "the baseline, simply assuming a normal year. A model is only worth using if "
             "it gets closer to the black line than this flat line does; the table above checks exactly that."],
            [html.B("Mean absolute error (MAE): "), "the average size of a model's misses, ignoring whether it guessed "
             "too high or too low. Smaller is better. ", html.B("Improvement on baseline"), " compares that with the "
             "baseline's error: positive means the model helps, negative means it does worse than just assuming a "
             "normal year."],
            "When the black line swings a lot and the forecasts barely move, something other than the season's "
            "weather was at play, such as disease, one wet week at harvest, or what farmers chose to sow.",
        ),
        html.P("A forecast is only useful if it beats simply assuming a normal year. The weather is from Cork while "
               "the yields are for all of Ireland, and a season's averages miss short spells like one wet harvest "
               "week, so the weather explains only part of a good or bad year.", className="note"),
    ]),
    html.Div([
        card("Linear regression weights",
             subtitle="What each kind of weather does: how much the predicted yield moves when that weather is one "
                      "standard deviation (a typical step) above usual. Green raises yield, red lowers it.",
             children=[dcc.Graph(id="p-weights", config=GRAPH_CONFIG), explain(
                 [html.B("Linear regression "), "fits the best straight-line link between the weather and the yield. "
                  "Each bar is a ", html.B("weight"), " (coefficient): how much the predicted yield changes, compared "
                  "with a normal year, when that weather is one standard deviation above usual (for example a "
                  "noticeably wetter spring), with everything else the same."],
                 [html.B("Green "), "raises the forecast, ", html.B("red"), " lowers it. Bars shorter than about 1% "
                  "make almost no difference."],
                 "Some weather goes together (sunny summers are usually dry), so read the bars as a group, not one "
                 "by one.",

             )]),
        card("Decision tree rules",
             subtitle="A decision tree learns simple yes/no weather rules from past seasons. Each rule ends in a "
                      "predicted yield.",
             children=[html.Ul(id="p-rules", className="rules-list"), explain(
                 "Find the rule that matches your season. The figure is the average harvest, compared with a normal "
                 "year, of the past seasons that fit that rule.",
                 [html.B("A decision tree "), "splits the past seasons with yes/no questions (is spring rain over "
                  "312 mm?). Each end point, called a ", html.I("leaf"), ", predicts the average yield of the seasons "
                  "that landed there."],
                 "The tree is limited to 2 questions deep, with at least 10 seasons per leaf, so no rule rests on one "
                 "odd year. Limiting it like this stops overfitting (learning flukes instead of real patterns).",
                 title="How to read these rules",
             )]),
    ], className="two-col"),
])

# ------------------------------------------------------------ yield model page
RF_SLIDERS = ["summer_sunshine_hrs", "early_summer_rain_mm", "spring_rain_mm",
              "winter_rain_mm", "summer_mean_temp_c", "drought_months"]


def rf_tech_note():
    """The standard model scores, for readers who want them (kept out of the main view)."""
    t = rm.evaluation()["summary"].loc["Test years (2022-2025)"]
    return [html.B("All scores on the test set: "),
            f"accuracy {t['accuracy']:.2f}; ", html.B("precision"), f" {t['precision']:.2f} (when it says a class, how "
            f"often it's right); ", html.B("recall"), f" {t['recall']:.2f} (of the real cases of a class, how many it "
            f"caught); ", html.B("F1"), f" {t['f1']:.2f} (a balance of precision and recall); ", html.B("AUC"),
            f" {t['auc']:.2f} (how well it ranks the right answer first: 0.5 is guessing, 1 is perfect). Each is "
            "averaged over Low, Normal and High, and runs from 0 to 1."]


RF_TECH_NOTE = rf_tech_note()


def rf_facts():
    """Numbers quoted in the Yield model explanations, read from the evaluation so they stay correct."""
    e = rm.evaluation()
    cm = e["confusion"]
    recall = {c: cm[i][i] / max(cm[i].sum(), 1) * 100 for i, c in enumerate(rm.CLASSES)}
    imp = e["importance"]
    helpful = imp[imp["test_drop_pts"] > 0.5].sort_values("test_drop_pts", ascending=False)["label"]
    return {"low": recall["Low"], "high": recall["High"], "normal": recall["Normal"],
            "never_normal": cm[:, rm.CLASSES.index("Normal")].sum() == 0,
            "train": e["folds"]["train_accuracy"].mean() * 100, "cv": e["folds"]["accuracy"].mean() * 100,
            "helpful": [h.split(" (")[0].lower() for h in helpful]}


RF = rf_facts()


def rf_confusion_text():
    if RF["never_normal"]:
        tail = [", but it ", html.B("never predicts Normal"), ", so every normal year gets called Low or High."]
    else:
        tail = [f", and {RF['normal']:.0f}% for normal years."]
    return [html.B("Here: "), f"recall is {RF['low']:.0f}% for poor years and {RF['high']:.0f}% for good years",
            *tail, " That's why its precision is low: when it says Low or High, it's often wrong. Treat a Low or "
            "High as a warning, not a certainty."]


def rf_importance_text():
    if RF["helpful"]:
        names = " and ".join(RF["helpful"])
        return [html.B("Grey bars at or below zero: "), "the model uses that weather, but it doesn't help on new "
                f"years. Only {names} {'helps' if len(RF['helpful']) == 1 else 'help'} on the test years."]
    return [html.B("Grey bars at or below zero: "), "the model uses that weather, but none of it helps on new years."]

FORECAST_NAMES = {"Linear Regression": "Linear regression", "Decision Tree": "Decision tree"}
FORECAST_METHODS = {"Linear Regression": "a straight-line fit", "Decision Tree": "yes/no weather rules"}


def link_words(r):
    """Describe a correlation in words instead of a number."""
    size = abs(r)
    if size < 0.1:
        words = "almost no link"
    else:
        strength = "a weak" if size < 0.3 else "a moderate" if size < 0.5 else "a strong"
        words = f"{strength} link ({'more' if r > 0 else 'less'} of this weather tends to go with a better harvest)"
    return f"a correlation of {r:+.2f}, which means {words}"


def share_words(share):
    """'0.17' -> 'about 1 in 6'."""
    if share < 0.05:
        return f"very little ({share:.0%})"
    return f"about 1 in {max(2, round(1 / share))} ({share:.0%})"


def rf_slider(col):
    Xtr = rm.split()[0]
    lo, hi = float(Xtr[col].min()), float(Xtr[col].max())
    step = 1 if col == "drought_months" else 0.1 if col.endswith("_c") else 5
    start = round(float(rm.typical_season()[col]) / step) * step
    return control(rm.LABELS[col], dcc.Slider(id=f"rf-{col}", min=lo, max=hi, step=step, value=start,
                                              marks={lo: f"{lo:g}", hi: f"{hi:g}"},
                                              tooltip={"placement": "bottom"}))


model_page = html.Div([
    html.Div(id="rf-tiles", className="stats"),
    html.Div([
        card("Accuracy: training, cross-validation and test",
             subtitle="How often the model is right on the years it learned from, in cross-validation, and on "
                      "2022–2025, which it had never seen.",
             children=[dcc.Graph(id="rf-sets", config=GRAPH_CONFIG), explain(
                 [html.B("Accuracy "), "is the share of predictions that were right."],
                 [html.B("Training set (grey): "), "the years the model learned from (2009–2021). ",
                  html.B("Cross-validation (blue): "), "a practice test. The training years are split into 10 parts "
                  "(folds); each time, one fold is held back, the model learns from the rest, then is scored on the "
                  "held-back fold. ", html.B("Test set (teal): "), "2022–2025, kept aside and never used for learning "
                  "or tuning. This is the fairest score."],
                 [html.B("Baseline (red dashed line): "), "how often you'd be right by always guessing the most common "
                  "answer. On the test set the model only just beats it."],
                 [html.B("Overfitting: "), "much better on the training set than on new years means the model partly "
                  "memorised the training years instead of learning patterns that carry over."],
                 RF_TECH_NOTE,
             )]),
        card("Confusion matrix (test years 2022–2025)",
             subtitle="What the model said vs what really happened. Rows are the real result, columns the prediction. "
                      "The diagonal is where it was right.",
             children=[dcc.Graph(id="rf-confusion", config=GRAPH_CONFIG), explain(
                 [html.B("A confusion matrix "), "shows where the model gets mixed up. Each row is what really "
                  "happened; each column is what the model said. Each cell shows how many times, and what share of "
                  "that row."],
                 "The diagonal, top-left to bottom-right, is where it was right; everything else is a miss.",
                 rf_confusion_text(),
             )]),
    ], className="two-col"),
    html.Div([
        card("Feature importance: which weather matters most",
             subtitle="Teal: how much the model leans on each kind of weather (its features). Blue: permutation "
                      "importance, how much worse it does on the test years without it.",
             children=[dcc.Graph(id="rf-importance", config=GRAPH_CONFIG), explain(
                 [html.B("Features "), "are the inputs the model uses, here the different kinds of weather."],
                 [html.B("Teal, importance: "), "the share of the model's decisions (splits) that use each feature. "
                  "Together they add up to 100%. It shows what the model relies on."],
                 [html.B("Blue, permutation importance: "), "each feature is shuffled (scrambled) on the test years and "
                  "the drop in accuracy is measured. A big drop means that feature really helps on years the model "
                  "hasn't seen."],
                 rf_importance_text(),
             )]),
        card("10-fold cross-validation, fold by fold",
             subtitle="Each fold holds back some years, learns from the rest, then is scored on the held-back years.",
             children=[dcc.Graph(id="rf-folds", config=GRAPH_CONFIG), explain(
                 "Each pair of bars is one fold, labelled with the year(s) held back. Whole years are held back "
                 "together so the model can't peek at the same year in training.",
                 [html.B("Grey, training accuracy: "), f"how often it was right on the years it learned from (about "
                  f"{RF['train']:.0f}% every time). ", html.B("Blue, validation accuracy: "), "how often it was right on "
                  "the held-back years, which swings from 0 to 100%."],
                 "It swings because in a single year most crops and months tend to get the same answer, so a fold is "
                 f"nearly all right or all wrong. Look at the dotted average ({RF['cv']:.0f}%), not any single fold.",
             )]),
    ], className="two-col"),
    card("Try a season (random forest)",
         subtitle="Start from a typical season and change the weather. The random forest gives the probability of a "
                  "Low, Normal or High yield.",
         children=[
        html.Div([rf_slider(c) for c in RF_SLIDERS[:3]], className="row"),
        html.Div([rf_slider(c) for c in RF_SLIDERS[3:]], className="row"),
        html.Div([dcc.Graph(id="rf-proba", config=GRAPH_CONFIG, className="proba-graph"),
                  html.Div(id="rf-verdict", className="verdict")], className="classify"),
        explain(
            "Each bar is the chance of that kind of yield for the season you've set. They add up to 100%.",
            [html.B("A random forest "), "is 300 small decision trees, each trained on a slightly different random "
             "sample of the years. Each tree votes, and the share of votes is the probability shown."],
            "Weather without a slider stays at its usual level. Move one slider at a time to see what pushes the "
            "forecast towards low or high.",
            [html.B("No crop input: "), "the updated model was trained on the 12 weather measures only (winter-sown, "
             "monthly temperature and monthly sunshine were removed to reduce overfitting), so the same weather gives "
             "the same answer for every crop."],
            [html.B("Settings: "), "300 trees, at most 3 questions deep, at least 96 rows per leaf, a random subset of "
             "the weather tried at each split, and balanced classes so Low years count as much as High ones. They "
             "were chosen by testing 120 combinations with 10-fold cross-validation on the training years only."],
        ),
        html.P("The model is only a little better than the baseline (always guessing), so read this as a lean, "
               "not a promise. "
               "The weather is from Cork and Kerry stations while the yields are for all of Ireland.", className="note"),
    ]),
])


# ------------------------------------------------------------ Munster map page
munster_page = html.Div([
    html.Div([
        html.Div([
            html.Div([html.H3(id="mu-map-title"), html.Button("Show all of Munster", id="mu-reset",
                                                              className="ghost-btn")],
                     className="map-head"),
            html.Div([
                html.Div([
                    dcc.Dropdown(id="mu-measure", options={"farm_type": "Farm type (k-means clusters)",
                                                           **{k: v[0] for k, v in mu.MEASURES.items()}},
                                 value="farm_type", clearable=False),
                    dcc.Dropdown(id="mu-year", options=mu.YEARS, value=2020, clearable=False),
                    dcc.Checklist(id="mu-labels", options=[{"label": " Show values", "value": "on"}],
                                  value=["on"], className="check"),
                ], className="map-controls"),
                dcc.Graph(id="mu-map", config={"displaylogo": False, "displayModeBar": False,
                                               # bundled copy, so the map also works offline
                                               "topojsonURL": "/assets/topojson/"},
                          className="map-graph"),
            ], className="map-wrap"),
            html.Div([explain(
                ["Each Munster county is coloured by what you picked: ", html.B("dark blue = lowest"), ", through purple "
                 "and pink, to ", html.B("orange = highest"), " of the six counties. The scale bar gives the values."],
                "Grey is the rest of Ireland, just for reference.",
                [html.B("Click a county"), " to outline it and see its figures on the right. ", html.B("Show all of Munster"),
                 " goes back to the totals."],
                "Figures are the official county totals from the CSO Census of Agriculture, taken in 2000, 2010 and 2020. "
                "'Change since previous census' compares with ten years earlier, so there's none for 2000.",
                "Small numbers can give big % changes: Clare's cereals went from 64 ha to 164 ha (+156%) but are still tiny.",
                [html.B("Farm type: "), "every county in Ireland is sorted into groups that farm in a similar way, by "
                 "comparing cereals, dairy cows, other cattle, sheep, rough grazing and farm size per hectare, using "
                 "k-means clustering (the same grouping method as on the Compare page). Per-hectare figures mean a "
                 "big county and a small one can still match. Counties outside Munster "
                 "are shown faded, so you can see which neighbours farm like each Munster county."],
                [html.B("Group names "), "come from what stands out most: the group with by far the most dairy cows per "
                 "hectare is ", html.I("Dairy"), ". The table under Counties compared shows each group's figures."],
                [html.B("Can you trust the groups? "), "The same four groups come out in 2000, 2010 and 2020 (only Meath "
                 "moves, from Dairy to Tillage), and they match Ireland's main farming systems. The silhouette score "
                 "(under the table below; 0 = overlapping, 1 = completely separate) is about 0.3–0.36, so the groups "
                 "are fairly distinct."],
                title="How to read this map",
            )], className="map-explain"),
        ], className="card map-card"),
        html.Div(id="mu-stats", className="mu-side"),
    ], className="mu-grid"),
    card("Counties compared", subtitle="What you picked on the map, for each Munster county, with the figure for "
                                     "all of Ireland. For Farm type: what each group farms.",
         children=[dcc.Graph(id="mu-bars", config=GRAPH_CONFIG), explain(
             "The six counties ranked by what you picked on the map, for the chosen census year. The county you "
             "clicked is shown in orange.",
             [html.B("Dashed line: "), "the figure for all of Ireland, shown for rates and shares (like % of land or cows "
              "per 100 ha), so you can see which counties are above or below it."],
             "Totals (hectares, cows, farms or sheep) have no Ireland line, because Ireland's total is far bigger than "
             "any one county's.",
             [html.B("For Farm type the bars become a table. "), "Each row is one farm type (with how many counties are "
              "in it), each column is one figure, and each cell is the group's average. ", html.B("Teal"),
              " means well above the Ireland average, white about average, grey below. It shows why each group got its "
              "name: the Dairy group has about 62 cows per 100 ha against roughly 25 elsewhere, Tillage has 22% of its "
              "land in cereals, and Hill & sheep has the most sheep and rough grazing. Hover over a cell to see the "
              "counties."],
         )]),
])

PAGE_BODIES = {"data": data_page, "weather": weather_page, "crops": crops_page,
               "compare": compare_page, "predict": predict_page, "model": model_page,
               "munster": munster_page}


# --------------------------------------------------------------- layout
def nav_option(key):
    name, icon, _ = PAGES[key]
    return {"label": html.Span([html.Span(className=f"ico {icon}"), html.Span(name)],
                               className="nav-item"),
            "value": key}


sidebar = html.Aside([
    html.Div([html.Div("C", className="logo-mark"),
              html.Div([html.Span("Cork Crop & Weather", className="logo-name")])], className="brand"),
    html.Div("Dashboard", className="nav-section"),
    dcc.RadioItems(id="nav", options=[nav_option(k) for k in PAGES], value="munster", className="nav"),
    html.Div("Data sources", className="nav-section"),
    html.A([html.Span(className="ico ico-cloud"), "Met Éireann"], className="nav-link",
           href="https://www.met.ie/climate/available-data/historical-data", target="_blank"),
    html.A([html.Span(className="ico ico-db"), "CSO crop figures"], className="nav-link",
           href="https://data.cso.ie/table/AQA04", target="_blank"),
    html.A([html.Span(className="ico ico-layers"), "FAO crop figures (UN)"], className="nav-link",
           href="https://www.fao.org/faostat/en/#data/QCL", target="_blank"),
    html.Div([html.Div("G5", className="avatar"),
              html.Div([html.Div("Group 5", className="user-name"),
                        html.Div("APPG5 · Sprints 2–3", className="user-role")])], className="side-user"),
], className="sidebar")

topbar = html.Div([
    html.Div([html.Span("Dashboard", className="crumb-muted"), html.Span("/", className="crumb-sep"),
              html.Span(id="crumb", className="crumb")], className="crumbs"),
    html.Div([html.Span(f"Weather {W_MIN}–{W_MAX}", className="chip"),
              html.Span(f"Crops {C_MIN}–{C_MAX}", className="chip")], className="top-right"),
], className="topbar")

app = Dash(__name__, title="Cork Crop & Weather")
server = app.server
app.layout = html.Div([
    sidebar,
    html.Main([
        topbar,
        html.Div([
            html.Div([html.Div(id="overline", className="overline"),
                      html.H1(id="page-title"),
                      html.P(id="page-desc", className="page-desc")], className="page-head"),
            html.Div(build_stats(), id="top-stats", className="stats"),
            *[html.Div(body, id=f"page-{key}", className="page-body") for key, body in PAGE_BODIES.items()],
        ], className="content"),
    ], className="main"),
    html.Div(id="resize-dummy", style={"display": "none"}),
    dcc.Store(id="mu-selected", data=None),
], className="shell")


@app.callback([Output(f"page-{k}", "style") for k in PAGES] +
              [Output("page-title", "children"), Output("page-desc", "children"), Output("crumb", "children"),
               Output("overline", "children"), Output("top-stats", "style")],
              Input("nav", "value"))
def show_page(page):
    """Sidebar navigation: show one page and hide the others."""
    styles = [{"display": "block" if k == page else "none"} for k in PAGES]
    name, _, desc = PAGES[page]
    # The Cork weather cards don't belong on the model and map pages, which have their own figures
    stats = {"display": "none"} if page in ("model", "munster") else {}
    return styles + [name, desc, name, OVERLINES[page], stats]


# Charts drawn while hidden come out the wrong width, so nudge Plotly to resize on page change
app.clientside_callback(
    "function(p){setTimeout(function(){window.dispatchEvent(new Event('resize'));},60);return '';}",
    Output("resize-dummy", "children"), Input("nav", "value"))


# ----------------------------------------------------------- callbacks
def get_dataset(name):
    if name == "raw_weather":
        return RAW_WEATHER, "station"
    if name == "raw_cso":
        return dl.load_raw_crops("CSO").rename(columns={"Year": "year"}), "Type of Crop"
    if name == "raw_fao":
        return dl.load_raw_crops("FAO").rename(columns={"Year": "year"}), "Item"
    if name == "weather":
        return WEATHER.drop(columns="date"), "station_name"
    return CROPS, "crop"


@app.callback(Output("data-category", "options"), Output("data-category", "value"),
              Output("data-years", "min"), Output("data-years", "max"),
              Output("data-years", "value"), Output("data-years", "marks"),
              Input("data-set", "value"))
def update_data_controls(name):
    """When the dataset changes, reset the category list and year range to fit it."""
    df, col = get_dataset(name)
    years = df["year"].astype(float)
    lo, hi = int(years.min()), int(years.max())
    marks = {y: str(y) for y in range(lo, hi + 1) if y % 10 == 0}
    return sorted(df[col].dropna().unique()), [], lo, hi, [lo, hi], marks


@app.callback(Output("data-table", "data"), Output("data-table", "columns"),
              Output("data-count", "children"),
              Input("data-set", "value"), Input("data-category", "value"),
              Input("data-years", "value"), Input("data-search", "value"))
def update_table(name, categories, years, search):
    df, col = get_dataset(name)
    out = dl.filter_table(df, years, col, categories, search)
    if name in ("weather", "crops"):
        out = dl.for_display(out)
    columns = [{"name": c, "id": c} for c in out.columns]
    return out.to_dict("records"), columns, f"Showing {len(out):,} of {len(df):,} rows"


@app.callback(Output("w-chart", "figure"), Output("w-note", "children"),
              Input("w-metric", "value"), Input("w-stations", "value"),
              Input("w-years", "value"), Input("w-period", "value"))
def update_weather(metric, stations, years, period):
    if not stations:
        return empty_fig("Pick at least one station"), ""
    d = dl.weather_series(WEATHER, metric, stations, years, period)
    if d.empty:
        return empty_fig("No data for this selection"), ""
    label = dl.WEATHER_METRICS[metric]
    if period == "Yearly" and metric in ("rain", "sun"):
        label = label.replace("(", "per year (")
    with PX_LOCK:
        fig = px.line(d, x="x", y=metric, color="station_name", markers=period == "Yearly", line_shape="spline",
                      color_discrete_sequence=COLOURS, labels={"station_name": "Station", metric: label})
    note = ("The yearly view only shows years with all 12 months recorded. "
            "Moore Park and Roches Point only have records from 2004.")
    fig.update_traces(line_smoothing=0.6)
    return styled_fig(fig, label), note


@app.callback(Output("c-chart", "figure"),
              Input("c-crops", "value"), Input("c-metric", "value"), Input("c-years", "value"))
def update_crops(crops, metric, years):
    if not crops:
        return empty_fig("Pick at least one crop")
    d = dl.crop_series(CROPS, metric, crops, years)
    if d.empty:
        return empty_fig("No data for this crop and measure – try 2008 onwards for area/production")
    label = dl.CROP_METRICS[metric]
    with PX_LOCK:
        fig = px.line(d, x="year", y=metric, color="crop", markers=True, line_shape="spline",
                      color_discrete_sequence=COLOURS, labels={"crop": "Crop", metric: label})
    fig.update_traces(line_smoothing=0.6)
    if metric == "yield_vs_trend_pct":
        fig.add_hline(y=0, line_dash="dot", line_color="#999")
    return styled_fig(fig, label)


@app.callback(Output("x-chart", "figure"), Output("x-summary", "children"),
              Input("x-crop", "value"), Input("x-weather", "value"), Input("x-years", "value"))
def update_compare(crop, weather, years):
    d = dl.compare_series(CROPS, crop, weather, years)
    if d.empty:
        return empty_fig("No data for this selection"), ""
    w_label = dl.COMPARE_WEATHER[weather]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=d["year"], y=d[weather], name=w_label, marker_color="#cdeee6", opacity=0.9)
    fig.add_scatter(x=d["year"], y=d["yield_t_per_ha"], name=f"{crop} yield (tonnes per ha)",
                    mode="lines+markers", line=dict(color=TEAL, width=2.5),
                    marker=dict(size=5), secondary_y=True)
    styled_fig(fig, w_label)
    fig.update_yaxes(title_text="Yield (tonnes per ha)", secondary_y=True, showgrid=False)

    # Plain-English summary: the 3 years with most and least of this weather, against a normal year
    high = d.nlargest(3, weather)
    low = d.nsmallest(3, weather)
    what = w_label.split(",")[0].split("(")[0].strip().lower()
    summary = (f"In the 3 years with the most {what}, {crop.lower()} yield was "
               f"{high['yield_vs_trend_pct'].mean():+.0f}% against a normal year. In the 3 years with the least, "
               f"it was {low['yield_vs_trend_pct'].mean():+.0f}%. Over all {len(d)} years there is "
               f"{link_words(d[weather].corr(d['yield_vs_trend_pct']))}.")
    return fig, summary


@app.callback(Output("k-features", "value"), Output("k-x", "value"), Input("x-crop", "value"))
def cluster_defaults(crop):
    """When the crop changes, switch to the weather that matters for that crop."""
    feats, _ = dl.default_features(crop)
    return feats, feats[0]


GROUP_GREYS = ["#64748b", "#94a3b8", "#cbd5e1"]


def short_name(group):
    """'Group 2: Wet summer' -> 'Group 2'."""
    return group.split(":")[0]


def group_colours(n):
    """Best group teal, worst red, the rest grey: colour only where it matters."""
    if n == 2:
        return [TEAL, RED]
    return [TEAL] + GROUP_GREYS[:n - 2] + [RED]


@app.callback(Output("k-chart", "figure"), Output("k-table", "data"), Output("k-headline", "children"),
              Output("k-why", "children"),
              Input("x-crop", "value"), Input("x-years", "value"), Input("k-groups", "value"),
              Input("k-x", "value"), Input("k-features", "value"))
def update_clusters(crop, years, k, x, features):
    default, reason = dl.default_features(crop)
    if sorted(features or []) == sorted(default) and len(default) == len(dl.CLUSTER_FEATURES):
        why = "Sorted by all six kinds of weather (there's no set choice for this crop)."
    elif sorted(features or []) == sorted(default):
        why = (f"Sorted by {' and '.join(CLUSTER_AXES[f].split(',')[0].split(' (')[0].lower() for f in default)}, "
               f"because {reason}.")
    else:
        why = "Your own choice of weather. Pick the crop again to go back to the recommended weather."
    if not features:
        return empty_fig("Pick at least one kind of weather to sort the years by"), [], "", why
    d, summary = dl.cluster_years(CROPS, crop, years, k, features)
    if d.empty:
        return empty_fig("Not enough years to sort – widen the year range"), [], "", why

    colours = dict(zip(summary["group"], group_colours(len(summary))))
    # Yield goes up the side: the point is whether each kind of season gave good or bad harvests
    fig = go.Figure()
    extremes = set(d.nlargest(1, "yield_vs_trend_pct")["year"]) | set(d.nsmallest(2, "yield_vs_trend_pct")["year"])
    for _, row in summary.iterrows():
        g = d[d["group"] == row["group"]]
        colour = colours[row["group"]]
        text = [f"{yr}" if yr in extremes else "" for yr in g["year"]]
        fig.add_scatter(x=g[x], y=g["yield_vs_trend_pct"], mode="markers+text", text=text,
                        textposition="middle right", textfont=dict(size=12, color=colour),
                        name=f"{row['group']}  (average {row['yield_vs_normal']:+.1f}%)",
                        marker=dict(size=11, color=colour, line=dict(width=1, color="white")),
                        customdata=g[["year"] + features],
                        hovertemplate="<b>%{customdata[0]}</b><br>" + row["group"] + "<br>" + f"{crop} yield vs normal: "
                                      "%{y:+.1f}%<br>" + CLUSTER_AXES[x].split(" (")[0] + ": %{x:.0f}<extra></extra>")
        # the group's average yield as a line across the chart
        fig.add_hline(y=row["yield_vs_normal"], line_color=colour, line_width=2, line_dash="dash")
    styled_fig(fig, f"{crop} yield vs normal (%)")
    fig.add_hline(y=0, line_color="#cbd5e1", line_width=1)
    fig.update_layout(hovermode="closest", height=480, legend=dict(y=-0.26, x=0, orientation="h"),
                      margin=dict(l=60, r=20, t=20, b=100), xaxis_title=CLUSTER_AXES[x])
    fig.update_yaxes(showgrid=False, ticksuffix="%", zeroline=False)

    best, worst = summary.iloc[0], summary.iloc[-1]
    explained, sil = summary.attrs["explained"], summary.attrs["silhouette"]
    clarity = (f"Silhouette score {sil:.2f}: " +
               ("the groups are clearly separate." if sil >= 0.5 else
                "the groups are fairly distinct." if sil >= 0.25 else
                "the groups overlap a lot, so treat this with caution."))
    name = lambda g: g.split(": ")[1].lower()
    headline = [html.B(f"{name(best['group']).capitalize()}: {best['yield_vs_normal']:+.0f}%"), " vs ",
                html.B(f"{name(worst['group'])}: {worst['yield_vs_normal']:+.0f}%"),
                f" against a normal {crop.lower()} yield. The type of season accounts for {share_words(explained)} "
                f"of the ups and downs in yield (variance explained). {clarity}"]
    table = summary.drop(columns=["group_no"]).round(1).to_dict("records")
    return fig, table, headline, why


# ------------------------------------------------------ prediction page
@lru_cache(maxsize=None)
def cached_backtest(crop):
    """Back-testing trains 40 models, so do it once per crop and reuse it."""
    return pr.backtest(CROPS, crop)


@app.callback(Output("p-results", "children"), Output("p-sentence", "children"),
              Input("p-crop", "value"), Input("p-rain", "value"),
              Input("p-temp", "value"), Input("p-sun", "value"))
def update_scenario(crop, rain, temp, sun):
    base = pr.typical_weather(CROPS, crop)
    weather = pr.scenario_weather(base, rain, temp, sun)
    errors = pr.score(cached_backtest(crop)).set_index("model")["avg_error"]
    trend, year = pr.latest_trend(CROPS, crop)
    tiles = [html.Div([
        html.Div("Normal yield", className="result-label"),
        html.Div([html.Span(f"{trend:.2f}", className="result-value"), html.Span(" t/ha", className="stat-unit")]),
        html.Div(f"What an average {year} season gives for {crop.lower()}", className="stat-sub"),
    ], className="result neutral")]
    words, within_error = [], True
    for name in pr.MODEL_NAMES:
        pct = float(pr.train(CROPS, crop, name).predict(pd.DataFrame([weather[pr.FEATURES]]))[0])
        err = float(errors[name])
        within_error &= abs(pct) <= err
        tiles.append(html.Div([
            html.Div(FORECAST_NAMES[name], className="result-label"),
            html.Div([html.Span(f"{trend * (1 + pct / 100):.2f}", className="result-value"),
                      html.Span(" t/ha", className="stat-unit"), delta_pill(pct, "%", 1)]),
            html.Div(f"Likely {trend * (1 + (pct - err) / 100):.2f}–{trend * (1 + (pct + err) / 100):.2f} t/ha. "
                     f"Typical error ±{err:.0f}% (uses {FORECAST_METHODS[name]})", className="stat-sub"),
        ], className="result"))
        words.append(f"the {FORECAST_NAMES[name].lower()} expects {pct:+.1f}%")

    changes = [txt for val, txt in ((rain, f"{rain:+d}% rain"), (temp, f"{temp:+g}°C"),
                                    (sun, f"{sun:+d}% sunshine")) if val]
    season = "an average season" if not changes else "a season with " + ", ".join(changes)
    sentence = f"For {crop.lower()} in {season}, {words[0]} and {words[1]} against a normal year."
    if within_error:
        sentence += (" Both are within their typical error of a normal yield, so take this as a direction, "
                     "not an exact figure.")
    return tiles, sentence


@app.callback(Output("p-score", "data"), Output("p-backtest", "figure"),
              Output("p-weights", "figure"), Output("p-rules", "children"),
              Input("p-crop", "value"))
def update_model_info(crop):
    results = cached_backtest(crop)
    fig = go.Figure()
    fig.add_scatter(x=results["year"], y=results["actual"], name="What really happened", mode="lines+markers",
                    line=dict(color="#1f2937", width=2.5))
    fig.add_scatter(x=results["year"], y=results["Linear Regression"], name=FORECAST_NAMES["Linear Regression"],
                    mode="lines+markers", line=dict(color=BLUE, dash="dash"))
    fig.add_scatter(x=results["year"], y=results["Decision Tree"], name=FORECAST_NAMES["Decision Tree"],
                    mode="lines+markers", line=dict(color=AMBER, dash="dot"))
    fig.add_hline(y=0, line_color="#cbd5e1", annotation_text="Normal year", annotation_position="bottom right")
    styled_fig(fig, f"{crop} yield vs normal (%)")

    w = pr.linear_weights(CROPS, crop)
    wfig = go.Figure(go.Bar(x=w.values, y=w.index, orientation="h",
                            marker_color=[TEAL if v > 0 else RED for v in w.values]))
    styled_fig(wfig, None)
    wfig.update_layout(height=300, hovermode="closest", xaxis_title="Weight: change in yield (%) per standard deviation",
                       margin=dict(l=150, r=20, t=20, b=40))
    scores = pr.score(results)
    scores["model"] = scores["model"].map(lambda m: FORECAST_NAMES.get(m, "Baseline (assume a normal year)"))
    rules = [html.Li([html.Span(r["when"] + ": "),
                      html.B(f"about {r['change_pct']:+.0f}%", className="up" if r["change_pct"] >= 0 else "down"),
                      html.Span(f" ({r['verdict']}, {r['seasons']} past seasons)", className="rule-note")])
             for r in pr.plain_rules(CROPS, crop)]
    return scores.to_dict("records"), fig, wfig, rules


# ------------------------------------------------------------ yield model callbacks
@app.callback(Output("rf-tiles", "children"), Output("rf-sets", "figure"), Output("rf-confusion", "figure"),
              Output("rf-importance", "figure"), Output("rf-folds", "figure"), Input("nav", "value"))
def update_rf_overview(page):
    e = rm.evaluation()
    s = e["summary"]
    test, train = s.loc["Test years (2022-2025)"], s.loc["Training years (2009-2021)"]
    gap = (train["accuracy"] - test["accuracy"]) * 100
    cm = e["confusion"]
    caught = {c: cm[i][i] / max(cm[i].sum(), 1) * 100 for i, c in enumerate(rm.CLASSES)}
    tiles = [
        stat_card("Test accuracy", f"{test['accuracy'] * 100:.0f}", "%", "ico-target", "teal",
                  f"Right on new years (2022–2025). Baseline: {e['baseline_accuracy'] * 100:.0f}% by always "
                  f"guessing '{e['baseline_class']}'",
                  delta_pill((test["accuracy"] - e["baseline_accuracy"]) * 100, " pts", 0)),
        stat_card("Recall: poor years", f"{caught['Low']:.0f}", "%", "ico-drop", "red",
                  "Recall = of the real Low-yield years, the share it caught"),
        stat_card("Recall: good years", f"{caught['High']:.0f}", "%", "ico-wheat", "blue",
                  "Of the real High-yield years, the share it caught"),
        stat_card("Overfitting gap", f"{gap:.0f}", "pts", "ico-forest", "purple",
                  f"{train['accuracy'] * 100:.0f}% on training years vs {test['accuracy'] * 100:.0f}% on test years: "
                  "it partly memorised the years it learned from",
                  progress=(test["accuracy"] / train["accuracy"] * 100, PURPLE)),
    ]

    names = {"Training years (2009-2021)": "Training set<br>(2009–2021)",
             "10-fold CV (held-out years)": "Cross-validation<br>(10 folds)",
             "Test set (2022-2025)": "Test set<br>(2022–2025)", "Test years (2022-2025)": "Test set<br>(2022–2025)"}
    sets = go.Figure(go.Bar(x=[names[n] for n in s.index], y=s["accuracy"] * 100,
                            marker_color=["#cbd5e1", BLUE, TEAL],
                            text=[f"{v * 100:.0f}%" for v in s["accuracy"]], textposition="outside"))
    sets.add_hline(y=e["baseline_accuracy"] * 100, line_dash="dash", line_color=RED,
                   annotation_text=f"Always guessing '{e['baseline_class']}': {e['baseline_accuracy'] * 100:.0f}%",
                   annotation_position="bottom left", annotation_font=dict(color=RED, size=11))
    styled_fig(sets, "Accuracy (% right)")
    sets.update_layout(hovermode="closest", yaxis_range=[0, 100], height=380, showlegend=False)

    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    conf = go.Figure(go.Heatmap(z=pct, x=[f"Predicted {c}" for c in rm.CLASSES],
                                y=[f"Actual {c}" for c in rm.CLASSES],
                                colorscale=[[0, "#f8fafc"], [1, TEAL]], showscale=False,
                                text=[[f"{cm[i][j]}<br>{pct[i][j]:.0f}%" for j in range(3)] for i in range(3)],
                                texttemplate="%{text}", textfont=dict(size=14),
                                hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    styled_fig(conf, None)
    conf.update_layout(height=380, hovermode="closest", yaxis_autorange="reversed")
    conf.update_xaxes(side="top")

    imp = e["importance"].sort_values("contribution_pct")
    impf = go.Figure()
    impf.add_bar(y=imp["label"], x=imp["contribution_pct"], orientation="h", name="Importance: share of splits (%)",
                 marker_color=TEAL)
    impf.add_bar(y=imp["label"], x=imp["test_drop_pts"], orientation="h",
                 name="Permutation importance: test accuracy drop (pts)",
                 marker_color=[BLUE if v > 0 else "#cbd5e1" for v in imp["test_drop_pts"]])
    styled_fig(impf, None)
    impf.update_layout(barmode="group", height=520, hovermode="closest", margin=dict(l=170, r=20, t=40, b=40))

    f = e["folds"]
    folds = go.Figure()
    folds.add_bar(x=f["held_out"], y=f["train_accuracy"] * 100, name="Training accuracy",
                  marker_color="#cbd5e1")
    folds.add_bar(x=f["held_out"], y=f["accuracy"] * 100, name="Validation accuracy (held-back years)",
                  marker_color=BLUE)
    folds.add_hline(y=f["accuracy"].mean() * 100, line_dash="dot", line_color=BLUE,
                    annotation_text=f"Average {f['accuracy'].mean() * 100:.0f}%", annotation_position="top left")
    styled_fig(folds, "Accuracy (% right)")
    folds.update_layout(barmode="group", height=520, hovermode="closest", yaxis_range=[0, 105],
                        xaxis_title="Year(s) held back")
    return tiles, sets, conf, impf, folds


@app.callback(Output("rf-proba", "figure"), Output("rf-verdict", "children"),
              *[Input(f"rf-{c}", "value") for c in RF_SLIDERS])
def update_rf_classify(*values):
    season = rm.typical_season()
    for col, v in zip(RF_SLIDERS, values):
        season[col] = v
    proba = rm.classify(season)
    colours = {"Low": RED, "Normal": "#94a3b8", "High": TEAL}
    fig = go.Figure(go.Bar(x=[proba[c] * 100 for c in rm.CLASSES], y=rm.CLASSES, orientation="h",
                           marker_color=[colours[c] for c in rm.CLASSES],
                           text=[f"{proba[c] * 100:.0f}%" for c in rm.CLASSES], textposition="outside"))
    styled_fig(fig, None)
    fig.update_layout(height=220, hovermode="closest", xaxis_range=[0, 100], xaxis_title="Chance (%)",
                      margin=dict(l=70, r=30, t=10, b=40), yaxis_autorange="reversed")
    best = max(proba, key=proba.get)
    return fig, [html.Div("Most likely", className="result-label"),
                 html.Div(f"{best} yield", className=f"verdict-value v-{best.lower()}"),
                 html.Div(f"{proba[best] * 100:.0f}% chance (the vote of 300 small decision trees)", className="stat-sub")]


# ------------------------------------------------------------ Munster map callbacks
@app.callback(Output("mu-year", "options"), Output("mu-year", "value"),
              Input("mu-measure", "value"), Input("mu-year", "value"))
def munster_years(measure, year):
    """Change measures compare with the previous census, so 2000 has none."""
    years = mu.YEARS[1:] if measure.endswith("change_pct") else mu.YEARS
    return years, year if year in years else years[-1]


@app.callback(Output("mu-selected", "data"), Input("mu-map", "clickData"), Input("mu-reset", "n_clicks"),
              prevent_initial_call=True)
def munster_select(click, _):
    from dash import ctx
    if ctx.triggered_id == "mu-reset" or not click:
        return None
    return click["points"][0].get("location")


def map_layout(fig):
    """Shared view and styling for the Munster map."""
    fig.update_geos(projection_type="mercator", lonaxis_range=[-11.9, -6.85], lataxis_range=[51.35, 53.3],
                    visible=False, bgcolor="#d6e8f4", showland=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560, font=dict(family=FONT),
                      paper_bgcolor="#d6e8f4", dragmode=False)
    return fig


def farm_type_map(year, labels, selected):
    """Map coloured by k-means farm type, plus a 'fingerprint' of what each type farms."""
    d, profile = mu.farm_types(MUNSTER_DF, year)
    inside = d[d["county"].isin(mu.COUNTIES)]
    outside = d[~d["county"].isin(mu.COUNTIES)]
    fig = go.Figure()
    ctx_ids = [f["id"] for f in IRELAND_GEO["features"]]
    for t in profile.index:
        colour = mu.TYPE_COLOURS[t]
        flat = [[0, colour], [1, colour]]
        names = set(outside.loc[outside["farm_type"] == t, "county"])
        out = [i for i in ctx_ids if mu.context_county(i) in names]
        if out:  # neighbours faded, so Munster stands out
            fig.add_trace(go.Choropleth(geojson=IRELAND_GEO, locations=out, featureidkey="id",
                                        z=[1] * len(out), colorscale=flat, showscale=False, marker_opacity=0.35,
                                        marker_line_color="#ffffff", marker_line_width=0.6,
                                        hovertemplate="%{location}<extra>" + t + "</extra>"))
        mun = inside[inside["farm_type"] == t]
        if len(mun):
            fig.add_trace(go.Choropleth(geojson=MUNSTER_GEO, locations=mun["county"], featureidkey="id",
                                        z=[1] * len(mun), colorscale=flat, showscale=False,
                                        marker_line_color="#ffffff", marker_line_width=1.5,
                                        hovertemplate="<b>%{location}</b><br>Farm type: " + t + "<extra></extra>"))
        # legend entry (an invisible point that only draws the key)
        fig.add_trace(go.Scattergeo(lat=[None], lon=[None], mode="markers", name=f"{t} ({profile.loc[t, 'n']})",
                                    marker=dict(size=12, symbol="square", color=colour)))
    # Any type with no county in view still needs to show its fill outside the view; nothing else to draw
    rest = [i for i in ctx_ids if mu.context_county(i) not in set(d["county"])]
    if rest:
        fig.add_trace(go.Choropleth(geojson=IRELAND_GEO, locations=rest, featureidkey="id", z=[0] * len(rest),
                                    colorscale=[[0, "#e8ecf1"], [1, "#e8ecf1"]], showscale=False,
                                    hoverinfo="skip"))
    if selected:
        fig.add_trace(go.Choropleth(geojson=MUNSTER_GEO, locations=[selected], featureidkey="id", z=[1],
                                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
                                    marker_line_color="#1d2939", marker_line_width=4, hoverinfo="skip"))
    if labels:
        pts = {f["id"]: f["properties"] for f in MUNSTER_GEO["features"]}
        fig.add_trace(go.Scattergeo(lat=[pts[c]["lat"] for c in inside["county"]],
                                    lon=[pts[c]["lon"] for c in inside["county"]], mode="text",
                                    text=[f"<b>{c}</b><br>{t}" for c, t in zip(inside["county"], inside["farm_type"])],
                                    textfont=dict(size=12, color="#ffffff", family=FONT), hoverinfo="skip",
                                    showlegend=False))
    map_layout(fig)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0.5, xanchor="center", y=0.02,
                                                   yanchor="bottom", bgcolor="rgba(255,255,255,0.9)",
                                                   font=dict(size=12), itemclick=False, itemdoubleclick=False))

    # Fingerprint: one row per farm type, one column per measure, shaded by how far above/below average
    cols = list(mu.FARM_FEATURES)
    zvals = profile[[f"z_{c}" for c in cols]].values
    text = [[f"{v:,.0f}" for v in profile.loc[t, cols]] for t in profile.index]
    rows = [f"{t} ({profile.loc[t, 'n']})" for t in profile.index]
    prints = go.Figure(go.Heatmap(z=zvals, x=[mu.FARM_FEATURES[c] for c in cols], y=rows, text=text,
                                  texttemplate="%{text}", textfont=dict(size=13, family=FONT),
                                  colorscale=[[0, "#f1f5f9"], [0.5, "#ffffff"], [1, "#1abb9c"]], zmid=0,
                                  showscale=False, xgap=3, ygap=3,
                                  customdata=[[profile.loc[t, "counties"]] * len(cols) for t in profile.index],
                                  hovertemplate="<b>%{y}</b><br>%{x}: %{text}<br>Counties: %{customdata}"
                                                "<extra></extra>"))
    styled_fig(prints, None)
    prints.update_layout(height=320, hovermode="closest", margin=dict(l=130, r=20, t=30, b=60),
                         xaxis=dict(side="top", showgrid=False, linecolor="rgba(0,0,0,0)"),
                         yaxis=dict(autorange="reversed", showgrid=False))
    sil = profile.attrs["silhouette"]
    prints.add_annotation(text="Teal = well above the Ireland average. "
                               f"Silhouette score {sil:.2f}: "
                               f"{'groups clearly separate' if sil >= 0.5 else 'groups fairly distinct' if sil >= 0.25 else 'groups overlap a lot'}. "
                               "Source: CSO Census of Agriculture " + str(year) + ".",
                          xref="paper", yref="paper", x=0, y=-0.18, showarrow=False, align="left",
                          font=dict(size=11, color="#94a3b8"))
    title = f"Farm type, {year}: counties grouped by how they farm"
    return fig, title, prints


@app.callback(Output("mu-map", "figure"), Output("mu-map-title", "children"), Output("mu-bars", "figure"),
              Input("mu-measure", "value"), Input("mu-year", "value"), Input("mu-labels", "value"),
              Input("mu-selected", "data"))
def munster_map(measure, year, labels, selected):
    if measure == "farm_type":
        return farm_type_map(year, labels, selected)
    label, unit, _ = mu.MEASURES[measure]
    d = mu.munster(MUNSTER_DF, year)
    d["text"] = [mu.fmt(v, measure) for v in d[measure]]

    # Plotly's SVG map (geo) works offline and without WebGL, unlike tile maps
    fig = go.Figure()
    fig.add_trace(go.Choropleth(geojson=IRELAND_GEO, locations=[f["id"] for f in IRELAND_GEO["features"]],
                                featureidkey="id", z=[0] * len(IRELAND_GEO["features"]),
                                colorscale=[[0, "#e8ecf1"], [1, "#e8ecf1"]], showscale=False,
                                marker_line_color="#ffffff", marker_line_width=0.6,
                                hovertemplate="%{location}<extra>Outside Munster</extra>"))
    fig.add_trace(go.Choropleth(geojson=MUNSTER_GEO, locations=d["county"], featureidkey="id", z=d[measure],
                                colorscale=MUNSTER_COLOURS, marker_line_color="#ffffff", marker_line_width=1.5,
                                customdata=d["text"], hovertemplate="<b>%{location}</b><br>" + label +
                                ": %{customdata}<extra></extra>",
                                colorbar=dict(orientation="h", x=0.5, xanchor="center", y=0.03, yanchor="bottom",
                                              len=0.7, thickness=12, outlinewidth=0, bgcolor="rgba(255,255,255,0.9)",
                                              title=dict(text=label + (f" ({unit})" if unit else ""), side="top"))))
    if selected:
        fig.add_trace(go.Choropleth(geojson=MUNSTER_GEO, locations=[selected], featureidkey="id", z=[1],
                                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
                                    marker_line_color="#f9a93a", marker_line_width=4, hoverinfo="skip"))
    if labels:
        pts = {f["id"]: f["properties"] for f in MUNSTER_GEO["features"]}
        fig.add_trace(go.Scattergeo(lat=[pts[c]["lat"] for c in d["county"]], lon=[pts[c]["lon"] for c in d["county"]],
                                    mode="text", text=[f"<b>{c}</b><br>{t}" for c, t in zip(d["county"], d["text"])],
                                    textfont=dict(size=12, color="#ffffff", family=FONT), hoverinfo="skip"))
    fig.update_geos(projection_type="mercator", lonaxis_range=[-11.9, -6.85], lataxis_range=[51.35, 53.3],
                    visible=False, bgcolor="#d6e8f4", showland=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560, showlegend=False, font=dict(family=FONT),
                      paper_bgcolor="#d6e8f4", dragmode=False)

    state = mu.totals(MUNSTER_DF, year, MUNSTER_DF["county"].unique())
    order = d.sort_values(measure)
    bars = go.Figure(go.Bar(x=order[measure], y=order["county"], orientation="h", text=order["text"],
                            textposition="outside",
                            marker_color=["#f9a93a" if c == selected else "#7d4a9e" for c in order["county"]]))
    if measure in state and pd.notna(state[measure]) and not measure in ("cereals_ha", "dairy_cows", "farms", "sheep"):
        bars.add_vline(x=state[measure], line_dash="dash", line_color="#94a3b8",
                       annotation_text=f"Ireland {mu.fmt(state[measure], measure)}", annotation_position="top")
    styled_fig(bars, None)
    bars.update_layout(height=320, hovermode="closest", xaxis_title=f"{label} ({year})",
                       margin=dict(l=90, r=60, t=30, b=40))
    return fig, f"{label}: {year}", bars


@app.callback(Output("mu-stats", "children"), Input("mu-year", "value"), Input("mu-selected", "data"))
def munster_stats(year, selected):
    s = mu.region_stats(MUNSTER_DF, year, selected)
    prev = year - 10 if year - 10 in mu.YEARS else None

    def block(title, icon, rows):
        return html.Div([html.Div([html.Span(className=f"ico {icon}"), title], className="mu-block-head"),
                         html.Div(rows, className="mu-block-body")], className="mu-block")

    def row(label, value):
        return html.Div([html.Div(label, className="mu-label"), html.Div(value, className="mu-value")],
                        className="mu-row")

    header = html.Div([
        html.Div("At a glance", className="mu-block-head plain"),
        html.Div([
            html.Div([html.Div(f"Census of Agriculture {year}", className="mu-label"),
                      html.Div(s["name"], className="mu-name")]),
            html.Div([html.Div("Farmed land", className="mu-label"),
                      html.Div(f"{s['farmed_ha']:,.0f} ha", className="mu-value big")]),
        ], className="mu-header"),
    ], className="mu-block")

    tiles = html.Div([
        block("Tillage", "ico-wheat", [
            row("Cereal area", f"{s['cereals_ha']:,.0f} ha"),
            row("Share of farmed land", f"{s['cereal_share_pct']:.1f}%  (Ireland {s['state_cereal_share_pct']:.1f}%)"),
            row("Share of Ireland's cereals", f"{s['share_of_state_cereals_pct']:.1f}%"),
        ]),
        block("Dairy", "ico-drop", [
            row("Dairy cows", f"{s['dairy_cows']:,.0f}"),
            row("Per 100 ha farmed", f"{s['cows_per_100ha']:.1f}  (Ireland {s['state_cows_per_100ha']:.1f})"),
            row("Share of Ireland's dairy cows", f"{s['share_of_state_dairy_pct']:.1f}%"),
        ]),
        block("Farms", "ico-layers", [
            row("Number of farms", f"{s['farms']:,.0f}"),
            row("Average farm size", f"{s['avg_farm_ha']:.1f} ha"),
            row("Specialist tillage farms", f"{s['tillage_farms']:,.0f}" if year == 2020 else "2020 only"),
        ]),
        block(f"Change since {prev}" if prev else "Change", "ico-chart", [
            row("Cereal area", (f"{s['cereals_change_pct']:+.1f}%" if prev else "No earlier census here")),
            row("Dairy cows", (f"{s['dairy_change_pct']:+.1f}%" if prev else "–")),
        ]),
    ], className="mu-tiles")

    # Farm type from the k-means grouping of all 26 counties
    types, _ = mu.farm_types(MUNSTER_DF, year)
    kind = dict(zip(types["county"], types["farm_type"]))
    def chip(t):
        return html.Span(t, className="type-chip", style={"background": mu.TYPE_COLOURS[t]})
    if selected:
        alike = sorted(c for c, t in kind.items() if t == kind[selected] and c != selected)
        body = [row("Group", chip(kind[selected])), row("Farms most like", ", ".join(alike))]
    else:
        body = [row(t, ", ".join(c for c in mu.COUNTIES if kind.get(c) == t))
                for t in mu.TYPE_ORDER if any(kind.get(c) == t for c in mu.COUNTIES)]
    farm_type = block("Farm type (k-means clusters)", "ico-layers", body)

    about = html.Div([
        html.Div("About this view", className="mu-block-head plain"),
        html.P(["Official county figures from the CSO ",
                html.A("Census of Agriculture", href="https://data.cso.ie/table/AVA32", target="_blank"),
                ", taken in 2000, 2010 and 2020. Munster grows about a quarter of Ireland's cereals, mostly in "
                "Cork, Tipperary and Waterford, which is why this app compares Ireland's crop yields with Cork "
                "weather. Small numbers give big % changes: Clare's cereals rose from 64 ha to 164 ha."],
               className="mu-about"),
    ], className="mu-block")
    return [header, farm_type, tiles, about]


def free_port(start=8050, tries=10):
    """Use 8050, or the next free port if another copy of the app is already running there."""
    import socket
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


if __name__ == "__main__":
    port = free_port()
    if port != 8050:
        print(f"Port 8050 is already in use (an older copy of the app?), so using {port} instead.")
    print(f"Open http://127.0.0.1:{port}")
    # debug=False hides Dash's developer panel; set it to True while coding
    app.run(debug=False, port=port)
