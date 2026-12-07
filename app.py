import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Beijing Air Quality Dashboard", page_icon="🌫", layout="wide")

# ------------------------------------------------------------------
# Settings you may need to change
# ------------------------------------------------------------------
DATA_CANDIDATES = [
    "PRSA_Data_Aotizhongxin_20130301-20170228.csv",
    "cleaned_air_quality.csv",
    "data/PRSA_Data_Aotizhongxin_20130301-20170228.csv",
]

# ------------------------------------------------------------------
# Plain-language helpers
# ------------------------------------------------------------------
AQI_LEVELS = [
    (0, 35, "Excellent", "#2ecc71", "Air is clean. Enjoy outdoor activities."),
    (35, 75, "Good", "#f1c40f", "Acceptable. Very sensitive people may notice effects."),
    (75, 115, "Lightly polluted", "#e67e22", "Children, elderly and people with asthma should limit long outdoor activity."),
    (115, 150, "Moderately polluted", "#e74c3c", "Reduce outdoor exercise. Sensitive groups should stay indoors."),
    (150, 250, "Heavily polluted", "#8e44ad", "Everyone should avoid outdoor exercise. Wear a mask outside."),
    (250, 10_000, "Severely polluted", "#7b241c", "Stay indoors. Use an air purifier if you have one."),
]


def level_of(value):
    for lo, hi, name, colour, advice in AQI_LEVELS:
        if lo <= value < hi:
            return name, colour, advice
    return AQI_LEVELS[-1][2:5]


FRIENDLY = {
    "PM2.5": "Fine dust (PM2.5)",
    "PM10": "Coarse dust (PM10)",
    "SO2": "Sulphur dioxide (SO2)",
    "NO2": "Nitrogen dioxide (NO2)",
    "CO": "Carbon monoxide (CO)",
    "O3": "Ozone (O3)",
    "TEMP": "Temperature (°C)",
    "PRES": "Air pressure",
    "DEWP": "Dew point (humidity indicator)",
    "RAIN": "Rainfall",
    "WSPM": "Wind speed (m/s)",
}
POLLUTANTS = list(FRIENDLY)
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
PERIOD_ORDER = ["Morning", "Afternoon", "Evening", "Night"]
PERIOD_HELP = {
    "Morning": "06:00–11:59", "Afternoon": "12:00–17:59",
    "Evening": "18:00–23:59", "Night": "00:00–05:59",
}


def strength_words(r):
    a = abs(r)
    strength = ("very strong" if a >= 0.7 else "strong" if a >= 0.5
                else "moderate" if a >= 0.3 else "weak" if a >= 0.1 else "almost no")
    if a < 0.1:
        return "almost no relationship"
    direction = "tend to rise together" if r > 0 else "move in opposite directions (when one goes up, the other tends to go down)"
    return f"a {strength} relationship: they {direction}"


def season_of(m):
    return ("Winter" if m in (12, 1, 2) else "Spring" if m in (3, 4, 5)
            else "Summer" if m in (6, 7, 8) else "Autumn")


def period_of(h):
    return ("Night" if h < 6 else "Morning" if h < 12 else "Afternoon" if h < 18 else "Evening")


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data...")
def load_data(source):
    df = pd.read_csv(source)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    else:
        df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("datetime").reset_index(drop=True)
    num_cols = [c for c in POLLUTANTS if c in df.columns]
    df[num_cols] = df[num_cols].interpolate(limit_direction="both")
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["hour"] = df["datetime"].dt.hour
    df["Season"] = df["month"].map(season_of)
    df["Time period"] = df["hour"].map(period_of)
    return df


source = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
if source is None:
    st.title("🌫 Beijing Air Quality Dashboard")
    st.info("Upload the Aotizhongxin CSV file to begin.")
    source = st.file_uploader("CSV file", type="csv")
    if source is None:
        st.stop()
data = load_data(source)

# ------------------------------------------------------------------
# Sidebar filters
# ------------------------------------------------------------------
st.sidebar.header("🎛 Filters")
st.sidebar.caption("Every chart on the page updates when you change these.")
years = sorted(data["year"].unique())
sel_years = st.sidebar.multiselect("Years", years, default=years)
sel_seasons = st.sidebar.multiselect("Seasons", SEASON_ORDER, default=SEASON_ORDER)
easy = st.sidebar.toggle("Show plain-language explanations", value=True)

with st.sidebar.expander("📖 Quick glossary"):
    st.markdown(
        "- **PM2.5**: tiny dust particles (thinner than a hair) that go deep into the lungs.\n"
        "- **µg/m³**: how much dust is in a cubic metre of air. Lower is better.\n"
        "- **Correlation**: do two things rise and fall together? +1 = always, 0 = never, −1 = opposite.\n"
        "- **Prediction error (MAE)**: on average, how far off a forecast is.\n"
        "- **Accuracy score (R²)**: 100% means perfect forecasts, 0% means no better than guessing the average."
    )

f = data[data["year"].isin(sel_years) & data["Season"].isin(sel_seasons)]
if f.empty:
    st.warning("No data for this selection. Please pick at least one year and one season.")
    st.stop()


def tip(text):
    if easy:
        st.info(f"💡 {text}")


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("🌫 Beijing Air Quality Dashboard")
st.caption("CSC4600 Data Mining Pair Assignment · Beijing Multi-Site Air Quality Dataset · "
           "Station: Aotizhongxin · 2013–2017")
if easy:
    st.markdown(
        "**What is this?** This page shows how polluted Beijing's air was, when it was worst, "
        "and how well a computer can forecast the next hour. Use the **filters on the left** and the "
        "**tabs below** to explore."
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Overview", "2️⃣ When is it worst?", "3️⃣ What goes with pollution?", "4️⃣ Forecasting", "5️⃣ Data"]
)

# ------------------------------------------------------------------
# 1. Overview
# ------------------------------------------------------------------
with tab1:
    st.header("Air Quality Overview")
    pm = f["PM2.5"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average PM2.5", f"{pm.mean():.1f} µg/m³", help="Add up all readings and divide by their number.")
    c2.metric("Typical (median) PM2.5", f"{pm.median():.1f} µg/m³", help="The middle reading: half of the hours were cleaner, half dirtier.")
    c3.metric("Worst hour recorded", f"{pm.max():.0f} µg/m³")
    c4.metric("Hourly readings", f"{len(f):,}")

    name, colour, advice = level_of(pm.mean())
    st.markdown(
        f"<div style='padding:14px;border-radius:10px;background:{colour}22;border-left:8px solid {colour}'>"
        f"<b>Average air quality for this selection: {name}.</b><br>{advice}</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    levels = pd.cut(pm, [a[0] for a in AQI_LEVELS] + [10_000], labels=[a[2] for a in AQI_LEVELS], right=False)
    share = levels.value_counts(normalize=True).reindex([a[2] for a in AQI_LEVELS]).fillna(0) * 100
    left, right = st.columns([1, 1])
    with left:
        fig = px.pie(values=share.values, names=share.index, hole=0.55,
                     color=share.index, color_discrete_map={a[2]: a[3] for a in AQI_LEVELS},
                     title="How often was the air in each category?")
        fig.update_traces(sort=False, textinfo="percent")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        unhealthy = (pm >= 75).mean() * 100
        st.metric("Share of hours above 75 µg/m³", f"{unhealthy:.1f}%",
                  help="75 is the point where China's standard says air is no longer 'good'.")
        who = (pm > 15).mean() * 100
        st.metric("Share of hours above WHO daily guideline (15 µg/m³)", f"{who:.1f}%")
        tip("A colour is shown for each category so you can tell at a glance how serious the pollution is. "
            "Green is clean; purple and dark red are dangerous.")

# ------------------------------------------------------------------
# 2. Descriptive analytics
# ------------------------------------------------------------------
with tab2:
    st.header("When is the air worst?")

    st.subheader("Trend over time")
    cA, cB = st.columns([2, 1])
    gran = cA.radio("Group readings by", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True)
    show_line = cB.checkbox("Show the 'no longer good' line (75 µg/m³)", value=True)
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[gran]
    trend = f.set_index("datetime")["PM2.5"].resample(rule).mean().dropna().reset_index()
    fig = px.line(trend, x="datetime", y="PM2.5", labels={"datetime": "Date", "PM2.5": "Average PM2.5 (µg/m³)"})
    if show_line:
        fig.add_hline(y=75, line_dash="dash", line_color="orange", annotation_text="Above this = polluted")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    tip("Peaks show polluted periods. Notice they repeat every year around winter.")

    st.subheader("Season and time of day")
    s1, s2 = st.columns(2)
    seas = f.groupby("Season")["PM2.5"].mean().reindex([s for s in SEASON_ORDER if s in sel_seasons]).reset_index()
    top_s = seas.loc[seas["PM2.5"].idxmax()]
    fig = px.bar(seas, x="Season", y="PM2.5", text=seas["PM2.5"].round(1), title="Average PM2.5 by season",
                 color=(seas["Season"] == top_s["Season"]).map({True: "Highest", False: "Other"}),
                 color_discrete_map={"Highest": "#e74c3c", "Other": "#5dade2"})
    fig.update_layout(showlegend=False, yaxis_title="µg/m³")
    s1.plotly_chart(fig, use_container_width=True)
    s1.success(f"Dirtiest season: **{top_s['Season']}** ({top_s['PM2.5']:.1f} µg/m³)")

    per = f.groupby("Time period")["PM2.5"].mean().reindex(PERIOD_ORDER).reset_index()
    top_p = per.loc[per["PM2.5"].idxmax()]
    per["Label"] = per["Time period"].map(lambda p: f"{p} ({PERIOD_HELP[p]})")
    fig = px.bar(per, x="Label", y="PM2.5", text=per["PM2.5"].round(1), title="Average PM2.5 by time of day",
                 color=(per["Time period"] == top_p["Time period"]).map({True: "Highest", False: "Other"}),
                 color_discrete_map={"Highest": "#e74c3c", "Other": "#5dade2"})
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="µg/m³")
    s2.plotly_chart(fig, use_container_width=True)
    s2.success(f"Dirtiest time of day: **{top_p['Time period']}** ({top_p['PM2.5']:.1f} µg/m³)")

    st.subheader("Hour by hour")
    hr = f.groupby("hour")["PM2.5"].mean().reset_index()
    best, worst = hr.loc[hr["PM2.5"].idxmin()], hr.loc[hr["PM2.5"].idxmax()]
    fig = px.line(hr, x="hour", y="PM2.5", markers=True,
                  labels={"hour": "Hour of day (0 = midnight, 12 = noon)", "PM2.5": "Average PM2.5 (µg/m³)"})
    fig.add_vline(x=best["hour"], line_dash="dot", line_color="green", annotation_text="Cleanest")
    fig.add_vline(x=worst["hour"], line_dash="dot", line_color="red", annotation_text="Dirtiest")
    st.plotly_chart(fig, use_container_width=True)
    st.success(f"🏃 Best time for outdoor exercise: around **{int(best['hour']):02d}:00** "
               f"({best['PM2.5']:.0f} µg/m³). Worst: around **{int(worst['hour']):02d}:00** ({worst['PM2.5']:.0f} µg/m³).")

    with st.expander("🔥 Heatmap: month vs hour (see everything at once)"):
        heat = f.pivot_table(index="month", columns="hour", values="PM2.5", aggfunc="mean")
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                        labels=dict(x="Hour of day", y="Month (1 = Jan)", color="µg/m³"))
        st.plotly_chart(fig, use_container_width=True)
        tip("Darker red = more pollution. Look for the dark band in winter months.")

# ------------------------------------------------------------------
# 2.5 Correlation
# ------------------------------------------------------------------
with tab3:
    st.header("What goes together with pollution?")
    tip("If two things have a strong relationship, one can help explain or predict the other. "
        "A relationship does not prove one *causes* the other.")
    cols = [c for c in POLLUTANTS if c in f.columns]
    x_var = st.selectbox("Pick a first measurement", cols, index=cols.index("PM2.5"), format_func=FRIENDLY.get)
    y_var = st.selectbox("Pick a second measurement", cols, index=cols.index("PM10") if "PM10" in cols else 1,
                         format_func=FRIENDLY.get)
    r = f[x_var].corr(f[y_var])
    st.metric("Correlation", f"{r:.3f}")
    st.markdown(f"**In plain words:** {FRIENDLY[x_var]} and {FRIENDLY[y_var]} have {strength_words(r)}.")
    sample = f.sample(min(3000, len(f)), random_state=1)
    fig = px.scatter(sample, x=x_var, y=y_var, opacity=0.35, color="Season",
                     category_orders={"Season": SEASON_ORDER},
                     labels={x_var: FRIENDLY[x_var], y_var: FRIENDLY[y_var]})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("What is linked most strongly to fine dust (PM2.5)?")
    cr = f[cols].corr()["PM2.5"].drop("PM2.5").sort_values()
    fig = px.bar(cr, orientation="h", labels={"value": "Correlation with PM2.5 (−1 to +1)", "index": ""},
                 color=cr.values, color_continuous_scale="RdBu_r", range_color=[-1, 1])
    fig.update_layout(coloraxis_showscale=False, yaxis=dict(tickmode="array", tickvals=list(cr.index),
                                                            ticktext=[FRIENDLY[i] for i in cr.index]))
    st.plotly_chart(fig, use_container_width=True)
    tip("Bars to the right: rise together with PM2.5 (e.g. other dust, CO). "
        "Bars to the left: drop when PM2.5 rises (e.g. strong wind blows pollution away).")
    with st.expander("Full correlation table (for technical readers)"):
        fig = px.imshow(f[cols].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------
# 3. Predictive analytics
# ------------------------------------------------------------------
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "hour", "month"]
MODEL_NAMES = {
    "Mean Baseline": "Always guess the average",
    "Persistence Baseline": "Next hour = this hour",
    "Decision Tree": "Decision Tree (learns patterns)",
    "PCA Decision Tree": "Simplified Decision Tree (PCA)",
}


@st.cache_resource(show_spinner="Training forecasting models...")
def train_models(df):
    d = df.copy()
    d["target"] = d["PM2.5"].shift(-1)
    d = d.dropna(subset=FEATURES + ["target"])
    split = int(len(d) * 0.8)
    train, test = d.iloc[:split], d.iloc[split:]
    tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42).fit(train[FEATURES], train["target"])
    pca_tree = make_pipeline(StandardScaler(), PCA(n_components=0.95), DecisionTreeRegressor(
        max_depth=8, min_samples_leaf=5, random_state=42)).fit(train[FEATURES], train["target"])
    preds = {
        "Mean Baseline": np.full(len(test), train["target"].mean()),
        "Persistence Baseline": test["PM2.5"].values,
        "Decision Tree": tree.predict(test[FEATURES]),
        "PCA Decision Tree": pca_tree.predict(test[FEATURES]),
    }
    rows = []
    for k, p in preds.items():
        rows.append({"Model": k, "MAE": mean_absolute_error(test["target"], p),
                     "RMSE": mean_squared_error(test["target"], p) ** 0.5, "R2": r2_score(test["target"], p)})
    return {"results": pd.DataFrame(rows), "test": test, "preds": preds, "tree": tree,
            "medians": train[FEATURES].median()}


with tab4:
    st.header("Can we forecast the next hour?")
    st.caption("Forecasting uses the full dataset (filters on the left do not apply here). "
               "The first 80% of the time is used to teach the models; the last 20% is used to test them.")
    M = train_models(data)
    res = M["results"].copy()
    res["Model (plain name)"] = res["Model"].map(MODEL_NAMES)

    metric = st.radio("Compare models by", ["Average error (MAE)", "Big-miss error (RMSE)", "Accuracy score (R²)"],
                      horizontal=True)
    col = {"Average error (MAE)": "MAE", "Big-miss error (RMSE)": "RMSE", "Accuracy score (R²)": "R2"}[metric]
    explain = {
        "MAE": "On average, how many µg/m³ the forecast is off by. **Lower is better.**",
        "RMSE": "Like the average error, but punishes big misses more. **Lower is better.**",
        "R2": "How much of the ups and downs the model captures. **Closer to 1 (100%) is better.**",
    }[col]
    st.markdown(explain)
    best_row = res.loc[res[col].idxmax() if col == "R2" else res[col].idxmin()]
    fig = px.bar(res, x="Model (plain name)", y=col, text=res[col].round(3),
                 color=(res["Model"] == best_row["Model"]).map({True: "Best", False: "Other"}),
                 color_discrete_map={"Best": "#2ecc71", "Other": "#5dade2"})
    fig.update_layout(showlegend=False, xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    b = res.set_index("Model")
    st.success(
        f"🏆 **Best model: {MODEL_NAMES[best_row['Model']]}.** Its forecasts are off by about "
        f"**{b.loc[best_row['Model'], 'MAE']:.1f} µg/m³** on average and capture "
        f"**{b.loc[best_row['Model'], 'R2'] * 100:.1f}%** of the ups and downs."
    )
    tip("Why does 'next hour = this hour' do so well? Air pollution changes slowly: if the air is dirty now, "
        "it is almost always still dirty an hour later. The Decision Tree is close behind, "
        "so it could become more useful for forecasting further ahead.")
    with st.expander("Show full results table"):
        st.dataframe(res[["Model", "MAE", "RMSE", "R2"]].round(4), hide_index=True, use_container_width=True)

    st.subheader("Actual vs predicted")
    test = M["test"]
    cA, cB = st.columns([1, 2])
    chosen = cA.selectbox("Model", list(MODEL_NAMES), index=2, format_func=MODEL_NAMES.get)
    n = len(test)
    window = cB.slider("Zoom in on a period (hours from start of test period)", 0, n, (0, min(300, n)), step=1)
    seg = test.iloc[window[0]:window[1]]
    fig = go.Figure()
    fig.add_scatter(x=seg["datetime"] + pd.Timedelta(hours=1), y=seg["target"], name="Actual", line=dict(color="#2c3e50"))
    fig.add_scatter(x=seg["datetime"] + pd.Timedelta(hours=1), y=M["preds"][chosen][window[0]:window[1]],
                    name="Predicted", line=dict(color="#e74c3c", dash="dot"))
    fig.update_layout(yaxis_title="PM2.5 (µg/m³)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    tip("The closer the red dotted line follows the dark line, the better the forecast. "
        "Drag the slider to zoom in on a few days.")

    st.subheader("🔮 Try it yourself: forecast the next hour")
    st.caption("Move the sliders to describe the weather right now. The Decision Tree will forecast PM2.5 one hour from now.")
    med = M["medians"]
    p1, p2, p3 = st.columns(3)
    cur = p1.slider("PM2.5 right now (µg/m³)", 0, 500, int(med["PM2.5"]))
    pm10 = p1.slider("PM10 right now (µg/m³)", 0, 600, int(med["PM10"]))
    wind = p2.slider("Wind speed (m/s)", 0.0, 10.0, float(round(med["WSPM"], 1)))
    temp = p2.slider("Temperature (°C)", -20, 40, int(med["TEMP"]))
    hour = p3.slider("Hour of day", 0, 23, 12)
    month = p3.slider("Month", 1, 12, 1)
    row = med.copy()
    row.update({"PM2.5": cur, "PM10": pm10, "WSPM": wind, "TEMP": temp, "hour": hour, "month": month})
    pred = float(M["tree"].predict(pd.DataFrame([row[FEATURES]]))[0])
    lvl, colr, adv = level_of(pred)
    st.metric("Forecast PM2.5 next hour", f"{pred:.0f} µg/m³", delta=f"{pred - cur:+.0f} vs now", delta_color="inverse")
    st.markdown(
        f"<div style='padding:14px;border-radius:10px;background:{colr}22;border-left:8px solid {colr}'>"
        f"<b>{lvl}</b> – {adv}</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 4. Data story + dataset
# ------------------------------------------------------------------
with tab5:
    st.header("Data Story")
    pm = f["PM2.5"]
    r_pm = f["PM2.5"].corr(f["PM10"])
    st.markdown(
        f"""
- Across the selected period, the **average** PM2.5 was **{pm.mean():.2f} µg/m³** and the **typical (median)** was **{pm.median():.0f} µg/m³**.
- **{top_s['Season']}** was the dirtiest season ({top_s['PM2.5']:.1f} µg/m³), and **{top_p['Time period'].lower()}** was the dirtiest time of day ({top_p['PM2.5']:.1f} µg/m³).
- PM2.5 and PM10 have {strength_words(r_pm)} (correlation {r_pm:.3f}).
- For forecasting the next hour, **{MODEL_NAMES[best_row['Model']]}** performed best (average error {b.loc[best_row['Model'], 'MAE']:.1f} µg/m³).
- **Take-away:** watching seasonal and hourly patterns helps people plan when to be outdoors, and even simple models can give useful short-term warnings.
"""
    )

    st.header("Dataset Preview")
    st.caption("Browse the cleaned data for your current filters.")
    with st.expander("View cleaned dataset"):
        show_cols = ["datetime"] + [c for c in POLLUTANTS if c in f.columns] + ["Season", "Time period"]
        st.dataframe(f[show_cols], use_container_width=True)
        st.download_button("⬇ Download this selection (CSV)", f[show_cols].to_csv(index=False).encode(),
                           "beijing_air_quality_filtered.csv", "text/csv")

st.divider()
st.caption("CSC4600 Data Mining Pair Assignment | Beijing Multi-Site Air Quality Dataset")
