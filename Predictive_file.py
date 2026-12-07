
import streamlit as st
import pandas as pd
import numpy as np

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Beijing Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide"
)

st.title("🌫️ Beijing Air Quality Dashboard")

st.markdown("""
### CSC4600 Data Mining Pair Assignment
**Dataset:** Beijing Multi-Site Air Quality Dataset  
**Monitoring Station:** Aotizhongxin  
**Period:** 2013–2017
""")

st.divider()


# =====================================================
# 2. LOAD DATA
# =====================================================

@st.cache_data
def load_cleaned_data():
    return pd.read_csv("cleaned_air_quality.csv")


@st.cache_data
def load_prediction_data():
    return pd.read_csv("prediction_results.csv")


try:
    df = load_cleaned_data()

except Exception as e:
    st.error("Unable to load cleaned_air_quality.csv")
    st.write("Check that the file is in your main GitHub repository.")
    st.code(str(e))
    st.stop()


try:
    prediction_df = load_prediction_data()

except Exception as e:
    prediction_df = None
    st.warning("Prediction results CSV could not be loaded.")
    st.code(str(e))


# =====================================================
# 3. DATA PREPARATION
# =====================================================

required_columns = [
    "PM2.5", "year", "month", "day", "hour"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()


df["DateTime"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]],
    errors="coerce"
)

df = df.dropna(
    subset=["DateTime", "PM2.5"]
)


# =====================================================
# 4. SIDEBAR FILTERS
# =====================================================

st.sidebar.title("Dashboard Filters")

available_years = sorted(
    df["year"].dropna().unique().tolist()
)

selected_years = st.sidebar.multiselect(
    "Select Year",
    options=available_years,
    default=available_years
)

if not selected_years:
    st.warning("Please select at least one year.")
    st.stop()

filtered_df = df[
    df["year"].isin(selected_years)
].copy()


# =====================================================
# 5. AIR QUALITY OVERVIEW
# =====================================================

st.header("1. Air Quality Overview")

st.write(
    "This section presents the overall PM2.5 "
    "concentration using key statistical indicators."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Average PM2.5",
    f"{filtered_df['PM2.5'].mean():.2f} µg/m³"
)

col2.metric(
    "Median PM2.5",
    f"{filtered_df['PM2.5'].median():.2f} µg/m³"
)

col3.metric(
    "Maximum PM2.5",
    f"{filtered_df['PM2.5'].max():.2f} µg/m³"
)

col4.metric(
    "Total Observations",
    f"{len(filtered_df):,}"
)

st.divider()


# =====================================================
# 6. DESCRIPTIVE ANALYTICS
# =====================================================

st.header("2. Descriptive Analytics")


# -----------------------------------------------------
# 6.1 PM2.5 TREND OVER TIME
# -----------------------------------------------------

st.subheader("2.1 PM2.5 Trend Over Time")

monthly_pm25 = (
    filtered_df
    .groupby(["year", "month"])["PM2.5"]
    .mean()
    .reset_index()
)

monthly_pm25["Period"] = (
    monthly_pm25["year"].astype(int).astype(str)
    + "-"
    + monthly_pm25["month"].astype(int)
    .astype(str).str.zfill(2)
)

monthly_pm25 = monthly_pm25.sort_values(
    ["year", "month"]
)

st.line_chart(
    monthly_pm25.set_index("Period")["PM2.5"],
    use_container_width=True
)


# -----------------------------------------------------
# 6.2 SEASONAL ANALYSIS
# -----------------------------------------------------

st.subheader("2.2 Average PM2.5 by Season")

if "Season" in filtered_df.columns:

    seasonal_pm25 = (
        filtered_df
        .groupby("Season")["PM2.5"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        seasonal_pm25,
        use_container_width=True
    )

    st.write(
        f"Highest seasonal average: "
        f"**{seasonal_pm25.idxmax()}** "
        f"({seasonal_pm25.max():.2f} µg/m³)"
    )

else:
    st.info("Season column is unavailable.")


# -----------------------------------------------------
# 6.3 TIME PERIOD ANALYSIS
# -----------------------------------------------------

st.subheader("2.3 Average PM2.5 by Time Period")

if "Time_Period" in filtered_df.columns:

    time_pm25 = (
        filtered_df
        .groupby("Time_Period")["PM2.5"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        time_pm25,
        use_container_width=True
    )

    st.write(
        f"Highest PM2.5 time period: "
        f"**{time_pm25.idxmax()}** "
        f"({time_pm25.max():.2f} µg/m³)"
    )

else:
    st.info("Time_Period column is unavailable.")


# -----------------------------------------------------
# 6.4 HOURLY ANALYSIS
# -----------------------------------------------------

st.subheader("2.4 Average PM2.5 by Hour")

hourly_pm25 = (
    filtered_df
    .groupby("hour")["PM2.5"]
    .mean()
)

st.line_chart(
    hourly_pm25,
    use_container_width=True
)


# -----------------------------------------------------
# 6.5 POLLUTANT CORRELATION
# -----------------------------------------------------

st.subheader("2.5 Pollutant Correlation")

pollutants = [
    "PM2.5", "PM10", "SO2", "NO2",
    "CO", "O3", "TEMP", "PRES",
    "DEWP", "RAIN", "WSPM"
]

available_pollutants = [
    col for col in pollutants
    if col in filtered_df.columns
]

correlation = filtered_df[
    available_pollutants
].corr(numeric_only=True)

st.dataframe(
    correlation.round(3),
    use_container_width=True
)

if "PM10" in correlation.columns:

    st.write(
        "Correlation between PM2.5 and PM10: "
        f"**{correlation.loc['PM2.5', 'PM10']:.3f}**"
    )

st.divider()


# =====================================================
# 7. PREDICTIVE ANALYTICS
# =====================================================

st.header("3. Predictive Analytics")

st.write(
    "This section presents the evaluation of models "
    "used to predict next-hour PM2.5 concentration."
)


# -----------------------------------------------------
# 7.1 MODEL PERFORMANCE
# -----------------------------------------------------

st.subheader("3.1 Model Performance Comparison")

model_results = pd.DataFrame({

    "Model": [
        "Mean Baseline",
        "Persistence Baseline",
        "Decision Tree",
        "PCA Decision Tree"
    ],

    "MAE": [
        61.7245,
        10.5743,
        11.2109,
        21.1040
    ],

    "RMSE": [
        84.3767,
        19.7010,
        20.4344,
        30.9350
    ],

    "R2": [
        -0.0011,
        0.9454,
        0.9413,
        0.8654
    ]
})

st.dataframe(
    model_results.style.format({
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2": "{:.4f}"
    }),
    use_container_width=True
)


# -----------------------------------------------------
# 7.2 MAE COMPARISON
# -----------------------------------------------------

st.subheader("3.2 Mean Absolute Error (MAE)")

st.bar_chart(
    model_results.set_index("Model")[["MAE"]],
    use_container_width=True
)


# -----------------------------------------------------
# 7.3 RMSE COMPARISON
# -----------------------------------------------------

st.subheader("3.3 Root Mean Squared Error (RMSE)")

st.bar_chart(
    model_results.set_index("Model")[["RMSE"]],
    use_container_width=True
)


# -----------------------------------------------------
# 7.4 R-SQUARED COMPARISON
# -----------------------------------------------------

st.subheader("3.4 R-squared Comparison")

st.bar_chart(
    model_results.set_index("Model")[["R2"]],
    use_container_width=True
)


# -----------------------------------------------------
# 7.5 MODEL INTERPRETATION
# -----------------------------------------------------

st.subheader("3.5 Model Interpretation")

st.info("""
The Persistence Baseline achieved the best performance
among the evaluated models.

It recorded:

- MAE: 10.5743
- RMSE: 19.7010
- R²: 0.9454

The Decision Tree achieved an MAE of 11.2109
and an R² of 0.9413.

Therefore, the Persistence Baseline performed
slightly better than the Decision Tree on the
test dataset.
""")


# -----------------------------------------------------
# 7.6 ACTUAL VS PREDICTED PM2.5
# -----------------------------------------------------

st.subheader("3.6 Actual vs Predicted PM2.5")

if prediction_df is not None:

    actual_candidates = [
        "Actual",
        "actual",
        "y_test",
        "y_true",
        "Actual_PM2.5",
        "PM2.5_actual"
    ]

    predicted_candidates = [
        "Predicted",
        "predicted",
        "y_pred",
        "Prediction",
        "Predicted_PM2.5",
        "PM2.5_predicted"
    ]

    actual_col = next(
        (
            col for col in actual_candidates
            if col in prediction_df.columns
        ),
        None
    )

    predicted_col = next(
        (
            col for col in predicted_candidates
            if col in prediction_df.columns
        ),
        None
    )

    if actual_col and predicted_col:

        comparison_df = prediction_df[
            [actual_col, predicted_col]
        ].copy()

        comparison_df.columns = [
            "Actual PM2.5",
            "Predicted PM2.5"
        ]

        st.line_chart(
            comparison_df.reset_index(drop=True),
            use_container_width=True
        )

    else:

        st.warning(
            "Actual and predicted columns were not "
            "identified automatically."
        )

        st.write(
            "Available columns:",
            prediction_df.columns.tolist()
        )

else:

    st.warning(
        "Prediction results are unavailable. "
        "Please check prediction_results.csv."
    )

st.divider()


# =====================================================
# 8. DATA STORY
# =====================================================

st.header("4. Data Story")

st.markdown("""
The analysis of Beijing's Aotizhongxin air quality
indicates that PM2.5 concentration varies across
seasons and times of the day.

The overall mean PM2.5 concentration was
**82.20 µg/m³**, while the median was **58 µg/m³**.

Winter recorded the highest seasonal average at
**94.72 µg/m³**, followed by autumn at 86.22 µg/m³.
Night recorded the highest time-period average at
**90.08 µg/m³**.

PM2.5 also showed a strong positive relationship
with PM10, with a correlation of **0.874**.

For predictive modelling, the Persistence Baseline
achieved the lowest MAE of 10.5743 and the highest
R² of 0.9454 among the evaluated models.

Overall, these findings demonstrate the importance
of monitoring seasonal and hourly air-quality
variations and using suitable predictive methods
to support air-quality assessment.
""")

st.divider()


# =====================================================
# 9. DATASET PREVIEW
# =====================================================

st.header("5. Dataset Preview")

st.write(
    "Explore the cleaned air-quality dataset "
    "using the selected year filter."
)

with st.expander("View Cleaned Dataset"):

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

st.caption(
    "CSC4600 Data Mining Pair Assignment | "
    "Beijing Multi-Site Air Quality Dataset"
)
