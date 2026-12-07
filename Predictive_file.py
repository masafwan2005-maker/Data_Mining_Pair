
import streamlit as st
import pandas as pd
import numpy as np

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Beijing Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide"
)

# =====================================================
# DASHBOARD TITLE
# =====================================================

st.title("🌫️ Beijing Air Quality Dashboard")

st.markdown(
    """
    **CSC4600 Data Mining Pair Assignment**

    Air Quality Analysis – Aotizhongxin Monitoring Station
    """
)

st.divider()

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_air_quality.csv")


try:
    df = load_data()

except Exception as e:
    st.error("Unable to load cleaned_air_quality.csv.")
    st.write("Check that your CSV file is inside the data folder.")
    st.code(str(e))
    st.stop()


# =====================================================
# DATA PREPARATION
# =====================================================

required_columns = ["PM2.5", "year", "month", "day", "hour"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}. "
        "Please check your cleaned dataset."
    )
    st.stop()


df["DateTime"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]],
    errors="coerce"
)

df = df.dropna(subset=["DateTime", "PM2.5"])


# =====================================================
# SIDEBAR FILTERS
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
# SECTION 1: OVERVIEW
# =====================================================

st.header("1. Air Quality Overview")

st.write(
    "This section presents the overall air quality "
    "conditions using key PM2.5 indicators."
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
# SECTION 2: DESCRIPTIVE ANALYTICS
# =====================================================

st.header("2. Descriptive Analytics")

# -----------------------------------------------------
# 2.1 PM2.5 Trend Over Time
# -----------------------------------------------------

st.subheader("2.1 PM2.5 Trend Over Time")

monthly_pm25 = (
    filtered_df.groupby(
        ["year", "month"]
    )["PM2.5"]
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
# 2.2 Seasonal Analysis
# -----------------------------------------------------

st.subheader("2.2 Average PM2.5 by Season")

if "Season" in filtered_df.columns:

    seasonal_pm25 = (
        filtered_df.groupby("Season")["PM2.5"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        seasonal_pm25,
        use_container_width=True
    )

    st.write(
        f"Highest average PM2.5 season: "
        f"**{seasonal_pm25.idxmax()}** "
        f"({seasonal_pm25.max():.2f} µg/m³)"
    )

else:
    st.info("Season column is not available in the dataset.")

# -----------------------------------------------------
# 2.3 Time Period Analysis
# -----------------------------------------------------

st.subheader("2.3 PM2.5 by Time Period")

if "Time_Period" in filtered_df.columns:

    time_pm25 = (
        filtered_df.groupby("Time_Period")["PM2.5"]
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
    st.info("Time_Period column is not available.")

# -----------------------------------------------------
# 2.4 Hourly Analysis
# -----------------------------------------------------

st.subheader("2.4 Average PM2.5 by Hour")

hourly_pm25 = (
    filtered_df.groupby("hour")["PM2.5"]
    .mean()
)

st.line_chart(
    hourly_pm25,
    use_container_width=True
)

# -----------------------------------------------------
# 2.5 Pollutant Correlation
# -----------------------------------------------------

st.subheader("2.5 Pollutant Correlation")

pollutants = [
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "WSPM"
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
# SECTION 3: PREDICTIVE ANALYTICS
# =====================================================

st.header("3. Predictive Analytics")

st.write(
    "This section evaluates the models used to predict "
    "next-hour PM2.5 concentration."
)

# -----------------------------------------------------
# 3.1 Model Evaluation Results
# -----------------------------------------------------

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

st.subheader("3.1 Model Performance Comparison")

st.dataframe(
    model_results.style.format({
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2": "{:.4f}"
    }),
    use_container_width=True
)

# -----------------------------------------------------
# 3.2 MAE Comparison
# -----------------------------------------------------

st.subheader("3.2 Mean Absolute Error (MAE)")

mae_chart = model_results.set_index("Model")[["MAE"]]

st.bar_chart(
    mae_chart,
    use_container_width=True
)

# -----------------------------------------------------
# 3.3 RMSE Comparison
# -----------------------------------------------------

st.subheader("3.3 Root Mean Squared Error (RMSE)")

rmse_chart = model_results.set_index("Model")[["RMSE"]]

st.bar_chart(
    rmse_chart,
    use_container_width=True
)

# -----------------------------------------------------
# 3.4 R2 Comparison
# -----------------------------------------------------

st.subheader("3.4 R-squared Comparison")

r2_chart = model_results.set_index("Model")[["R2"]]

st.bar_chart(
    r2_chart,
    use_container_width=True
)

# -----------------------------------------------------
# 3.5 Best Model Interpretation
# -----------------------------------------------------

st.subheader("3.5 Model Interpretation")

st.info(
    """
    The Persistence Baseline achieved the best performance
    among the evaluated models.

    It recorded an MAE of 10.5743, RMSE of 19.7010,
    and R² of 0.9454.

    The Decision Tree model achieved an MAE of 11.2109
    and R² of 0.9413. Therefore, it did not outperform
    the Persistence Baseline on the test dataset.
    """
)

# -----------------------------------------------------
# 3.6 Actual vs Predicted
# -----------------------------------------------------

st.subheader("3.6 Actual vs Predicted PM2.5")

try:

    prediction_df = pd.read_csv(
        "data/prediction_results.csv"
    )

    st.write("Available prediction columns:")
    st.write(prediction_df.columns.tolist())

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

        comparison_df = comparison_df.reset_index(
            drop=True
        )

        st.line_chart(
            comparison_df,
            use_container_width=True
        )

    else:
        st.warning(
            "The actual and predicted column names "
            "could not be identified automatically. "
            "Please check your prediction CSV."
        )

except FileNotFoundError:

    st.warning(
        "prediction_results.csv was not found. "
        "Upload it into the data folder to display "
        "the actual-versus-predicted chart."
    )

except Exception as e:

    st.error("Unable to display prediction results.")
    st.code(str(e))


st.divider()


# =====================================================
# SECTION 4: DATA STORY
# =====================================================

st.header("4. Data Story")

st.markdown(
    """
    The analysis of Beijing's Aotizhongxin air quality
    indicates that PM2.5 concentration varies across
    seasons and time periods. The overall mean PM2.5
    concentration was **82.20 µg/m³**, while the median
    was **58 µg/m³**.

    Winter recorded the highest seasonal average at
    **94.72 µg/m³**, followed by autumn at 86.22 µg/m³.
    At different times of the day, night recorded the
    highest average PM2.5 concentration at 90.08 µg/m³.

    PM2.5 also showed a strong positive relationship
    with PM10, with a correlation of **0.874**.

    For predictive modelling, the Persistence Baseline
    achieved the lowest MAE of 10.5743 and the highest
    R² of 0.9454 among the evaluated models. The
    Decision Tree achieved slightly weaker results.

    Overall, the findings demonstrate the importance
    of monitoring seasonal and hourly air-quality
    variations and using suitable predictive methods
    to support air-quality assessment.
    """
)

st.divider()


# =====================================================
# SECTION 5: DATASET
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
