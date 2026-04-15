import streamlit as st
import pandas as pd
import os
import shutil
from src.main import run_pipeline

# ======================
# CONFIG PATHS
# ======================
RAW_PATH = "data/raw/"
PROCESSED_PATH = "data/processed/"
VISUAL_PATH = "visualization/"

REQUIRED_COLUMNS = ["date", "sku", "store", "sales", "market"]

os.makedirs(RAW_PATH, exist_ok=True)
os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(VISUAL_PATH, exist_ok=True)

# ======================
# UI CONFIG
# ======================
st.set_page_config(page_title="FMCG Sales Integrity Monitor", layout="wide")

st.title("FMCG Sales Integrity Monitor")

# ======================
# SIDEBAR
# ======================
st.sidebar.header("Required Schema")
st.sidebar.write("The uploaded files must contain the following columns:")

for col in REQUIRED_COLUMNS:
    st.sidebar.write(f"- {col}")

# ======================
# FILE UPLOAD
# ======================
st.header("Upload CSV Files")

uploaded_files = st.file_uploader(
    "Upload one or more CSV files",
    type=["csv"],
    accept_multiple_files=True
)

validation_passed = False

if uploaded_files:
    st.subheader("Schema Validation")

    all_columns = set()

    # Clear previous raw data
    shutil.rmtree(RAW_PATH, ignore_errors=True)
    os.makedirs(RAW_PATH, exist_ok=True)

    for file in uploaded_files:
        df = pd.read_csv(file)
        all_columns.update(df.columns)

        # Save to raw folder
        file_path = os.path.join(RAW_PATH, file.name)
        df.to_csv(file_path, index=False)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in all_columns]

    if missing_cols:
        st.error("Missing Columns Detected:")
        for col in missing_cols:
            st.write(f"- {col}")
    else:
        st.success("All required columns are present.")
        validation_passed = True

# ======================
# RUN PIPELINE
# ======================
if validation_passed:
    if st.button("Run Pipeline"):
        with st.spinner("Running pipeline..."):

            # Clean previous outputs
            shutil.rmtree(PROCESSED_PATH, ignore_errors=True)
            shutil.rmtree(VISUAL_PATH, ignore_errors=True)

            os.makedirs(PROCESSED_PATH, exist_ok=True)
            os.makedirs(VISUAL_PATH, exist_ok=True)

            run_pipeline()

        st.success("Pipeline executed successfully")

        # ======================
        # PHASE 1 SUMMARY
        # ======================
        phase1_path = os.path.join(PROCESSED_PATH, "data_summ.csv")

        if os.path.exists(phase1_path):
            df_phase1 = pd.read_csv(phase1_path)

            st.header("Phase 1 — Data Validation Summary")

            p1_col1, p1_col2, p1_col3 = st.columns(3)
            p1_col1.metric("Total Rows (after cleaning)", len(df_phase1))
            p1_col2.metric("Missing Critical Rows", int(df_phase1['missing_critical'].sum()))
            p1_col3.metric("Duplicate Rows", int(df_phase1['duplicated_values'].sum()))

            img_data_summary = os.path.join(VISUAL_PATH, "data_summary.png")
            if os.path.exists(img_data_summary):
                st.image(img_data_summary, caption="Data Validation Summary", use_container_width=True)

        # ======================
        # PHASE 2 SUMMARY
        # ======================
        phase2_path = os.path.join(PROCESSED_PATH, "anomaly_summ.csv")

        if os.path.exists(phase2_path):
            df = pd.read_csv(phase2_path)
            df['date'] = pd.to_datetime(df['date'])

            st.header("Phase 2 — Anomaly Detection Summary")

            p2_col1, p2_col2, p2_col3, p2_col4 = st.columns(4)
            p2_col1.metric("Total Rows", len(df))
            p2_col2.metric("Total Anomalies", int(df['final_anomaly'].sum()))
            p2_col3.metric("ML Anomalies", int(df['ml_anomaly'].sum()))
            p2_col4.metric("Time Anomalies", int(df['time_anomaly'].sum()))

            # Anomaly breakdown chart
            st.subheader("Anomaly Breakdown")

            anomaly_summary = {
                "ML Anomaly": int(df['ml_anomaly'].sum()),
                "Time Anomaly": int(df['time_anomaly'].sum()),
                "Total Anomaly": int(df['final_anomaly'].sum())
            }

            summary_df = pd.DataFrame(
                list(anomaly_summary.items()),
                columns=["Type", "Count"]
            )

            st.bar_chart(summary_df.set_index("Type"))

            # Saved anomaly breakdown image
            img_anomaly = os.path.join(VISUAL_PATH, "anomaly_summary.png")
            if os.path.exists(img_anomaly):
                st.image(img_anomaly, caption="Anomaly Detection Breakdown", use_container_width=True)

            # Anomaly trend
            st.subheader("Anomaly Trend Over Time")

            trend_df = df.groupby('date')['final_anomaly'].sum().reset_index()
            st.line_chart(trend_df.set_index("date"))

            img_trend = os.path.join(VISUAL_PATH, "anomaly_trend.png")
            if os.path.exists(img_trend):
                st.image(img_trend, caption="Anomaly Occurrence Over Time", use_container_width=True)

            # Revenue trend
            st.subheader("Revenue Trend")

            total_sales = df.groupby('date')['sales'].sum()
            anomaly_sales = df[df['final_anomaly'] == 1].groupby('date')['sales'].sum()

            revenue_df = pd.DataFrame({
                "Total Sales": total_sales,
                "Anomaly Sales": anomaly_sales
            }).fillna(0)

            st.line_chart(revenue_df)

            img_revenue = os.path.join(VISUAL_PATH, "revenue_trend.png")
            if os.path.exists(img_revenue):
                st.image(img_revenue, caption="Revenue Trend: Normal vs Anomaly", use_container_width=True)

        # ======================
        # PHASE 3 SUMMARY
        # ======================
        phase3_path = os.path.join(PROCESSED_PATH, "anomaly_reason.csv")

        if os.path.exists(phase3_path):
            anom_df = pd.read_csv(phase3_path)

            st.header("Phase 3 — Impact Analysis & Root Cause")

            # Impact KPIs
            p3_col1, p3_col2, p3_col3 = st.columns(3)
            p3_col1.metric("Anomalous Rows", len(anom_df))
            p3_col2.metric("Total Anomaly Sales", f"{anom_df['sales'].sum():,.0f}")
            p3_col3.metric("Unique Root Causes", anom_df['business_reason'].nunique())

            # RCA breakdown table
            st.subheader("Root Cause Breakdown")

            rca_summary = anom_df['business_reason'].value_counts().reset_index()
            rca_summary.columns = ["Root Cause", "Count"]
            st.dataframe(rca_summary, use_container_width=True)

            # Revenue impact by root cause
            st.subheader("Revenue Impact by Root Cause")

            impact_summary = (
                anom_df.groupby('business_reason')['sales']
                .sum()
                .reset_index()
                .rename(columns={"business_reason": "Root Cause", "sales": "Total Sales Impact"})
                .sort_values("Total Sales Impact", ascending=False)
            )

            st.bar_chart(impact_summary.set_index("Root Cause"))

            # Impact dashboard image (SKU / Store / Market)
            img_impact = os.path.join(VISUAL_PATH, "impact_dashboard.png")
            if os.path.exists(img_impact):
                st.image(img_impact, caption="Top Revenue Loss Contributors (SKU / Store / Market)", use_container_width=True)

            # Root cause impact image
            img_rca = os.path.join(VISUAL_PATH, "root_cause_impact.png")
            if os.path.exists(img_rca):
                st.image(img_rca, caption="Revenue Impact by Root Cause", use_container_width=True)

            # Top affected SKUs / Stores / Markets
            st.subheader("Top Impacted Dimensions")

            dim_col1, dim_col2, dim_col3 = st.columns(3)

            with dim_col1:
                st.write("Top SKUs by Anomaly Sales")
                sku_impact = (
                    anom_df.groupby('sku')['sales']
                    .sum()
                    .sort_values()
                    .head(3)
                    .reset_index()
                    .rename(columns={"sales": "Sales"})
                )
                st.dataframe(sku_impact, use_container_width=True)

            with dim_col2:
                st.write("Top Stores by Anomaly Sales")
                store_impact = (
                    anom_df.groupby('store')['sales']
                    .sum()
                    .sort_values()
                    .head(3)
                    .reset_index()
                    .rename(columns={"sales": "Sales"})
                )
                st.dataframe(store_impact, use_container_width=True)

            with dim_col3:
                st.write("Top Markets by Anomaly Sales")
                market_impact = (
                    anom_df.groupby('market')['sales']
                    .sum()
                    .sort_values()
                    .head(3)
                    .reset_index()
                    .rename(columns={"sales": "Sales"})
                )
                st.dataframe(market_impact, use_container_width=True)

        # ======================
        # DOWNLOAD OUTPUTS
        # ======================
        st.header("Download Results")

        dl_col1, dl_col2, dl_col3 = st.columns(3)

        anomaly_summ_file = os.path.join(PROCESSED_PATH, "anomaly_summ.csv")
        anomaly_reason_file = os.path.join(PROCESSED_PATH, "anomaly_reason.csv")
        data_summ_file = os.path.join(PROCESSED_PATH, "data_summ.csv")

        if os.path.exists(anomaly_summ_file):
            with open(anomaly_summ_file, "rb") as f:
                dl_col1.download_button(
                    label="Download Anomaly Results",
                    data=f,
                    file_name="anomaly_results.csv",
                    mime="text/csv"
                )

        if os.path.exists(anomaly_reason_file):
            with open(anomaly_reason_file, "rb") as f:
                dl_col2.download_button(
                    label="Download RCA Results",
                    data=f,
                    file_name="rca_results.csv",
                    mime="text/csv"
                )

        if os.path.exists(data_summ_file):
            with open(data_summ_file, "rb") as f:
                dl_col3.download_button(
                    label="Download Cleaned Data",
                    data=f,
                    file_name="cleaned_data.csv",
                    mime="text/csv"
                )