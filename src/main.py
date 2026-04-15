import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# ======================
# CONFIG
# ======================
RAW_PATH = "data/raw/"
PROCESSED_PATH = "data/processed/"
VISUAL_PATH = "visualization/"

os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(VISUAL_PATH, exist_ok=True)


# ======================
# PHASE 1: INGESTION + CLEANING
# ======================
def phase1_data_validation():
    print("Phase 1 Started: Data Validation")

    files = os.listdir(RAW_PATH)
    df_list = []

    for file in files:
        if ".csv" in file:
            df = pd.read_csv(RAW_PATH + file)
            df['source'] = file
            df_list.append(df)

    final_df = pd.concat(df_list)

    # Schema check
    Expected_schema = {
        "date": "datetime64[ns]",
        "sku": "object",
        "store": "object",
        "sales": "float64",
        "market": "object"
    }

    errors = []

    for col, dtype in Expected_schema.items():
        if col not in final_df.columns:
            errors.append(f"The missing col is {col}")
        else:
            if str(final_df[col].dtype) != dtype:
                errors.append(f"Wrong data type for {col} : {final_df[col].dtype}")

    print(errors if errors else "Schema is Correct")

    # Convert date
    final_df['date'] = pd.to_datetime(final_df['date'])

    # Missing flag
    final_df['missing_critical'] = final_df[['sales', 'store', 'sku', 'date']].isna().any(axis=1).astype(int)

    # Duplicate flag
    final_df['duplicated_values'] = final_df.duplicated(
        subset=['store', 'sku', 'date'], keep=False
    ).astype(int)

    # Summary
    phase1_summary = {
        "total_rows": len(final_df),
        "total_missing": final_df['missing_critical'].sum(),
        "total_duplicates": final_df['duplicated_values'].sum()
    }

    print("Phase 1 Summary:", phase1_summary)

    # Visualization (Phase 1)
    summary_df = pd.DataFrame(
        list(phase1_summary.items()),
        columns=['metric', 'value']
    )

    plt.figure(figsize=(8, 5))
    plt.bar(summary_df["metric"], summary_df["value"])
    plt.xlabel("Metrics", fontsize=11)
    plt.ylabel("Values", fontsize=11)
    plt.title("Phase 1 Data Validation Summary", fontsize=13)
    plt.xticks(rotation=30)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "data_summary.png"), dpi=300, bbox_inches='tight')

    # Cleaning
    critical_col = ['date', 'sku', 'store']
    final_df = final_df.dropna(subset=critical_col)

    final_df['sales'] = final_df['sales'].fillna(0)
    final_df = final_df.drop_duplicates(subset=critical_col, keep='first')

    # Save
    output_path = os.path.join(PROCESSED_PATH, "data_summ.csv")
    final_df.to_csv(output_path, index=False)

    print(f"Phase 1 Saved → {output_path}")
    return output_path


# ======================
# PHASE 2: ANOMALY DETECTION
# ======================
def phase2_anomaly_detection(input_path):
    print("\nPhase 2 Started: Anomaly Detection")

    df = pd.read_csv(input_path)

    df = df.sort_values(['sku', 'store', 'date'])

    # Rolling stats
    df['rolling_mean'] = df.groupby(['sku', 'store', 'date'])['sales'] \
        .transform(lambda x: x.rolling(7, min_periods=1).mean())

    df['rolling_std'] = df.groupby(['sku', 'store', 'date'])['sales'] \
        .transform(lambda x: x.rolling(7, min_periods=1).std())

    df['rolling_std'] = df['rolling_std'].replace(0, 1)

    # Time anomaly
    df['rolling_z'] = (df['sales'] - df['rolling_mean']) / df['rolling_std']
    df['time_anomaly'] = (df['rolling_z'].abs() > 2).astype(int)

    # Z-score anomaly
    df['mean_sale'] = df.groupby(['sku', 'store'])['sales'].transform('mean')
    df['std_sale'] = df.groupby(['sku', 'store'])['sales'].transform('std')
    df['std_sale'] = df['std_sale'].replace(0, 1)

    df['z_score'] = (df['sales'] - df['mean_sale']) / df['std_sale']

    df['spike_flag'] = (df['z_score'] > 2).astype(int)
    df['drop_flag'] = (df['z_score'] < -2).astype(int)

    # ML anomaly
    feature = df[['sales']]
    model = IsolationForest(contamination=0.02, random_state=42)
    df['ml_anomaly'] = model.fit_predict(feature)
    df['ml_anomaly'] = df['ml_anomaly'].map({1: 0, -1: 1})

    # Final anomaly
    df['final_anomaly'] = (
        (df['spike_flag'] == 1) |
        (df['drop_flag'] == 1) |
        (df['time_anomaly'] == 1) |
        (df['ml_anomaly'] == 1)
    ).astype(int)

    anomaly_summary = {
        "total_rows": len(df),
        "ml_anomaly": df['ml_anomaly'].sum(),
        "time_anomaly": df['time_anomaly'].sum(),
        "total_anomaly": df['final_anomaly'].sum()
    }

    print("Phase 2 Summary:", anomaly_summary)

    # Visualization (Anomaly Breakdown)
    labels = list(anomaly_summary.keys())
    values = list(anomaly_summary.values())

    plt.figure(figsize=(7, 4))
    plt.bar(labels, values)

    plt.title("Anomaly Detection Breakdown (ML vs Time vs Final)")
    plt.xlabel("Anomaly Type")
    plt.ylabel("Count")

    for i, v in enumerate(values):
        plt.text(i, v, str(v), ha='center')

    plt.xticks(rotation=20)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "anomaly_summary.png"), dpi=300, bbox_inches='tight')

    # Save
    output_path = os.path.join(PROCESSED_PATH, "anomaly_summ.csv")
    df.to_csv(output_path, index=False)

    print(f"Phase 2 Saved → {output_path}")
    return output_path


# ======================
# PHASE 3: IMPACT + RCA
# ======================
def phase3_rca(input_path):
    print("\nPhase 3 Started: Impact Analysis & RCA")

    df = pd.read_csv(input_path)
    anom_df = df[df['final_anomaly'] == True]

    # Anomaly trend over time
    time_anomaly_dist = anom_df.groupby('date')['final_anomaly'].sum()

    plt.figure(figsize=(8, 4))
    time_anomaly_dist.plot()
    plt.title("Anomaly Occurrence Over Time")
    plt.xlabel("Date")
    plt.ylabel("Number of Anomalies")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "anomaly_trend.png"), dpi=300, bbox_inches='tight')

    # Revenue trend
    total_sales = df.groupby('date')['sales'].sum()
    anomaly_sales = anom_df.groupby('date')['sales'].sum()

    plt.figure(figsize=(8, 4))
    total_sales.plot(label='Total Sales')
    anomaly_sales.plot(label='Anomaly Sales')
    plt.title("Revenue Trend: Normal vs Anomaly Impact")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "revenue_trend.png"), dpi=300, bbox_inches='tight')

    # Impact by dimension
    sku_impact = anom_df.groupby('sku')['sales'].sum().sort_values().head(3)
    store_impact = anom_df.groupby('store')['sales'].sum().sort_values().head(3)
    market_impact = anom_df.groupby('market')['sales'].sum().sort_values().head(3)

    print("Top Sku Impact:\n", sku_impact)
    print("\nTop Store Impact:\n", store_impact)
    print("\nTop Market Impact:", market_impact)

    # Impact dashboard (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].barh(sku_impact.index, sku_impact.values)
    axes[0].set_title("Top Revenue Loss - SKU")
    axes[0].set_xlabel("Sales")
    for i, v in enumerate(sku_impact.values):
        axes[0].text(v, i, f"{v:,.0f}", va='center')

    axes[1].barh(store_impact.index, store_impact.values)
    axes[1].set_title("Top Revenue Loss - Store")
    axes[1].set_xlabel("Sales")
    for i, v in enumerate(store_impact.values):
        axes[1].text(v, i, f"{v:,.0f}", va='center')

    axes[2].barh(market_impact.index, market_impact.values)
    axes[2].set_title("Top Revenue Loss - Market")
    axes[2].set_xlabel("Sales")
    for i, v in enumerate(market_impact.values):
        axes[2].text(v, i, f"{v:,.0f}", va='center')

    fig.suptitle("Top Revenue Loss Contributors Across Dimensions", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "impact_dashboard.png"), dpi=300, bbox_inches='tight')

    # RCA
    def business_rca(row):
        if row['spike_flag'] == 1:
            return "Possible Promotion or Pricing Change"
        elif row['drop_flag'] == 1:
            return "Possible Stockout or Demand Drop"
        elif row['time_anomaly'] == 1:
            return "Sudden Trend Shift"
        elif row['ml_anomaly'] == 1:
            return "Unusual Pattern Detected"
        else:
            return "Normal"

    anom_df.loc[:, 'business_reason'] = anom_df.apply(business_rca, axis=1)

    rca_summary = anom_df['business_reason'].value_counts()
    print("\nRCA Summary:\n", rca_summary)

    # Root cause impact chart
    impact_summary = anom_df.groupby('business_reason')['sales'].sum().sort_values()

    plt.figure(figsize=(6, 4))
    plt.barh(impact_summary.index, impact_summary.values)
    plt.title("Revenue Impact by Root Cause")
    plt.xlabel("Total Revenue Impact")
    plt.ylabel("Business Reason")
    for i, v in enumerate(impact_summary.values):
        plt.text(v, i, f"{v:,.0f}", va='center')
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUAL_PATH, "root_cause_impact.png"), dpi=300, bbox_inches='tight')

    # Save
    output_path = os.path.join(PROCESSED_PATH, "anomaly_reason.csv")
    anom_df.to_csv(output_path, index=False)

    print(f"Phase 3 Saved → {output_path}")


# ======================
# MAIN PIPELINE
# ======================
def run_pipeline():
    phase1_output = phase1_data_validation()
    phase2_output = phase2_anomaly_detection(phase1_output)
    phase3_rca(phase2_output)


# ======================
# EXECUTE
# ======================
if __name__ == "__main__":
    run_pipeline()