import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
import plotly.express as px

st.set_page_config(
    page_title="Smart Manufacturing Dashboard",
    page_icon="🏭",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Class label mapping
# ---------------------------------------------------------------------------
# model.classes_ == [0 1 2]. Mapping confirmed against the test-set class
# sizes (High ~2.9%, Low ~77.8%, Medium ~19.2%) — matches LabelEncoder order.
#   0 -> High, 1 -> Low, 2 -> Medium
STATUS_MAP = {0: "High", 1: "Low", 2: "Medium"}
STATUS_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def to_label(prediction):
    """Canonical label ('High'/'Medium'/'Low'), falling back to the raw value."""
    return STATUS_MAP.get(prediction, str(prediction))


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("./models/final_model.pkl")


@st.cache_resource
def load_features():
    return joblib.load("./models/feature_columns.pkl")


@st.cache_data
def load_importance():
    return pd.read_csv("./models/feature_importance.csv")


@st.cache_data
def load_data():
    return pd.read_csv("./data/Thales_Group_Manufacturing.csv")


model = load_model()
feature_columns = load_features()
importance_df = load_importance()
df = load_data()


# ---------------------------------------------------------------------------
# Feature engineering / preprocessing (cached so it runs once per dataset)
# ---------------------------------------------------------------------------
def assign_shift(hour):
    if 6 <= hour < 14:
        return "Morning"
    elif 14 <= hour < 22:
        return "Afternoon"
    else:
        return "Night"


@st.cache_data
def preprocess(df, feature_columns):
    df = df.copy()

    # Datetime features
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Timestamp"],
        format="%d-%m-%Y %H:%M:%S",
    )
    df["Hour"] = df["Datetime"].dt.hour
    df["Day"] = df["Datetime"].dt.day
    df["Month"] = df["Datetime"].dt.month
    df["Weekday"] = df["Datetime"].dt.weekday
    df["Shift"] = df["Hour"].apply(assign_shift)

    # Engineered features
    df["Temp_Stability"] = (
        df["Temperature_C"].rolling(10, min_periods=1).std().fillna(0)
    )
    df["Vibration_Stability"] = (
        df["Vibration_Hz"].rolling(10, min_periods=1).std().fillna(0)
    )
    df["Energy_Efficiency_Ratio"] = (
        df["Production_Speed_units_per_hr"] / (df["Power_Consumption_kW"] + 1e-6)
    )
    df["Error_Output_Ratio"] = (
        df["Error_Rate_%"] / (df["Production_Speed_units_per_hr"] + 1)
    )

    # Match training preprocessing (clip extreme ratios identically to train)
    df["Energy_Efficiency_Ratio"] = df["Energy_Efficiency_Ratio"].clip(-50, 50)
    df["Error_Output_Ratio"] = df["Error_Output_Ratio"].clip(-20, 20)

    # Network reliability
    df["Latency_Norm"] = MinMaxScaler().fit_transform(
        df[["Network_Latency_ms"]]
    ).ravel()
    df["PacketLoss_Norm"] = MinMaxScaler().fit_transform(
        df[["Packet_Loss_%"]]
    ).ravel()
    df["Network_Reliability"] = 1 - (
        0.7 * df["Latency_Norm"] + 0.3 * df["PacketLoss_Norm"]
    )

    # Composite machine health
    health_features = [
        "Temperature_C",
        "Vibration_Hz",
        "Predictive_Maintenance_Score",
        "Error_Rate_%",
    ]
    health_df = pd.DataFrame(
        MinMaxScaler().fit_transform(df[health_features]),
        columns=health_features,
        index=df.index,
    )
    df["Machine_Health_Score"] = 1 - (
        0.30 * health_df["Temperature_C"]
        + 0.30 * health_df["Vibration_Hz"]
        + 0.20 * health_df["Error_Rate_%"]
        + 0.20 * health_df["Predictive_Maintenance_Score"]
    )

    # Drop raw fields, encode categoricals
    df.drop(columns=["Date", "Timestamp", "Datetime"], inplace=True)
    df = pd.get_dummies(
        df,
        columns=["Operation_Mode", "Shift"],
        drop_first=True,
    )

    # Align to the exact training feature set
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    return df


processed_df = preprocess(df, feature_columns)


# ---------------------------------------------------------------------------
# Manual / live single-reading inference
# ---------------------------------------------------------------------------
@st.cache_data
def get_norm_stats(df):
    """Dataset min/max used to normalise engineered features for a single row."""
    cols = [
        "Network_Latency_ms", "Packet_Loss_%",
        "Temperature_C", "Vibration_Hz",
        "Predictive_Maintenance_Score", "Error_Rate_%",
    ]
    return {c: (float(df[c].min()), float(df[c].max())) for c in cols}


norm_stats = get_norm_stats(df)


def _minmax(x, lo, hi):
    if hi == lo:
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def build_feature_row(raw, hour, op_mode, feature_columns, stats):
    """Turn raw operator inputs into one model-ready feature row.

    Engineered features are reconstructed exactly as in `preprocess`, except
    the rolling-window stability features (which need a history of readings)
    default to 0 for a single live reading.
    """
    speed = raw["Production_Speed_units_per_hr"]
    power = raw["Power_Consumption_kW"]
    err = raw["Error_Rate_%"]

    energy_ratio = float(np.clip(speed / (power + 1e-6), -50, 50))
    error_ratio = float(np.clip(err / (speed + 1), -20, 20))

    lat_n = _minmax(raw["Network_Latency_ms"], *stats["Network_Latency_ms"])
    pkt_n = _minmax(raw["Packet_Loss_%"], *stats["Packet_Loss_%"])
    network_reliability = 1 - (0.7 * lat_n + 0.3 * pkt_n)

    temp_n = _minmax(raw["Temperature_C"], *stats["Temperature_C"])
    vib_n = _minmax(raw["Vibration_Hz"], *stats["Vibration_Hz"])
    pm_n = _minmax(raw["Predictive_Maintenance_Score"], *stats["Predictive_Maintenance_Score"])
    err_n = _minmax(err, *stats["Error_Rate_%"])
    machine_health = 1 - (0.30 * temp_n + 0.30 * vib_n + 0.20 * err_n + 0.20 * pm_n)

    now = pd.Timestamp.now()
    values = {
        **raw,
        "Machine_ID": 1,            # low-importance feature; fixed for a what-if reading
        "Latency_Norm": lat_n,
        "PacketLoss_Norm": pkt_n,
        "Network_Reliability": network_reliability,
        "Energy_Efficiency_Ratio": energy_ratio,
        "Error_Output_Ratio": error_ratio,
        "Machine_Health_Score": machine_health,
        "Temp_Stability": 0.0,      # single reading -> no rolling history
        "Vibration_Stability": 0.0,
        "Hour": hour,
        "Day": now.day,
        "Month": now.month,
        "Weekday": now.weekday(),
    }

    # Start from zeros so every dummy / unseen column is covered.
    row = {col: 0 for col in feature_columns}
    for k, v in values.items():
        if k in row:
            row[k] = v
    # One-hot dummies (drop_first -> baseline category correctly stays all-zero).
    for dummy in (f"Operation_Mode_{op_mode}", f"Shift_{assign_shift(hour)}"):
        if dummy in row:
            row[dummy] = 1

    return pd.DataFrame([row])[feature_columns]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏭 Smart Manufacturing Efficiency Dashboard")
st.caption("Industry 4.0 | Industrial IoT | AI-Powered Operations")
st.markdown("---")


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.header("🏭 Factory Controls")

selected_machine = st.sidebar.number_input(
    "Machine ID",
    min_value=int(df["Machine_ID"].min()),
    max_value=int(df["Machine_ID"].max()),
    value=int(df["Machine_ID"].min()),
    step=1,
)

# Streamlit reruns on any widget change, so the analysis updates live;
# the button simply forces an explicit refresh.
analyze = st.sidebar.button("🔍 Analyze Machine")


# ---------------------------------------------------------------------------
# Prediction (computed BEFORE anything is rendered)
# ---------------------------------------------------------------------------
machine_rows = df["Machine_ID"] == selected_machine
machine_data = processed_df[machine_rows]

if machine_data.empty:
    st.warning(f"No records found for Machine {selected_machine}.")
    st.stop()

latest = machine_data.tail(1)
prediction = model.predict(latest)[0]
confidence = np.max(model.predict_proba(latest))

prediction_label = to_label(prediction)
actual_label = str(df.loc[latest.index[0], "Efficiency_Status"])


# ---------------------------------------------------------------------------
# Per-machine view shared by the trend tabs: raw readings + Datetime +
# the engineered features that live in processed_df, aligned by row index.
# ---------------------------------------------------------------------------
machine_raw = df[df["Machine_ID"] == selected_machine].copy()
machine_raw["Datetime"] = pd.to_datetime(
    machine_raw["Date"] + " " + machine_raw["Timestamp"],
    format="%d-%m-%Y %H:%M:%S",
)
machine_raw[["Network_Reliability", "Machine_Health_Score"]] = processed_df.loc[
    machine_raw.index, ["Network_Reliability", "Machine_Health_Score"]
]
machine_raw = machine_raw.sort_values("Datetime")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Executive Overview",
    "⚙ Machine Performance",
    "🤖 Explainable AI",
    "📡 Operational Monitoring",
    "🧪 Live Prediction",
])

# --- Tab 1: Executive Overview -------------------------------------------
with tab1:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        icon = STATUS_ICON.get(prediction_label, "")
        st.metric("Efficiency Status", f"{icon} {prediction_label}".strip())

    with col2:
        st.metric("Confidence", f"{confidence:.2%}")

    with col3:
        st.metric(
            "Machine Health",
            f"{latest['Machine_Health_Score'].iloc[0]:.3f}",
        )

    with col4:
        st.metric(
            "Network Reliability",
            f"{latest['Network_Reliability'].iloc[0]:.3f}",
        )

    # This is recorded historical data, so the true label is known — show it
    # alongside the prediction to make the browse view an honest verification.
    matches = prediction_label == actual_label
    st.caption(
        f"Recorded label for this reading: **{actual_label}**  ·  "
        + ("✅ model agrees" if matches else "⚠️ model differs")
    )

    st.markdown("### 🤖 AI Assessment")

    if prediction_label == "High":
        st.success(
            f"""Machine {selected_machine} is operating at HIGH efficiency.

✓ Strong production performance
✓ Stable machine behaviour
✓ Reliable network conditions

No intervention required."""
        )
    elif prediction_label == "Medium":
        st.warning(
            f"""Machine {selected_machine} is operating at MEDIUM efficiency.

Potential efficiency degradation detected.
Monitor production throughput and error trends."""
        )
    elif prediction_label == "Low":
        st.error(
            f"""Machine {selected_machine} is operating at LOW efficiency.

Recommended Actions:
• Review Error Rate
• Inspect Machine Health
• Check Network Reliability
• Schedule maintenance review"""
        )
    else:
        # STATUS_MAP not filled yet — show raw prediction so the app still runs.
        st.info(
            f"Machine {selected_machine} predicted as '{prediction_label}' "
            f"with {confidence:.2%} confidence. "
            "Fill STATUS_MAP (using model.classes_) to enable the labeled assessment."
        )


# --- Tab 2: Machine Performance ------------------------------------------
with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Temperature_C",
                    title="Temperature Trend"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Vibration_Hz",
                    title="Vibration Trend"),
            use_container_width=True,
        )

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Production_Speed_units_per_hr",
                    title="Production Speed"),
            use_container_width=True,
        )
    with col4:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Error_Rate_%",
                    title="Error Rate"),
            use_container_width=True,
        )


# --- Tab 3: Explainable AI -----------------------------------------------
# One-line business takeaway per feature. Falls back to a generic note.
DRIVER_INSIGHTS = {
    "Error_Rate_%": "The strongest signal of efficiency loss — prioritise quality-control and calibration checks.",
    "Production_Speed_units_per_hr": "Throughput separates efficiency tiers — investigate bottlenecks when speed drops.",
    "Error_Output_Ratio": "Errors relative to output flag wasteful production — a rising ratio warrants a process review.",
    "Energy_Efficiency_Ratio": "Output per unit energy — low values point to energy-inefficient operation.",
    "Machine_Health_Score": "Composite health indicator — declining scores precede mechanical issues.",
    "Power_Consumption_kW": "Abnormal power draw can indicate strain or inefficiency.",
    "Network_Reliability": "Weak 6G connectivity correlates with degraded operational reporting.",
}


with tab3:
    st.markdown("### 🤖 Explainable AI — What Drives Efficiency")
    st.caption("Global feature importance from the Random Forest model.")

    # Normalise the CSV regardless of exact header names
    imp = importance_df.copy()
    imp.columns = [str(c).strip() for c in imp.columns]
    feat_col = next(
        (c for c in imp.columns if c.lower() in ("feature", "features", "name")),
        imp.columns[0],
    )
    val_col = next(
        (c for c in imp.columns
         if c.lower() in ("importance", "importances", "value", "score", "gini")),
        imp.columns[1],
    )
    imp = imp[[feat_col, val_col]].copy()
    imp[val_col] = pd.to_numeric(imp[val_col], errors="coerce")
    imp = imp.dropna().sort_values(val_col, ascending=False).reset_index(drop=True)

    top_n = st.slider("Number of top features to show", 5, min(20, len(imp)), 10)
    top = imp.head(top_n)

    fig = px.bar(
        top.sort_values(val_col, ascending=True),
        x=val_col,
        y=feat_col,
        orientation="h",
        title=f"Top {top_n} Feature Importances",
        text=top.sort_values(val_col, ascending=True)[val_col].map(lambda v: f"{v:.3f}"),
    )
    fig.update_layout(yaxis_title="", xaxis_title="Importance", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # ----- Top Feature Drivers panel -----
    st.markdown("#### 🔑 Top Feature Drivers")
    total = imp[val_col].sum()
    drivers = imp.head(3)
    share_top3 = drivers[val_col].sum() / total if total else 0
    st.caption(
        f"The top 3 features account for **{share_top3:.0%}** of the model's "
        "decision weight."
    )

    cols = st.columns(len(drivers))
    for col, (_, row) in zip(cols, drivers.iterrows()):
        share = row[val_col] / total if total else 0
        col.metric(row[feat_col], f"{share:.1%}", help="Share of total importance")

    for _, row in drivers.iterrows():
        insight = DRIVER_INSIGHTS.get(
            row[feat_col],
            "A meaningful contributor to the efficiency prediction.",
        )
        st.markdown(f"**{row[feat_col]}** — {insight}")


# --- Tab 4: Operational Monitoring ---------------------------------------
# Alert thresholds, set to the actual sensor ranges in this dataset
# (Temperature 30-90 °C, Vibration 0.1-5 Hz, Latency 1-50 ms, Packet Loss 0-5%).
# Edit these freely.
ALERT_THRESHOLDS = {
    "Temperature_C": ("High temperature detected (> 80 °C).", 80.0),
    "Vibration_Hz": ("Excessive vibration detected (> 4.0 Hz).", 4.0),
    "Network_Latency_ms": ("Network latency exceeds threshold (> 40 ms).", 40.0),
    "Packet_Loss_%": ("Packet loss exceeds acceptable limit (> 4.0%).", 4.0),
}


with tab4:
    st.subheader("📡 Operational Monitoring")

    latest_raw = machine_raw.iloc[-1]

    # ----- Live monitoring metrics -----
    st.markdown("### 📊 Live Monitoring Metrics")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Temperature (°C)", round(float(latest_raw["Temperature_C"]), 2))
    with m2:
        st.metric("Vibration (Hz)", round(float(latest_raw["Vibration_Hz"]), 2))
    with m3:
        st.metric("Latency (ms)", round(float(latest_raw["Network_Latency_ms"]), 2))
    with m4:
        st.metric("Packet Loss (%)", round(float(latest_raw["Packet_Loss_%"]), 2))

    # ----- System alerts -----
    st.markdown("### 🚨 System Alerts")
    alerts = [
        msg for col, (msg, limit) in ALERT_THRESHOLDS.items()
        if float(latest_raw[col]) > limit
    ]
    if alerts:
        for alert in alerts:
            st.error(alert)
    else:
        st.success("No operational alerts detected.")

    # ----- Network analytics -----
    st.markdown("### 🌐 Network Analytics")
    col1, col2 = st.columns(2)
    with col1:
        try:
            fig = px.scatter(
                machine_raw, x="Network_Latency_ms", y="Packet_Loss_%",
                title="Network Latency vs Packet Loss", trendline="ols",
            )
        except Exception:
            # trendline="ols" needs statsmodels; fall back gracefully if absent
            fig = px.scatter(
                machine_raw, x="Network_Latency_ms", y="Packet_Loss_%",
                title="Network Latency vs Packet Loss",
            )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Network_Reliability",
                    title="Network Reliability Trend"),
            use_container_width=True,
        )

    # ----- Sensor analytics -----
    st.markdown("### 🌡 Sensor Analytics")
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            px.scatter(machine_raw, x="Temperature_C", y="Vibration_Hz",
                       title="Temperature vs Vibration", opacity=0.7),
            use_container_width=True,
        )
    with col4:
        st.plotly_chart(
            px.line(machine_raw, x="Datetime", y="Machine_Health_Score",
                    title="Machine Health Trend"),
            use_container_width=True,
        )


# --- Tab 5: Live Prediction (what-if) ------------------------------------
with tab5:
    st.markdown("### 🧪 Live Prediction")
    st.caption(
        "Enter current readings to classify a new, unlabelled operating condition. "
        "Unlike the Machine ID view (which replays recorded data), this is genuine "
        "inference on input the model has never seen."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        in_temp = st.slider("Temperature (°C)", 30.0, 90.0, 60.0, 0.5)
        in_vib = st.slider("Vibration (Hz)", 0.1, 5.0, 2.5, 0.1)
        in_power = st.slider("Power Consumption (kW)", 1.5, 10.0, 5.8, 0.1)
    with c2:
        in_speed = st.slider("Production Speed (units/hr)", 50.0, 500.0, 275.0, 1.0)
        in_error = st.slider("Error Rate (%)", 0.0, 15.0, 7.5, 0.1)
        in_defect = st.slider("Defect Rate (%)", 0.0, 10.0, 5.0, 0.1)
    with c3:
        in_latency = st.slider("Network Latency (ms)", 1.0, 50.0, 25.0, 0.5)
        in_packet = st.slider("Packet Loss (%)", 0.0, 5.0, 2.5, 0.1)
        in_pmaint = st.slider("Predictive Maintenance Score", 0.0, 1.0, 0.5, 0.01)

    c4, c5 = st.columns(2)
    with c4:
        in_mode = st.selectbox("Operation Mode", ["Active", "Idle", "Maintenance"])
    with c5:
        in_hour = st.slider("Hour of Day", 0, 23, 12)

    raw_inputs = {
        "Temperature_C": in_temp,
        "Vibration_Hz": in_vib,
        "Power_Consumption_kW": in_power,
        "Network_Latency_ms": in_latency,
        "Packet_Loss_%": in_packet,
        "Quality_Control_Defect_Rate_%": in_defect,
        "Production_Speed_units_per_hr": in_speed,
        "Predictive_Maintenance_Score": in_pmaint,
        "Error_Rate_%": in_error,
    }

    X_live = build_feature_row(
        raw_inputs, in_hour, in_mode, feature_columns, norm_stats
    )
    live_pred = model.predict(X_live)[0]
    live_proba = model.predict_proba(X_live)[0]
    live_label = to_label(live_pred)
    live_conf = float(np.max(live_proba))

    st.markdown("---")
    r1, r2 = st.columns([1, 2])
    with r1:
        icon = STATUS_ICON.get(live_label, "")
        st.metric("Predicted Efficiency", f"{icon} {live_label}".strip())
        st.metric("Confidence", f"{live_conf:.2%}")
    with r2:
        proba_df = pd.DataFrame({
            "Efficiency": [to_label(c) for c in model.classes_],
            "Probability": live_proba,
        }).sort_values("Probability", ascending=True)
        fig = px.bar(
            proba_df, x="Probability", y="Efficiency", orientation="h",
            title="Class Probabilities", range_x=[0, 1],
            text=proba_df["Probability"].map(lambda v: f"{v:.1%}"),
        )
        fig.update_layout(yaxis_title="", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    if live_label == "High":
        st.success("These conditions classify as HIGH efficiency — no intervention required.")
    elif live_label == "Medium":
        st.warning("These conditions classify as MEDIUM efficiency — monitor error and throughput trends.")
    elif live_label == "Low":
        st.error("These conditions classify as LOW efficiency — review error rate, machine health, and network reliability.")