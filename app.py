import html
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
from missed_delivery import (
    STATUS_MISSED,
    STATUS_PENDING,
    STATUS_COMPLETED,
    STATUS_COMPLETED_LATE,
    build_schedule_and_actual_from_df,
    evaluate_delivery_schedule,
)
from short_volume import (
    STATUS_SHORT,
    STATUS_EXACT,
    STATUS_OVER,
    detect_short_volumes,
    summarize_short_volumes,
)
from irregular_schedule import (
    STATUS_IRREGULAR,
    STATUS_NORMAL,
    STATUS_INSUFFICIENT,
    MIN_DELIVERIES_FOR_BASELINE,
    GAP_IQR_MULTIPLIER,
    GAP_MIN_EXCESS_HOURS,
    GAP_RELATIVE_TOLERANCE,
    TIMING_IQR_MULTIPLIER,
    TIMING_MIN_DEVIATION_MINUTES,
    detect_irregular_schedules,
    summarize_irregular_schedules,
)
from anomaly_evaluation import (
    PRECISION_THRESHOLD_PCT,
    RECALL_THRESHOLD_PCT,
    OUTCOME_TP,
    OUTCOME_FP,
    OUTCOME_FN,
    OUTCOME_TN,
    run_default_synthetic_evaluation,
)
from shortage_forecast import (
    FORECAST_HORIZON_DAYS,
    MIN_HISTORY_DAYS,
    ROLLING_WINDOW_DAYS,
    TREND_WINDOW_DAYS,
    TREND_DAMPING,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_MODERATE,
    RISK_LOW,
    THRESHOLD_CRITICAL_PCT,
    THRESHOLD_HIGH_PCT,
    THRESHOLD_MODERATE_PCT,
    forecast_shortages,
    get_ineligible_localities,
    summarize_forecast,
)
from alert_engine import (
    ALERT_SLA_SECONDS,
    ALERT_TYPE_FORECAST,
    ALERT_TYPE_IRREGULAR,
    ALERT_TYPE_MISSED,
    ALERT_TYPE_SHORT_VOLUME,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    STATUS_ACKNOWLEDGED,
    STATUS_ACTION_TAKEN,
    STATUS_NEW,
    STATUS_RESOLVED,
)
from alert_integration import (
    ALERT_TYPE_LABELS,
    APP_ALERT_DB_PATH,
    AUTO_SCAN_INTERVAL_SECONDS,
    acknowledge_alert_action,
    alerts_to_dataframe,
    compute_command_centre_kpis,
    filter_alerts,
    get_alert_store,
    record_alert_action,
    resolve_alert_action,
    run_alert_scan,
    should_run_auto_scan,
)
from ui_formatters import (
    format_audit_history_df,
    format_clock_time,
    format_duration_friendly,
    format_evidence_items,
    format_friendly_alert_type,
    format_friendly_delivery_status,
    format_friendly_outcome,
    format_friendly_remarks,
    format_friendly_severity,
    format_friendly_status,
    format_ist_datetime,
    format_liters,
    format_local_datetime,
    format_readable_date,
)
from auth_rbac import get_allowed_pages
from i18n_r5 import t, translate_nav_label
from r1_ui import render_r1_delivery_logging_page
from r3_ui import render_r3_fair_allocation_page
from r4_ui import (
    get_rate_limiter,
    get_security_store,
    render_auth_page,
    render_r4_security_page,
    render_sidebar_auth,
)
from r5_ui import (
    inject_accessible_mobile_css,
    render_language_selector,
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(page_title="JalTrace AI", page_icon="💧", layout="wide")
inject_accessible_mobile_css()
lang = render_language_selector()
st.title(t("app_title", lang))
st.caption(t("app_subtitle", lang))

# --------------------------------------------------
# 1B. R4 AUTHENTICATION & ROLE-BASED ACCESS GATE
# --------------------------------------------------
security_store = get_security_store()
rate_limiter = get_rate_limiter()
current_user = render_sidebar_auth(security_store, rate_limiter)
if current_user is None:
    render_auth_page(security_store, rate_limiter, lang)
    st.stop()

# --------------------------------------------------
# 2. GENERATE SIMULATED DATA
# --------------------------------------------------
@st.cache_data
def generate_data():
    np.random.seed(42)
    localities = [
        "Green Park", "Lake View", "Hill Top", "Old Town", "East Colony",
        "West Colony", "River Side", "Sunrise Nagar", "Market Area", "Central Ward"
    ]
    rows = []
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30)
    for date in dates:
        for locality in localities:
            planned = np.random.randint(8000, 15000)
            delivered = planned * np.random.uniform(0.88, 1.05)
            delay = np.random.randint(0, 90)
            if locality in ["Hill Top", "Old Town", "East Colony"] and np.random.random() < 0.30:
                delivered = planned * np.random.uniform(0.40, 0.72)
                delay = np.random.randint(90, 240)
            rows.append({
                "Date": date,
                "Locality": locality,
                "Planned_Liters": int(planned),
                "Delivered_Liters": int(delivered),
                "Delay_Minutes": int(delay)
            })
    return pd.DataFrame(rows)

# --------------------------------------------------
# 3. LOAD DATA / OPTIONAL CSV UPLOAD
# --------------------------------------------------
default_data = generate_data()
required_columns = ["Date", "Locality", "Planned_Liters", "Delivered_Liters", "Delay_Minutes"]
optional_schedule_columns = ["Scheduled_Time", "Actual_Delivery_Time"]
using_demo_data = True
uploaded_file = None

if current_user.get("role") in ("official", "admin"):
    st.sidebar.header("⚙️ Data Settings")
    uploaded_file = st.sidebar.file_uploader("Upload Water Supply CSV", type=["csv"])

if uploaded_file is not None:
    try:
        upload_df = pd.read_csv(uploaded_file)
        missing_columns = [col for col in required_columns if col not in upload_df.columns]
        if not missing_columns:
            # Keep optional schedule/delivery time columns when supplied by the user CSV
            keep_columns = required_columns + [
                col for col in optional_schedule_columns if col in upload_df.columns
            ]
            df = upload_df[keep_columns].copy()
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            for col in ["Planned_Liters", "Delivered_Liters", "Delay_Minutes"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=required_columns)
            if df.empty:
                st.sidebar.error("CSV has no valid rows. Using demo data.")
                df = default_data.copy()
            else:
                using_demo_data = False
                st.sidebar.success("CSV uploaded successfully!")
        else:
            st.sidebar.error("CSV columns are missing.")
            st.sidebar.write("Missing columns:", missing_columns)
            df = default_data.copy()
    except Exception as error:
        st.sidebar.error(f"Could not read CSV: {error}")
        df = default_data.copy()
else:
    df = default_data.copy()

# --------------------------------------------------
# 4. DATA PROCESSING
# --------------------------------------------------
df["Shortage_Liters"] = (df["Planned_Liters"] - df["Delivered_Liters"]).clip(lower=0)
df["Fulfillment_Percent"] = (df["Delivered_Liters"] / df["Planned_Liters"].replace(0, np.nan) * 100).fillna(0).clip(upper=100)
df["Status"] = np.where(df["Fulfillment_Percent"] >= 90, "Normal", np.where(df["Fulfillment_Percent"] >= 70, "Warning", "Critical"))

# --------------------------------------------------
# 5. MACHINE LEARNING ANOMALY DETECTION
# --------------------------------------------------
features = df[["Planned_Liters", "Delivered_Liters", "Delay_Minutes", "Shortage_Liters", "Fulfillment_Percent"]].fillna(0)
model = IsolationForest(n_estimators=100, contamination=0.08, random_state=42)
df["Anomaly"] = model.fit_predict(features)
df["Anomaly_Status"] = np.where(df["Anomaly"] == -1, "Anomaly Detected", "Normal Pattern")

# --------------------------------------------------
# 5B. MISSED DELIVERY DETECTION (R2 - REQUIREMENT 1)
# --------------------------------------------------
# Evaluate scheduled tanker deliveries against actual delivery records using the
# current timestamp so deliveries not yet due are never flagged as missed.
evaluation_time = pd.Timestamp.now()
scheduled_deliveries_df, actual_deliveries_df = build_schedule_and_actual_from_df(
    df,
    use_synthetic_demo=using_demo_data,
    reference_time=evaluation_time,
)
schedule_eval_df = evaluate_delivery_schedule(
    scheduled_deliveries_df,
    actual_deliveries_df,
    current_time=evaluation_time,
)

# --------------------------------------------------
# 5C. SHORT-VOLUME DETECTION (R2 - REQUIREMENT 2)
# --------------------------------------------------
# Reuse schedule_eval_df so missed and not-yet-due slots are automatically excluded
# and handled solely by Missed Delivery Detection.
short_volume_eval_df = detect_short_volumes(schedule_eval_df)

# --------------------------------------------------
# 5D. IRREGULAR SCHEDULE DETECTION (R2 - REQUIREMENT 3)
# --------------------------------------------------
# Analyze only actual recorded deliveries against each area's own historical pattern
# without fabricating additional historical records.
irregular_eval_df = detect_irregular_schedules(schedule_eval_df)

# --------------------------------------------------
# 5E. SEVEN-DAY SHORTAGE FORECASTING (R2 - REQUIREMENT 5)
# --------------------------------------------------
# Forecast the next 7 calendar days per eligible locality from historical daily totals.
forecast_df = forecast_shortages(df, horizon_days=FORECAST_HORIZON_DAYS, min_history_days=MIN_HISTORY_DAYS)
ineligible_forecast_localities = get_ineligible_localities(df, min_history_days=MIN_HISTORY_DAYS)

# --------------------------------------------------
# 5F. AUTOMATIC ALERT ENGINE SCAN (R2 - REQUIREMENT 6)
# --------------------------------------------------
# Initialize dedicated persistent SQLite alert database and run an automatic scan
# only on first load or once the 30-second throttle interval has elapsed.
alert_store = get_alert_store(APP_ALERT_DB_PATH)
if should_run_auto_scan(st.session_state.get("last_alert_scan_at"), interval_seconds=AUTO_SCAN_INTERVAL_SECONDS):
    _scan_res = run_alert_scan(
        alert_store,
        schedule_eval_df=schedule_eval_df,
        short_eval_df=short_volume_eval_df,
        irregular_eval_df=irregular_eval_df,
        forecast_df=forecast_df,
        detected_at=evaluation_time,
        actor="AutoScanner",
    )
    st.session_state["last_alert_scan_at"] = _scan_res["scan_timestamp"]
    st.session_state["last_alert_scan_result"] = _scan_res

# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.divider()

allowed_pages = get_allowed_pages(current_user.get("role"))
page = st.sidebar.radio(
    t("navigation", lang),
    allowed_pages,
    format_func=lambda p: translate_nav_label(p, lang),
)


# --------------------------------------------------
# 7. LOCALITY FILTER
# --------------------------------------------------
localities = sorted(df["Locality"].dropna().unique())
selected_localities = st.sidebar.multiselect(t("select_localities", lang), localities, default=localities)
filtered_df = df[df["Locality"].isin(selected_localities)].copy()
if filtered_df.empty:
    st.warning("Select at least one locality from the sidebar.")
    st.stop()

# Keep missed-delivery views synchronized with the sidebar locality filter
filtered_schedule_df = schedule_eval_df[schedule_eval_df["Locality"].isin(selected_localities)].copy()
filtered_missed_df = filtered_schedule_df[filtered_schedule_df["Is_Missed"]].copy()
total_missed_count = len(filtered_missed_df)
total_missed_shortage = float(filtered_missed_df["Shortage_Liters"].sum()) if total_missed_count > 0 else 0.0

# Keep short-volume views synchronized with the sidebar locality filter
filtered_short_eval_df = short_volume_eval_df[short_volume_eval_df["Locality"].isin(selected_localities)].copy()
filtered_short_df = filtered_short_eval_df[filtered_short_eval_df["Is_Short_Volume"]].copy()
short_summary = summarize_short_volumes(filtered_short_df)

# Keep irregular-schedule views synchronized with the sidebar locality filter
filtered_irregular_eval_df = irregular_eval_df[irregular_eval_df["Locality"].isin(selected_localities)].copy()
filtered_irregular_df = filtered_irregular_eval_df[filtered_irregular_eval_df["Is_Irregular"]].copy()
irregular_summary = summarize_irregular_schedules(filtered_irregular_df)

# Keep 7-day forecast views synchronized with the sidebar locality filter
filtered_forecast_df = forecast_df[forecast_df["Locality"].isin(selected_localities)].copy()
filtered_ineligible_localities = [
    (loc, cnt) for loc, cnt in ineligible_forecast_localities if loc in selected_localities
]
forecast_area_summary, forecast_kpis = summarize_forecast(filtered_forecast_df)

# --------------------------------------------------
# 8. OVERVIEW DASHBOARD
# --------------------------------------------------
if page == "Overview Dashboard":
    st.subheader(t("overview_title", lang))
    total_planned = filtered_df["Planned_Liters"].sum()
    total_delivered = filtered_df["Delivered_Liters"].sum()
    total_shortage = filtered_df["Shortage_Liters"].sum()
    fulfillment = total_delivered / total_planned * 100 if total_planned > 0 else 0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(t("overview_planned", lang), f"{total_planned:,.0f} L")
    col2.metric(t("overview_delivered", lang), f"{total_delivered:,.0f} L")
    col3.metric(t("overview_shortage", lang), f"{total_shortage:,.0f} L")
    col4.metric(t("overview_fulfillment", lang), f"{fulfillment:.1f}%")
    # Highlight missed deliveries clearly on the main dashboard without altering existing charts
    if total_missed_count > 0:
        st.error(
            f"🚨 **Missed Deliveries Detected:** {total_missed_count} scheduled tanker "
            f"delivery(ies) past due with no delivery recorded "
            f"(Total Missed Shortage: **{total_missed_shortage:,.0f} L**). "
            f"Select **Missed Deliveries** in the sidebar to view full details."
        )
    else:
        st.success("✅ No missed water tanker deliveries detected for the selected localities.")
    # Highlight short-volume deliveries separately from missed deliveries
    if short_summary["total_short_deliveries"] > 0:
        st.warning(
            f"📉 **Short-Volume Deliveries Detected:** {short_summary['total_short_deliveries']} "
            f"delivered tanker record(s) fell below expected volume across "
            f"**{short_summary['affected_areas']}** area(s) "
            f"(Total Shortage: **{short_summary['total_shortage_liters']:,.0f} L**, "
            f"Avg Shortage: **{short_summary['average_shortage_percentage']:.1f}%**). "
            f"Select **Short-Volume Detection** in the sidebar for full details."
        )
    else:
        st.success("✅ No short-volume deliveries detected for the selected localities.")
    # Highlight irregular delivery schedule events separately from missed and short-volume alerts
    if irregular_summary["total_irregular_events"] > 0:
        avg_dev = irregular_summary["average_deviation_minutes"]
        dev_text = f"{avg_dev:+.0f} min" if avg_dev is not None else "N/A"
        st.info(
            f"⏱️ **Irregular Schedule Events Detected:** {irregular_summary['total_irregular_events']} "
            f"timing/gap event(s) across **{irregular_summary['affected_areas']}** area(s) "
            f"(Avg Deviation: **{dev_text}**). "
            f"Select **Irregular Schedule Detection** in the sidebar for full details."
        )
    else:
        st.success("✅ No irregular delivery schedule events detected for the selected localities.")
    # Compact live status link to persistent Alert & Response Centre
    _ov_kpis = compute_command_centre_kpis(alert_store.list_alerts())
    if _ov_kpis["total_active"] > 0:
        st.caption(
            f"🔔 **Smart Water Alert & Response Centre:** {_ov_kpis['total_active']} active alert(s) "
            f"({_ov_kpis['critical_active']} needing immediate attention, {_ov_kpis['high_active']} high priority, "
            f"{_ov_kpis['awaiting_ack']} awaiting acknowledgement). Open **Alert & Response Centre** in the sidebar to respond."
        )
    st.divider()
    daily = filtered_df.groupby("Date")[["Planned_Liters", "Delivered_Liters"]].sum().reset_index().rename(columns={
        "Date": "Delivery Date",
        "Planned_Liters": "Planned Water (litres)",
        "Delivered_Liters": "Delivered Water (litres)",
    })
    fig1 = px.line(
        daily,
        x="Delivery Date",
        y=["Planned Water (litres)", "Delivered Water (litres)"],
        markers=True,
        title="Daily Planned vs Delivered Water",
    )
    fig1.update_layout(yaxis_title="Water Volume (litres)", legend_title="Supply Metric")
    st.plotly_chart(fig1, use_container_width=True)
    locality_summary = filtered_df.groupby("Locality")[["Planned_Liters", "Delivered_Liters", "Shortage_Liters"]].sum().reset_index().rename(columns={
        "Locality": "Area",
        "Planned_Liters": "Planned Water (litres)",
        "Delivered_Liters": "Delivered Water (litres)",
        "Shortage_Liters": "Water Shortage (litres)",
    })
    fig2 = px.bar(
        locality_summary,
        x="Area",
        y=["Planned Water (litres)", "Delivered Water (litres)"],
        barmode="group",
        title="Water Supply Comparison by Area",
    )
    fig2.update_layout(yaxis_title="Water Volume (litres)", legend_title="Supply Metric")
    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("🚨 Shortage Hotspots")
    ranking = locality_summary.sort_values("Water Shortage (litres)", ascending=False)
    fig3 = px.bar(
        ranking,
        x="Area",
        y="Water Shortage (litres)",
        color="Water Shortage (litres)",
        title="Areas Ranked by Water Shortage",
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.dataframe(
        ranking.style.format({
            "Planned Water (litres)": "{:,.0f}",
            "Delivered Water (litres)": "{:,.0f}",
            "Water Shortage (litres)": "{:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# --------------------------------------------------
# 9. WATER SUPPLY RECORDS
# --------------------------------------------------
elif page == "Water Supply Records":
    st.subheader("📋 Water Distribution Records")
    records_display = filtered_df.sort_values("Date", ascending=False).copy()
    records_display["Date"] = records_display["Date"].apply(format_readable_date)
    records_display = records_display.rename(columns={
        "Date": "Delivery Date",
        "Locality": "Area",
        "Planned_Liters": "Planned Water (litres)",
        "Delivered_Liters": "Delivered Water (litres)",
        "Delay_Minutes": "Delay (minutes)",
        "Shortage_Liters": "Water Shortage (litres)",
        "Fulfillment_Percent": "Fulfillment (%)",
        "Status": "Supply Status",
        "Anomaly_Status": "Pattern Check",
    }).drop(columns=["Anomaly"], errors="ignore")
    st.dataframe(records_display, use_container_width=True, hide_index=True)
    st.download_button("📥 Download Records as CSV", data=records_display.to_csv(index=False).encode("utf-8"), file_name="JalTrace_Water_Records.csv", mime="text/csv")

# --------------------------------------------------
# 10. SHORTAGE ANALYSIS
# --------------------------------------------------
elif page == "Shortage Analysis":
    st.subheader("🚨 Area Shortage Summary")
    summary = filtered_df.groupby("Locality").agg(
        Planned=("Planned_Liters", "sum"), Delivered=("Delivered_Liters", "sum"),
        Shortage=("Shortage_Liters", "sum"), Average_Delay=("Delay_Minutes", "mean")
    ).reset_index()
    summary["Fulfillment_Percent"] = (summary["Delivered"] / summary["Planned"].replace(0, np.nan) * 100).fillna(0)
    summary = summary.sort_values("Shortage", ascending=False)
    summary_display = summary.rename(columns={
        "Locality": "Area",
        "Planned": "Planned Water (litres)",
        "Delivered": "Delivered Water (litres)",
        "Shortage": "Water Shortage (litres)",
        "Average_Delay": "Average Delay (minutes)",
        "Fulfillment_Percent": "Fulfillment (%)",
    })
    st.dataframe(
        summary_display.style.format({
            "Planned Water (litres)": "{:,.0f}",
            "Delivered Water (litres)": "{:,.0f}",
            "Water Shortage (litres)": "{:,.0f}",
            "Average Delay (minutes)": "{:.0f}",
            "Fulfillment (%)": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
    fig = px.bar(summary_display, x="Area", y="Water Shortage (litres)", color="Fulfillment (%)", title="Water Shortage by Area")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Priority Alerts by Area")
    for _, row in summary.iterrows():
        if row["Fulfillment_Percent"] < 70:
            st.error(f"🔴 {row['Locality']}: Immediate attention required. Fulfillment is {row['Fulfillment_Percent']:.1f}%. Prioritize verification.")
        elif row["Fulfillment_Percent"] < 90:
            st.warning(f"🟠 {row['Locality']}: Supply below target. Fulfillment is {row['Fulfillment_Percent']:.1f}%. Monitor upcoming deliveries.")
        else:
            st.success(f"🟢 {row['Locality']}: Supply fulfillment is {row['Fulfillment_Percent']:.1f}%.")

# --------------------------------------------------
# 11. AI ANOMALY DETECTION
# --------------------------------------------------
elif page == "AI Anomaly Detection":
    st.subheader("🤖 Automated Unusual Pattern Detection")
    anomaly_df = filtered_df[filtered_df["Anomaly"] == -1].copy()
    normal_df = filtered_df[filtered_df["Anomaly"] == 1].copy()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records Reviewed", len(filtered_df))
    col2.metric("Unusual Patterns Found", len(anomaly_df))
    col3.metric("Normal Deliveries", len(normal_df))
    st.write("Reviews water delivery quantities and arrival delays to highlight unusual records for human verification.")
    st.warning("An unusual pattern is a signal to check the record. It is NOT proof of leakage, theft, or misconduct.")
    if not anomaly_df.empty:
        st.subheader("⚠️ Flagged Unusual Records")
        anom_display = anomaly_df.sort_values("Shortage_Liters", ascending=False).copy()
        anom_display["Date"] = anom_display["Date"].apply(format_readable_date)
        anom_display = anom_display.rename(columns={
            "Date": "Delivery Date",
            "Locality": "Area",
            "Planned_Liters": "Planned Water (litres)",
            "Delivered_Liters": "Delivered Water (litres)",
            "Delay_Minutes": "Delay (minutes)",
            "Shortage_Liters": "Water Shortage (litres)",
            "Fulfillment_Percent": "Fulfillment (%)",
            "Status": "Supply Status",
            "Anomaly_Status": "Pattern Check",
        }).drop(columns=["Anomaly"], errors="ignore")
        st.dataframe(anom_display, use_container_width=True, hide_index=True)
        scatter_df = filtered_df.rename(columns={
            "Locality": "Area",
            "Planned_Liters": "Planned Water (litres)",
            "Delivered_Liters": "Delivered Water (litres)",
            "Delay_Minutes": "Delay (minutes)",
            "Shortage_Liters": "Water Shortage (litres)",
            "Anomaly_Status": "Pattern Check",
        })
        fig = px.scatter(
            scatter_df,
            x="Planned Water (litres)",
            y="Delivered Water (litres)",
            color="Pattern Check",
            hover_data=["Area", "Delay (minutes)", "Water Shortage (litres)"],
            title="Normal vs Unusual Water Delivery Patterns",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No anomaly signals found in the selected records.")
    st.subheader("Suggested Verification Actions")
    st.markdown("""\n    - Verify unusually low delivery quantities.
    - Check records of delayed tanker arrivals.
    - Compare repeated shortage patterns across localities.
    - Review the actual delivery records with community representatives.
    - Investigate signals before drawing conclusions.
    """)

# --------------------------------------------------
# 12. SHORTAGE HOTSPOT MAP (SCHEMATIC, NOT GEO-LOCATED)
# --------------------------------------------------
elif page == "Shortage Hotspot Map":
    st.subheader("🗺️ Community Water Shortage Hotspot Map")
    st.caption(
        "Visual overview comparing water shortages across areas. Larger circles indicate "
        "larger water shortages, and colors show the shortage risk level."
    )
    hotspot = filtered_df.groupby("Locality").agg(
        Planned=("Planned_Liters", "sum"), Delivered=("Delivered_Liters", "sum"),
        Shortage=("Shortage_Liters", "sum")
    ).reset_index()
    hotspot["Fulfillment"] = (hotspot["Delivered"] / hotspot["Planned"].replace(0, np.nan) * 100).fillna(0)
    hotspot["Risk"] = np.where(hotspot["Fulfillment"] < 70, "Critical", np.where(hotspot["Fulfillment"] < 90, "Moderate", "Low"))
    # Coordinates are schematic only; they are not real geographic coordinates.
    default_positions = {
        "Green Park": (1, 4), "Lake View": (2, 6), "Hill Top": (4, 8),
        "Old Town": (6, 6), "East Colony": (8, 4), "West Colony": (2, 2),
        "River Side": (4, 1), "Sunrise Nagar": (6, 2), "Market Area": (8, 7),
        "Central Ward": (5, 4)
    }
    positions = dict(default_positions)
    for i, locality in enumerate(hotspot["Locality"]):
        if locality not in positions:
            positions[locality] = ((i % 5) * 2 + 1, (i // 5) * 2 + 1)
    hotspot["X"] = hotspot["Locality"].map(lambda name: positions[name][0])
    hotspot["Y"] = hotspot["Locality"].map(lambda name: positions[name][1])
    hotspot_display = pd.DataFrame({
        "Area": hotspot["Locality"],
        "Planned Water (litres)": hotspot["Planned"],
        "Delivered Water (litres)": hotspot["Delivered"],
        "Water Shortage (litres)": hotspot["Shortage"],
        "Fulfillment (%)": hotspot["Fulfillment"],
        "Shortage Risk": hotspot["Risk"].apply(format_friendly_severity),
    })
    plot_df = hotspot_display.copy()
    plot_df["_plot_x"] = hotspot["X"]
    plot_df["_plot_y"] = hotspot["Y"]
    st.info("Illustrative layout only — positions are arranged for readability and do not represent real map locations.")
    fig_map = px.scatter(
        plot_df,
        x="_plot_x",
        y="_plot_y",
        color="Shortage Risk",
        size="Water Shortage (litres)",
        text="Area",
        hover_data={
            "Planned Water (litres)": ":,.0f",
            "Delivered Water (litres)": ":,.0f",
            "Water Shortage (litres)": ":,.0f",
            "Fulfillment (%)": ":.1f",
            "_plot_x": False,
            "_plot_y": False,
        },
        size_max=55,
        color_discrete_map={
            format_friendly_severity("Critical"): "#dc2626",
            format_friendly_severity("Moderate"): "#d97706",
            format_friendly_severity("Low"): "#16a34a",
        },
        title="Water Shortage Risk Across Areas (Illustrative Layout)",
    )
    fig_map.update_traces(textposition="top center")
    fig_map.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=600,
        plot_bgcolor="#f4f7fb",
        paper_bgcolor="#f4f7fb",
        legend_title="Shortage Risk",
    )
    st.plotly_chart(fig_map, use_container_width=True)
    st.subheader("📊 Area Shortage Summary")
    st.dataframe(
        hotspot_display.sort_values("Water Shortage (litres)", ascending=False).style.format({
            "Planned Water (litres)": "{:,.0f}",
            "Delivered Water (litres)": "{:,.0f}",
            "Water Shortage (litres)": "{:,.0f}",
            "Fulfillment (%)": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("🚨 Areas Requiring Immediate Attention")
    critical = hotspot[hotspot["Risk"] == "Critical"]
    if not critical.empty:
        for _, row in critical.iterrows():
            st.error(
                f"{row['Locality']} — {format_friendly_severity('Critical')}. "
                f"Water fulfillment: {row['Fulfillment']:.1f}%. "
                "Recommended: Check delivery records and prioritize review with local staff."
            )
    else:
        st.success("No areas currently fall in the highest shortage risk tier for this selection.")

# --------------------------------------------------
# 12B. MISSED DELIVERIES (R2 - REQUIREMENT 1)
# --------------------------------------------------
elif page == "Missed Deliveries":
    st.subheader("🚨 Missed Delivery Detection")
    st.caption(
        "Detects scheduled water tanker deliveries that have no recorded actual delivery "
        "after their expected date and time. Deliveries not yet due or completed late are "
        "not marked as missed."
    )
    if using_demo_data:
        st.info(
            "Showing sample water delivery schedules and records (including missed, on-time, late, "
            "and upcoming deliveries). Last checked on "
            f"**{format_local_datetime(evaluation_time)}**."
        )

    pending_count = int((filtered_schedule_df["Delivery_Status"] == STATUS_PENDING).sum())
    affected_areas = int(filtered_missed_df["Locality"].nunique()) if total_missed_count > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Missed Deliveries", total_missed_count)
    col2.metric("Water Not Delivered", format_liters(total_missed_shortage))
    col3.metric("Affected Areas", affected_areas)
    col4.metric("Upcoming (Not Due Yet)", pending_count)

    st.divider()

    # Format helper for status-based row highlighting in Streamlit tables
    def _highlight_delivery_status(row):
        status = row["Delivery Status"]
        if status == format_friendly_delivery_status(STATUS_MISSED):
            return ["background-color: #fde8e8; color: #9b1c1c; font-weight: 600;"] * len(row)
        if status == format_friendly_delivery_status(STATUS_COMPLETED_LATE):
            return ["background-color: #fef3c7; color: #92400e;"] * len(row)
        if status == format_friendly_delivery_status(STATUS_PENDING):
            return ["background-color: #e0f2fe; color: #075985;"] * len(row)
        return [""] * len(row)

    if total_missed_count > 0:
        st.error(
            f"🚨 **{total_missed_count} missed water delivery record(s)** found across "
            f"**{affected_areas}** area(s)."
        )
        missed_display = pd.DataFrame({
            "Area": filtered_missed_df["Locality"],
            "Scheduled Date": filtered_missed_df["Scheduled_Date"].apply(format_readable_date),
            "Scheduled Time": filtered_missed_df["Scheduled_Time"].apply(format_clock_time),
            "Expected Water (litres)": filtered_missed_df["Expected_Volume_Liters"].round(0),
            "Delivery Status": filtered_missed_df["Delivery_Status"].apply(format_friendly_delivery_status),
            "Water Shortage (litres)": filtered_missed_df["Shortage_Liters"].round(0),
        })

        st.subheader("⚠️ Flagged Missed Deliveries")
        st.dataframe(
            missed_display.style.apply(_highlight_delivery_status, axis=1).format({
                "Expected Water (litres)": "{:,.0f}",
                "Water Shortage (litres)": "{:,.0f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "📥 Download Missed Deliveries (CSV)",
            data=missed_display.to_csv(index=False).encode("utf-8"),
            file_name="JalTrace_Missed_Deliveries.csv",
            mime="text/csv",
        )

        # Chart: missed deliveries count by locality
        missed_by_area = (
            filtered_missed_df.groupby("Locality")
            .agg(
                Missed_Count=("Is_Missed", "sum"),
                Total_Shortage=("Shortage_Liters", "sum"),
            )
            .reset_index()
            .sort_values(["Missed_Count", "Total_Shortage"], ascending=False)
            .rename(columns={
                "Locality": "Area",
                "Missed_Count": "Missed Deliveries",
                "Total_Shortage": "Water Shortage (litres)",
            })
        )
        fig_missed = px.bar(
            missed_by_area,
            x="Area",
            y="Missed Deliveries",
            color="Water Shortage (litres)",
            color_continuous_scale="Reds",
            hover_data=["Water Shortage (litres)"],
            title="Missed Water Deliveries by Area",
        )
        fig_missed.update_layout(
            xaxis_title="Area",
            yaxis_title="Number of Missed Deliveries",
            yaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_missed, use_container_width=True)
    else:
        st.success("✅ No missed deliveries found for the selected areas.")

    # Full comparison table so users can verify on-time, late, and not-yet-due slots
    with st.expander("📋 View Full Scheduled vs Actual Delivery Comparison", expanded=False):
        if not filtered_schedule_df.empty:
            status_counts = filtered_schedule_df["Delivery_Status"].value_counts()
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Delivered On Time", int(status_counts.get(STATUS_COMPLETED, 0)))
            sc2.metric("Delivered Late", int(status_counts.get(STATUS_COMPLETED_LATE, 0)))
            sc3.metric("Upcoming (Not Due Yet)", int(status_counts.get(STATUS_PENDING, 0)))
            sc4.metric("Missed Delivery", int(status_counts.get(STATUS_MISSED, 0)))

            recent_sched = filtered_schedule_df.head(150)
            all_display = pd.DataFrame({
                "Area": recent_sched["Locality"],
                "Scheduled Date": recent_sched["Scheduled_Date"].apply(format_readable_date),
                "Scheduled Time": recent_sched["Scheduled_Time"].apply(format_clock_time),
                "Expected Water (litres)": recent_sched["Expected_Volume_Liters"],
                "Actual Water Delivered (litres)": recent_sched["Delivered_Volume_Liters"],
                "Delivery Status": recent_sched["Delivery_Status"].apply(format_friendly_delivery_status),
                "Water Shortage (litres)": recent_sched["Shortage_Liters"],
            })
            st.dataframe(
                all_display.style.apply(_highlight_delivery_status, axis=1).format({
                    "Expected Water (litres)": "{:,.0f}",
                    "Actual Water Delivered (litres)": "{:,.0f}",
                    "Water Shortage (litres)": "{:,.0f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Showing up to the 150 most recent scheduled delivery slots.")
        else:
            st.info("No scheduled deliveries available for the selected localities.")

    st.caption(
        "A missed delivery record indicates no delivery was logged after its scheduled time. "
        "It is a signal for operational verification, not proof of misconduct."
    )

# --------------------------------------------------
# 12C. SHORT-VOLUME DETECTION (R2 - REQUIREMENT 2)
# --------------------------------------------------
elif page == "Short-Volume Detection":
    st.subheader("📉 Short-Volume Delivery Detection")
    st.caption(
        "Identifies completed deliveries where actual delivered litres are less than expected "
        "scheduled litres. Missed deliveries and upcoming not-yet-due slots are excluded and "
        "handled separately in Missed Deliveries."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Short Deliveries", short_summary["total_short_deliveries"])
    col2.metric("Total Water Shortage", format_liters(short_summary["total_shortage_liters"]))
    col3.metric("Affected Areas", short_summary["affected_areas"])
    col4.metric("Average Shortage", f"{short_summary['average_shortage_percentage']:.1f}%")

    st.divider()

    # Row highlighter for short-volume vs exact/over-delivered records
    def _highlight_volume_status(row):
        status = row["Delivery Status"]
        if status == format_friendly_delivery_status(STATUS_SHORT):
            return ["background-color: #fef3c7; color: #92400e; font-weight: 600;"] * len(row)
        if status == format_friendly_delivery_status(STATUS_OVER):
            return ["background-color: #dcfce7; color: #166534;"] * len(row)
        return [""] * len(row)

    if short_summary["total_short_deliveries"] > 0:
        st.warning(
            f"📉 **{short_summary['total_short_deliveries']} short-volume delivery record(s)** found "
            f"across **{short_summary['affected_areas']}** area(s), averaging "
            f"**{short_summary['average_shortage_percentage']:.1f}%** below the expected amount."
        )

        sorted_short = filtered_short_df.sort_values(["Shortage_Liters", "Delivery_Date"], ascending=[False, False])
        short_display = pd.DataFrame({
            "Area": sorted_short["Locality"],
            "Delivery Date": sorted_short["Delivery_Date"].apply(format_readable_date),
            "Expected Water (litres)": sorted_short["Expected_Liters"],
            "Actual Water Delivered (litres)": sorted_short["Actual_Liters"],
            "Water Shortage (litres)": sorted_short["Shortage_Liters"],
            "Shortage Percentage": sorted_short["Shortage_Percentage"],
            "Delivery Status": sorted_short["Volume_Status"].apply(format_friendly_delivery_status),
        })

        st.subheader("⚠️ Short-Volume Deliveries")
        st.dataframe(
            short_display.style.apply(_highlight_volume_status, axis=1).format({
                "Expected Water (litres)": "{:,.0f}",
                "Actual Water Delivered (litres)": "{:,.0f}",
                "Water Shortage (litres)": "{:,.0f}",
                "Shortage Percentage": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "📥 Download Short-Volume Deliveries (CSV)",
            data=short_display.to_csv(index=False).encode("utf-8"),
            file_name="JalTrace_Short_Volume_Deliveries.csv",
            mime="text/csv",
        )

        # Chart: total shortage litres by affected area
        short_by_area = (
            filtered_short_df.groupby("Locality")
            .agg(
                Short_Deliveries=("Is_Short_Volume", "sum"),
                Total_Shortage_Liters=("Shortage_Liters", "sum"),
                Avg_Shortage_Pct=("Shortage_Percentage", "mean"),
            )
            .reset_index()
            .sort_values("Total_Shortage_Liters", ascending=False)
            .rename(columns={
                "Locality": "Area",
                "Short_Deliveries": "Short Deliveries",
                "Total_Shortage_Liters": "Total Water Shortage (litres)",
                "Avg_Shortage_Pct": "Average Shortage (%)",
            })
        )
        fig_short = px.bar(
            short_by_area,
            x="Area",
            y="Total Water Shortage (litres)",
            color="Average Shortage (%)",
            color_continuous_scale="Oranges",
            hover_data=["Short Deliveries", "Average Shortage (%)"],
            title="Water Shortage from Short Deliveries by Area",
        )
        st.plotly_chart(fig_short, use_container_width=True)
    else:
        st.success("✅ No short-volume deliveries found for the selected areas.")

    with st.expander("📋 View All Evaluated Delivered Records", expanded=False):
        if not filtered_short_eval_df.empty:
            v_counts = filtered_short_eval_df["Volume_Status"].value_counts()
            vc1, vc2, vc3 = st.columns(3)
            vc1.metric("Short Delivery", int(v_counts.get(STATUS_SHORT, 0)))
            vc2.metric("Delivered in Full", int(v_counts.get(STATUS_EXACT, 0)))
            vc3.metric("Extra Water Delivered", int(v_counts.get(STATUS_OVER, 0)))

            recent_vol = filtered_short_eval_df.head(150)
            all_vol_display = pd.DataFrame({
                "Area": recent_vol["Locality"],
                "Delivery Date": recent_vol["Delivery_Date"].apply(format_readable_date),
                "Expected Water (litres)": recent_vol["Expected_Liters"],
                "Actual Water Delivered (litres)": recent_vol["Actual_Liters"],
                "Water Shortage (litres)": recent_vol["Shortage_Liters"],
                "Shortage Percentage": recent_vol["Shortage_Percentage"],
                "Delivery Status": recent_vol["Volume_Status"].apply(format_friendly_delivery_status),
            })
            st.dataframe(
                all_vol_display.style.apply(_highlight_volume_status, axis=1).format({
                    "Expected Water (litres)": "{:,.0f}",
                    "Actual Water Delivered (litres)": "{:,.0f}",
                    "Water Shortage (litres)": "{:,.0f}",
                    "Shortage Percentage": "{:.1f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Showing up to the 150 most recent evaluated delivered records.")
        else:
            st.info("No delivered records available for short-volume evaluation.")

    st.caption(
        "Short-volume alerts highlight differences between expected and recorded delivered volumes "
        "for human verification. They do not prove leakage, theft, or misconduct."
    )

# --------------------------------------------------
# 12D. IRREGULAR SCHEDULE DETECTION (R2 - REQUIREMENT 3)
# --------------------------------------------------
elif page == "Irregular Schedule Detection":
    st.subheader("⏱️ Irregular Delivery Schedule Detection")
    st.caption(
        "Identifies unusual gaps between consecutive deliveries and deliveries arriving "
        "substantially earlier or later than each area's own historical pattern. "
        "Missed and upcoming not-yet-due slots are excluded."
    )

    with st.expander("ℹ️ Detection Method & Thresholds", expanded=False):
        st.markdown(f"""
        - **Per-Area Historical Baseline:** Requires at least **{MIN_DELIVERIES_FOR_BASELINE}** recorded deliveries per area; areas with fewer records are marked *Insufficient History* and are not flagged.
        - **Unusual Consecutive Gap:** Robust median + IQR rule. Flagged when the gap between consecutive deliveries deviates from the area's median gap by more than `max({GAP_MIN_EXCESS_HOURS:.1f} h, {GAP_IQR_MULTIPLIER} × IQR, {GAP_RELATIVE_TOLERANCE * 100:.0f}% × median)`.
        - **Early / Late Timing Deviation:** Signed deviation `Actual_Delivery_Time - Scheduled_DateTime` (falls back to `Delay_Minutes` if exact timestamps are absent). Flagged when it deviates from the area's median deviation by more than `max({TIMING_MIN_DEVIATION_MINUTES:.0f} min, {TIMING_IQR_MULTIPLIER} × IQR)`.
        - **Data Limitation:** The default simulated dataset generates non-negative daily delays (`Delay_Minutes >= 0`) and uses assigned default scheduled times per locality, so genuinely early arrivals only appear when real timestamped records are uploaded.
        """)

    avg_dev_val = irregular_summary["average_deviation_minutes"]
    avg_dev_label = (
        f"{abs(avg_dev_val):.0f} min {'late' if avg_dev_val >= 0 else 'early'}"
        if avg_dev_val is not None
        else "Not available"
    )
    insufficient_count = int((filtered_irregular_eval_df["Schedule_Status"] == STATUS_INSUFFICIENT).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Irregular Timing Events", irregular_summary["total_irregular_events"])
    col2.metric("Affected Areas", irregular_summary["affected_areas"])
    col3.metric("Average Timing Difference", avg_dev_label)
    col4.metric("Not Enough History", insufficient_count)

    st.divider()

    def _highlight_schedule_status(row):
        status = row["Schedule Status"]
        if status == format_friendly_delivery_status(STATUS_IRREGULAR):
            return ["background-color: #f3e8ff; color: #6b21a8; font-weight: 600;"] * len(row)
        if status == format_friendly_delivery_status(STATUS_INSUFFICIENT):
            return ["background-color: #f1f5f9; color: #475569;"] * len(row)
        return [""] * len(row)

    def _format_timing_diff(val):
        if pd.isna(val):
            return "Not available"
        mins = float(val)
        if mins > 0:
            return f"{abs(mins):.0f} min late"
        if mins < 0:
            return f"{abs(mins):.0f} min early"
        return "On time"

    if irregular_summary["total_irregular_events"] > 0:
        st.info(
            f"⏱️ **{irregular_summary['total_irregular_events']} irregular delivery timing event(s)** "
            f"found across **{irregular_summary['affected_areas']}** area(s) "
            f"(Average difference: **{avg_dev_label}**)."
        )

        irregular_display = pd.DataFrame({
            "Area": filtered_irregular_df["Locality"],
            "Scheduled Date and Time": filtered_irregular_df["Scheduled_DateTime"].apply(format_local_datetime),
            "Actual Delivery Time": filtered_irregular_df["Actual_Delivery_Time"].apply(format_local_datetime),
            "Timing Difference": filtered_irregular_df["Deviation_Minutes"].apply(_format_timing_diff),
            "Time Since Previous Delivery": filtered_irregular_df["Gap_Hours"].apply(
                lambda v: f"{float(v):.1f} hours" if pd.notna(v) else "First record"
            ),
            "Schedule Status": filtered_irregular_df["Schedule_Status"].apply(format_friendly_delivery_status),
            "Why It Was Flagged": filtered_irregular_df["Detection_Reason"],
        })

        st.subheader("⚠️ Flagged Irregular Delivery Times")
        st.dataframe(
            irregular_display.style.apply(_highlight_schedule_status, axis=1),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "📥 Download Irregular Schedule Events (CSV)",
            data=irregular_display.to_csv(index=False).encode("utf-8"),
            file_name="JalTrace_Irregular_Schedules.csv",
            mime="text/csv",
        )

        # Chart: irregular schedule events by area
        irreg_by_area = (
            filtered_irregular_df.groupby("Locality")
            .agg(Irregular_Events=("Is_Irregular", "sum"))
            .reset_index()
            .sort_values("Irregular_Events", ascending=False)
            .rename(columns={"Locality": "Area", "Irregular_Events": "Irregular Timing Events"})
        )
        fig_irreg = px.bar(
            irreg_by_area,
            x="Area",
            y="Irregular Timing Events",
            color="Irregular Timing Events",
            color_continuous_scale="Purples",
            title="Irregular Delivery Timing Events by Area",
        )
        fig_irreg.update_layout(
            xaxis_title="Area",
            yaxis_title="Number of Irregular Events",
            yaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_irreg, use_container_width=True)
    else:
        if insufficient_count > 0 and len(filtered_irregular_eval_df) == insufficient_count:
            st.warning(
                "Not enough past delivery records yet to reliably detect irregular schedules "
                f"(at least {MIN_DELIVERIES_FOR_BASELINE} recorded deliveries per area are needed)."
            )
        else:
            st.success("✅ No irregular delivery timing events found for the selected areas.")

    with st.expander("📋 View All Evaluated Schedule Records", expanded=False):
        if not filtered_irregular_eval_df.empty:
            s_counts = filtered_irregular_eval_df["Schedule_Status"].value_counts()
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Unusual Timing or Gap", int(s_counts.get(STATUS_IRREGULAR, 0)))
            sc2.metric("Normal Schedule", int(s_counts.get(STATUS_NORMAL, 0)))
            sc3.metric("Not Enough History Yet", int(s_counts.get(STATUS_INSUFFICIENT, 0)))

            recent_irreg = filtered_irregular_eval_df.head(150)
            all_sched_display = pd.DataFrame({
                "Area": recent_irreg["Locality"],
                "Scheduled Date and Time": recent_irreg["Scheduled_DateTime"].apply(format_local_datetime),
                "Actual Delivery Time": recent_irreg["Actual_Delivery_Time"].apply(format_local_datetime),
                "Timing Difference": recent_irreg["Deviation_Minutes"].apply(_format_timing_diff),
                "Time Since Previous Delivery": recent_irreg["Gap_Hours"].apply(
                    lambda v: f"{float(v):.1f} hours" if pd.notna(v) else "First record"
                ),
                "Schedule Status": recent_irreg["Schedule_Status"].apply(format_friendly_delivery_status),
                "Why It Was Flagged": recent_irreg["Detection_Reason"],
            })
            st.dataframe(
                all_sched_display.style.apply(_highlight_schedule_status, axis=1),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Showing up to the 150 most recent evaluated schedule records.")
        else:
            st.info("No recorded deliveries available for irregular schedule evaluation.")

    st.caption(
        "Irregular schedule alerts highlight timing deviations relative to each area's recorded "
        "history for operational review. They do not confirm the cause of a delay or gap."
    )

# --------------------------------------------------
# 12E. SYNTHETIC ANOMALY EVALUATION (R2 - REQUIREMENT 4)
# --------------------------------------------------
elif page == "Synthetic Anomaly Evaluation":
    st.subheader("🧪 Anomaly Detection Accuracy Check")
    st.caption(
        "Tests how accurately JalTrace AI finds real water delivery problems using a sample "
        "dataset of 200 deliveries containing exactly 20 deliberately introduced issues. "
        "The system is never told the answers in advance."
    )

    eval_results_df, eval_metrics, eval_category_df = run_default_synthetic_evaluation(seed=42)

    if eval_metrics["passes_both"]:
        st.success(
            f"✅ **Target Accuracy Achieved!** "
            f"Detection Precision: **{eval_metrics['precision_pct']:.1f}%** (goal: at least {PRECISION_THRESHOLD_PCT:.0f}%) | "
            f"Detection Recall: **{eval_metrics['recall_pct']:.1f}%** (goal: at least {RECALL_THRESHOLD_PCT:.0f}%)"
        )
    else:
        st.error(
            f"❌ **Target Accuracy Not Yet Met.** "
            f"Detection Precision: **{eval_metrics['precision_pct']:.1f}%** (goal: at least {PRECISION_THRESHOLD_PCT:.0f}%) | "
            f"Detection Recall: **{eval_metrics['recall_pct']:.1f}%** (goal: at least {RECALL_THRESHOLD_PCT:.0f}%)"
        )

    # Top row KPIs: plain-language counts
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Introduced Issues", eval_metrics["total_injected"])
    m2.metric("Total Alerts Raised", eval_metrics["total_detected"])
    m3.metric("Correctly Detected Anomalies", eval_metrics["tp"])
    m4.metric("False Alerts", eval_metrics["fp"])
    m5.metric("Missed Anomalies", eval_metrics["fn"])

    # Second row KPIs: Detection Precision, Detection Recall, Goal Status
    p1, p2, p3 = st.columns(3)
    p1.metric(
        "Detection Precision",
        f"{eval_metrics['precision_pct']:.1f}%",
        delta="Meets 80% goal" if eval_metrics["passes_precision"] else "Below 80% goal",
        delta_color="normal" if eval_metrics["passes_precision"] else "inverse",
        help="Of all alerts raised by the system, how many were genuine problems.",
    )
    p2.metric(
        "Detection Recall",
        f"{eval_metrics['recall_pct']:.1f}%",
        delta="Meets 80% goal" if eval_metrics["passes_recall"] else "Below 80% goal",
        delta_color="normal" if eval_metrics["passes_recall"] else "inverse",
        help="Of all genuine problems in the dataset, how many the system caught.",
    )
    p3.metric(
        "Target Accuracy Status",
        "PASSED" if eval_metrics["passes_both"] else "NOT MET",
        delta=f"{eval_metrics['tn']} correctly identified normal deliveries",
    )

    st.divider()

    st.subheader("📊 Accuracy Breakdown by Issue Type")
    cat_friendly = eval_category_df.rename(columns={
        "Category": "Issue Type",
        "Injected": "Introduced Issues",
        "TP": "Correctly Detected Anomalies",
        "FP": "False Alerts",
        "FN": "Missed Anomalies",
        "Precision (%)": "Detection Precision (%)",
        "Recall (%)": "Detection Recall (%)",
    })
    st.dataframe(cat_friendly, use_container_width=True, hide_index=True)

    st.info(
        "ℹ️ **Why are there 4 False Alerts?** When a scheduled delivery is missed one day, "
        "the gap before the next day's delivery becomes ~48 hours instead of ~24 hours. "
        "Our schedule checker flags that long gap, and we honestly count those follow-on flags "
        "as **False Alerts** rather than hiding them."
    )

    st.subheader("🧾 Detailed Comparison: Actual Situation vs System Result")
    view_mode = st.radio(
        "Show records",
        ["Flagged Issues & Errors Only", "All 200 Sample Deliveries"],
        horizontal=True,
    )

    if view_mode == "Flagged Issues & Errors Only":
        table_df = eval_results_df.loc[eval_results_df["Outcome"] != OUTCOME_TN].copy()
    else:
        table_df = eval_results_df.copy()

    def _highlight_outcome(row):
        outcome = row["Result"]
        if outcome == format_friendly_outcome(OUTCOME_TP):
            return ["background-color: #dcfce7; color: #166534; font-weight: 600;"] * len(row)
        if outcome == format_friendly_outcome(OUTCOME_FP):
            return ["background-color: #fef3c7; color: #92400e; font-weight: 600;"] * len(row)
        if outcome == format_friendly_outcome(OUTCOME_FN):
            return ["background-color: #fde8e8; color: #9b1c1c; font-weight: 600;"] * len(row)
        return [""] * len(row)

    display_df = pd.DataFrame({
        "Area": table_df["Locality"],
        "Scheduled Date": table_df["Scheduled_Date"].apply(format_readable_date),
        "Scheduled Time": table_df["Scheduled_Time"].apply(format_clock_time),
        "Expected Water (litres)": table_df["Expected_Liters"].round(0),
        "Delivered Water (litres)": table_df["Delivered_Liters"].round(0),
        "Actual Situation": table_df["Ground_Truth_Type"],
        "System Finding": table_df["Detected_Type"],
        "Result": table_df["Outcome"].apply(format_friendly_outcome),
        "Details": table_df["Notes"],
    })

    st.caption(
        "Color guide: 🟩 Green = Correctly Detected Anomaly | "
        "🟨 Amber = False Alert | "
        "🟥 Red = Missed Anomaly"
    )

    st.dataframe(
        display_df.style.apply(_highlight_outcome, axis=1).format({
            "Expected Water (litres)": "{:,.0f}",
            "Delivered Water (litres)": "{:,.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "📥 Download Evaluation Results (CSV)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="JalTrace_Anomaly_Evaluation_Report.csv",
        mime="text/csv",
    )

    st.caption(
        "This test uses a repeatable 20-day sample across 10 areas (200 deliveries). "
        "Results verify how our detectors perform on sample data and do not replace testing on real field records."
    )

# --------------------------------------------------
# 12F. 7-DAY SHORTAGE FORECAST (R2 - REQUIREMENT 5)
# --------------------------------------------------
elif page == "7-Day Shortage Forecast":
    st.subheader("🔮 7-Day Shortage Forecast")
    st.caption(
        "Predicts the next 7 calendar days of daily water demand, available water, shortage, "
        "and risk level for each eligible locality using a transparent rolling-average and "
        "dampened linear trend model. All values below are **forecasted estimates**, distinct "
        "from historical actuals."
    )

    if filtered_ineligible_localities:
        skipped_text = ", ".join(f"{loc} ({cnt} day{'s' if cnt != 1 else ''})" for loc, cnt in filtered_ineligible_localities)
        st.warning(
            f"Skipped localities with insufficient history (< {MIN_HISTORY_DAYS} valid days): {skipped_text}."
        )

    if filtered_forecast_df.empty:
        st.info(
            f"No eligible localities have at least {MIN_HISTORY_DAYS} valid historical days "
            "to generate a 7-day forecast. Upload a CSV with more history or select other localities."
        )
    else:
        # 1. Overall Forecast KPIs
        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.metric(
            "Expected Water Demand (7 Days)",
            format_liters(forecast_kpis["total_demand"]),
        )
        fk2.metric(
            "Expected Available Water (7 Days)",
            format_liters(forecast_kpis["total_available"]),
        )
        fk3.metric(
            "Expected Water Shortage (7 Days)",
            format_liters(forecast_kpis["total_shortage"]),
            delta=f"{forecast_kpis['total_shortage_pct']:.1f}% of demand",
            delta_color="inverse",
        )
        fk4.metric(
            "Areas Needing Attention",
            f"{forecast_kpis['localities_at_risk']} / {forecast_kpis['localities_forecasted']}",
            delta=f"{forecast_kpis['risk_counts'][RISK_CRITICAL]} immediate attention",
            delta_color="off" if forecast_kpis["risk_counts"][RISK_CRITICAL] == 0 else "inverse",
        )

        st.divider()

        def _highlight_risk(row):
            risk = row.get("Shortage Risk", "")
            if risk == format_friendly_severity(RISK_CRITICAL):
                return ["background-color: #fde8e8; color: #9b1c1c; font-weight: 600;"] * len(row)
            if risk == format_friendly_severity(RISK_HIGH):
                return ["background-color: #ffedd5; color: #9a3412; font-weight: 600;"] * len(row)
            if risk == format_friendly_severity(RISK_MODERATE):
                return ["background-color: #fef3c7; color: #92400e;"] * len(row)
            if risk == format_friendly_severity(RISK_LOW):
                return ["background-color: #dcfce7; color: #166534;"] * len(row)
            return [""] * len(row)

        # 2. Area-wise Risk Summary
        st.subheader("📍 Area-Wise 7-Day Shortage Risk Summary")
        area_display = pd.DataFrame({
            "Area": forecast_area_summary["Locality"],
            "Forecast Days": forecast_area_summary["Forecast_Days"],
            "Expected Water Demand (litres)": forecast_area_summary["Total_Demand_Liters"],
            "Expected Available Water (litres)": forecast_area_summary["Total_Available_Liters"],
            "Expected Water Shortage (litres)": forecast_area_summary["Total_Shortage_Liters"],
            "Shortage Percentage": forecast_area_summary["Avg_Shortage_Percentage"],
            "Highest Single-Day Shortage": forecast_area_summary["Peak_Shortage_Percentage"],
            "Shortage Risk": forecast_area_summary["Risk_Level"].apply(format_friendly_severity),
        })
        st.dataframe(
            area_display.style.apply(_highlight_risk, axis=1).format({
                "Expected Water Demand (litres)": "{:,.0f}",
                "Expected Available Water (litres)": "{:,.0f}",
                "Expected Water Shortage (litres)": "{:,.0f}",
                "Shortage Percentage": "{:.1f}%",
                "Highest Single-Day Shortage": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # 3. Daily Shortage Chart Grouped by Locality (Forecasted Only)
        st.subheader("📊 Expected Daily Water Shortage by Area")
        chart_df = filtered_forecast_df.copy()
        chart_df["Forecast Date"] = chart_df["Forecast_Date"].apply(format_readable_date)
        chart_df["Area"] = chart_df["Locality"]
        chart_df["Expected Water Shortage (litres)"] = chart_df["Forecast_Shortage_Liters"]
        chart_df["Expected Water Demand (litres)"] = chart_df["Forecast_Demand_Liters"]
        chart_df["Expected Available Water (litres)"] = chart_df["Forecast_Available_Liters"]
        chart_df["Shortage Percentage"] = chart_df["Forecast_Shortage_Percentage"]
        chart_df["Shortage Risk"] = chart_df["Risk_Level"].apply(format_friendly_severity)
        fig_forecast_bar = px.bar(
            chart_df,
            x="Forecast Date",
            y="Expected Water Shortage (litres)",
            color="Area",
            barmode="group",
            hover_data={
                "Expected Water Demand (litres)": ":,.0f",
                "Expected Available Water (litres)": ":,.0f",
                "Shortage Percentage": ":.1f",
                "Shortage Risk": True,
            },
            title="Expected Daily Water Shortage — Next 7 Days (by Area)",
        )
        fig_forecast_bar.update_layout(
            xaxis_title="Projected Date",
            yaxis_title="Expected Water Shortage (litres)",
        )
        st.plotly_chart(fig_forecast_bar, use_container_width=True)

        # 4. Historical Actual vs Forecasted Aggregate Trend (clear visual separation)
        st.subheader("📈 Past Actual vs Upcoming 7-Day Expected Shortage")
        hist_daily = (
            filtered_df.groupby("Date", as_index=False)["Shortage_Liters"]
            .sum()
            .sort_values("Date")
            .tail(14)
        )
        hist_daily["Data_Type"] = "Past Actual Records"
        hist_daily = hist_daily.rename(columns={"Shortage_Liters": "Shortage_Value"})

        fcast_daily = (
            filtered_forecast_df.groupby("Forecast_Date", as_index=False)["Forecast_Shortage_Liters"]
            .sum()
            .sort_values("Forecast_Date")
            .rename(columns={"Forecast_Date": "Date", "Forecast_Shortage_Liters": "Shortage_Value"})
        )
        fcast_daily["Data_Type"] = "Next 7 Days (Forecast)"

        combined_trend = pd.concat(
            [hist_daily[["Date", "Shortage_Value", "Data_Type"]], fcast_daily[["Date", "Shortage_Value", "Data_Type"]]],
            ignore_index=True,
        ).rename(columns={"Shortage_Value": "Total Water Shortage (litres)", "Data_Type": "Record Type"})
        fig_hist_vs_fcast = px.line(
            combined_trend,
            x="Date",
            y="Total Water Shortage (litres)",
            color="Record Type",
            line_dash="Record Type",
            markers=True,
            color_discrete_map={
                "Past Actual Records": "#1d4ed8",
                "Next 7 Days (Forecast)": "#dc2626",
            },
            title="Past Actual Water Shortage (Last 14 Days) vs Expected Shortage (Next 7 Days)",
        )
        fig_hist_vs_fcast.update_layout(
            xaxis_title="Date",
            yaxis_title="Total Daily Shortage (litres)",
            legend_title="Series",
        )
        st.plotly_chart(fig_hist_vs_fcast, use_container_width=True)

        # 5. Seven-Day Forecast Table
        st.subheader("📅 Detailed 7-Day Water Shortage Forecast")
        forecast_display = pd.DataFrame({
            "Area": filtered_forecast_df["Locality"],
            "Forecast Date": filtered_forecast_df["Forecast_Date"].apply(format_readable_date),
            "Expected Water Demand (litres)": filtered_forecast_df["Forecast_Demand_Liters"],
            "Expected Available Water (litres)": filtered_forecast_df["Forecast_Available_Liters"],
            "Expected Water Shortage (litres)": filtered_forecast_df["Forecast_Shortage_Liters"],
            "Shortage Percentage": filtered_forecast_df["Forecast_Shortage_Percentage"],
            "Shortage Risk": filtered_forecast_df["Risk_Level"].apply(format_friendly_severity),
        })
        st.dataframe(
            forecast_display.style.apply(_highlight_risk, axis=1).format({
                "Expected Water Demand (litres)": "{:,.0f}",
                "Expected Available Water (litres)": "{:,.0f}",
                "Expected Water Shortage (litres)": "{:,.0f}",
                "Shortage Percentage": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # 6. CSV Download
        csv_export = forecast_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download 7-Day Forecast (CSV)",
            data=csv_export,
            file_name="JalTrace_7Day_Shortage_Forecast.csv",
            mime="text/csv",
        )

    # 7. Method & Limitations
    with st.expander("ℹ️ How This Forecast Works & Risk Levels", expanded=False):
        st.markdown(f"""
        **Simple, Transparent Method:**
        - Uses each area's past daily planned water demand and actual delivered water.
        - Requires at least **{MIN_HISTORY_DAYS}** days of past records per area.
        - Starts from the average of the most recent **{ROLLING_WINDOW_DAYS}** days and gently adjusts for any recent upward or downward trend (dampened to avoid overreacting to one unusual day).
        - Expected water shortage = expected demand minus expected available water (never shown as negative).

        **Shortage Risk Levels:**
        - **Immediate Attention Required:** Expected shortage of **{THRESHOLD_CRITICAL_PCT:.0f}%** or more.
        - **High Priority:** Expected shortage between **{THRESHOLD_HIGH_PCT:.0f}%** and **{THRESHOLD_CRITICAL_PCT:.0f}%**.
        - **Needs Attention:** Expected shortage between **{THRESHOLD_MODERATE_PCT:.0f}%** and **{THRESHOLD_HIGH_PCT:.0f}%**.
        - **Informational:** Expected shortage under **{THRESHOLD_MODERATE_PCT:.0f}%**.

        **Limitations:**
        - Estimates are based on recent delivery history only; they cannot predict sudden weather changes, festivals, tanker breakdowns, or pipeline faults.
        - Sample demonstration records are used unless you upload your own CSV file.
        """)

# --------------------------------------------------
# 12G. SMART WATER ALERT & RESPONSE CENTRE (R2 - REQ 6)
# --------------------------------------------------
elif page == "Alert & Response Centre":
    # Command-centre styling (compact, accessible, high-contrast operational theme)
    st.markdown("""
    <style>
    .jt-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0e7490 100%);
        color: #f8fafc;
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
    }
    .jt-hero h2 { margin: 0 0 0.25rem 0; font-size: 1.45rem; color: #ffffff; }
    .jt-hero p { margin: 0; font-size: 0.9rem; color: #cbd5e1; }
    .jt-pill {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
    }
    .jt-card {
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.4rem;
        border: 1px solid #e2e8f0;
        background: #ffffff;
    }
    .jt-meta { color: #475569; font-size: 0.82rem; margin-top: 0.25rem; }
    .jt-desc { color: #0f172a; font-size: 0.95rem; margin: 0.45rem 0 0.3rem 0; font-weight: 500; }
    .jt-action { color: #0c4a6e; font-size: 0.86rem; background: #f0f9ff; padding: 0.45rem 0.65rem; border-radius: 6px; border-left: 3px solid #0284c7; }
    </style>
    <div class="jt-hero">
        <h2>🚨 Smart Water Alert &amp; Response Centre</h2>
        <p>Live in-app command centre for automated water delivery alerts — tracks missed, short-volume, irregular, and forecasted shortages with a 2-minute generation target, clear response steps, and a complete action history.</p>
    </div>
    """, unsafe_allow_html=True)

    # Display one-shot feedback messages from previous action button press
    flash = st.session_state.pop("alert_flash_msg", None)
    if flash:
        kind, text = flash
        if kind == "success":
            st.success(text)
        elif kind == "error":
            st.error(text)
        else:
            st.info(text)

    # Top scan control & auto-refresh preference
    ctrl_l, ctrl_r = st.columns([2.2, 1.0])
    auto_scan_on = ctrl_l.checkbox(
        f"Auto-check for new issues every {AUTO_SCAN_INTERVAL_SECONDS} seconds (pause while typing remarks)",
        value=True,
        key="alert_auto_scan_enabled",
    )
    manual_scan_clicked = ctrl_r.button("🔄 Check for New Alerts Now", use_container_width=True, key="btn_manual_scan")

    if manual_scan_clicked:
        scan_result = run_alert_scan(
            alert_store,
            schedule_eval_df=schedule_eval_df,
            short_eval_df=short_volume_eval_df,
            irregular_eval_df=irregular_eval_df,
            forecast_df=forecast_df,
            detected_at=pd.Timestamp.now(),
            actor="ManualScan",
        )
        st.session_state["last_alert_scan_at"] = scan_result["scan_timestamp"]
        st.session_state["last_alert_scan_result"] = scan_result
        st.success(
            f"Check completed in {format_duration_friendly(scan_result['duration_ms'] / 1000.0)} — "
            f"**{scan_result['created_count']}** new alert(s) raised, "
            f"**{scan_result['duplicate_count']}** already-active alert(s) kept without duplicates."
        )

    def _render_alert_centre_body():
        # Run throttled auto-scan when the 30s fragment ticks
        if auto_scan_on and should_run_auto_scan(
            st.session_state.get("last_alert_scan_at"),
            interval_seconds=AUTO_SCAN_INTERVAL_SECONDS,
        ):
            _auto_res = run_alert_scan(
                alert_store,
                schedule_eval_df=schedule_eval_df,
                short_eval_df=short_volume_eval_df,
                irregular_eval_df=irregular_eval_df,
                forecast_df=forecast_df,
                detected_at=pd.Timestamp.now(),
                actor="AutoScanner",
            )
            st.session_state["last_alert_scan_at"] = _auto_res["scan_timestamp"]
            st.session_state["last_alert_scan_result"] = _auto_res

        last_scan_ts = st.session_state.get("last_alert_scan_at")
        last_scan_res = st.session_state.get("last_alert_scan_result") or {}
        last_dur_ms = last_scan_res.get("duration_ms")
        dur_label = format_duration_friendly(last_dur_ms / 1000.0) if last_dur_ms is not None else "Not yet run"
        info1, info2, info3 = st.columns(3)
        info1.caption(f"🕒 **Last Checked:** {format_ist_datetime(last_scan_ts, fallback='Not yet run')}")
        info2.caption(f"⚡ **Check Speed:** {dur_label}")
        info3.caption(f"🔁 **Auto-Check:** {'Active (every 30 seconds)' if auto_scan_on else 'Paused (manual only)'}")

        all_alerts = alert_store.list_alerts()
        kpis = compute_command_centre_kpis(all_alerts)

        # 6 Compact Command-Centre KPI Cards
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Active Alerts", kpis["total_active"])
        k2.metric("Immediate Attention", kpis["critical_active"])
        k3.metric("High Priority", kpis["high_active"])
        k4.metric("Awaiting Review", kpis["awaiting_ack"])
        k5.metric("Resolved", kpis["resolved"])
        k6.metric(
            "Raised Within 2 Min",
            f"{kpis['within_sla']}/{kpis['total_alerts']}",
            delta=f"{kpis['sla_compliance_pct']:.0f}% | avg {format_duration_friendly(kpis['avg_latency_seconds'])}",
            delta_color="normal" if kpis["all_within_sla"] else "inverse",
        )

        # Visual Analytics Row (friendly labels only)
        if all_alerts:
            flat_all = alerts_to_dataframe(all_alerts)
            flat_all["Priority Level"] = flat_all["Severity"].apply(format_friendly_severity)
            flat_all["Alert Status"] = flat_all["Status"].apply(format_friendly_status)
            flat_all["Issue Type"] = flat_all["Raw Type"].apply(format_friendly_alert_type)
            ch1, ch2 = st.columns(2)
            with ch1:
                sev_counts = (
                    flat_all.groupby(["Priority Level", "Alert Status"])
                    .size()
                    .reset_index(name="Number of Alerts")
                )
                fig_sev = px.bar(
                    sev_counts,
                    x="Priority Level",
                    y="Number of Alerts",
                    color="Priority Level",
                    barmode="stack",
                    category_orders={
                        "Priority Level": [
                            format_friendly_severity(SEVERITY_CRITICAL),
                            format_friendly_severity(SEVERITY_HIGH),
                            format_friendly_severity(SEVERITY_MODERATE),
                            format_friendly_severity(SEVERITY_LOW),
                        ]
                    },
                    color_discrete_map={
                        format_friendly_severity(SEVERITY_CRITICAL): "#dc2626",
                        format_friendly_severity(SEVERITY_HIGH): "#ea580c",
                        format_friendly_severity(SEVERITY_MODERATE): "#d97706",
                        format_friendly_severity(SEVERITY_LOW): "#16a34a",
                    },
                    title="Alerts by Priority Level",
                )
                fig_sev.update_layout(height=280, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
                st.plotly_chart(fig_sev, use_container_width=True)
            with ch2:
                type_counts = (
                    flat_all.groupby(["Issue Type", "Alert Status"])
                    .size()
                    .reset_index(name="Number of Alerts")
                )
                fig_type = px.bar(
                    type_counts,
                    x="Issue Type",
                    y="Number of Alerts",
                    color="Alert Status",
                    barmode="stack",
                    color_discrete_map={
                        format_friendly_status(STATUS_NEW): "#dc2626",
                        format_friendly_status(STATUS_ACKNOWLEDGED): "#d97706",
                        format_friendly_status(STATUS_ACTION_TAKEN): "#0284c7",
                        format_friendly_status(STATUS_RESOLVED): "#16a34a",
                    },
                    title="Alerts by Issue Type and Status",
                )
                fig_type.update_layout(height=280, margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig_type, use_container_width=True)

        st.divider()

        # Filter & Search Toolbar (human-friendly labels, internal values retained behind the scenes)
        st.subheader("🔎 Filter & Search Alerts")
        avail_locs = sorted({str(a["locality"]) for a in all_alerts})
        avail_types = [ALERT_TYPE_MISSED, ALERT_TYPE_SHORT_VOLUME, ALERT_TYPE_IRREGULAR, ALERT_TYPE_FORECAST]
        avail_sevs = [SEVERITY_CRITICAL, SEVERITY_HIGH, SEVERITY_MODERATE, SEVERITY_LOW]
        avail_stats = [STATUS_NEW, STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN, STATUS_RESOLVED]

        fc1, fc2, fc3, fc4 = st.columns(4)
        f_locs = fc1.multiselect("Area", avail_locs, default=[], placeholder="All areas", key="af_loc")
        f_types = fc2.multiselect(
            "Issue Type",
            avail_types,
            default=[],
            format_func=format_friendly_alert_type,
            placeholder="All issue types",
            key="af_type",
        )
        f_sevs = fc3.multiselect(
            "Priority Level",
            avail_sevs,
            default=[],
            format_func=format_friendly_severity,
            placeholder="All priorities",
            key="af_sev",
        )
        f_stats = fc4.multiselect(
            "Status",
            avail_stats,
            default=[STATUS_NEW, STATUS_ACKNOWLEDGED, STATUS_ACTION_TAKEN],
            format_func=format_friendly_status,
            placeholder="All statuses",
            key="af_status",
        )

        sc1, sc2, sc3 = st.columns([2.2, 1.3, 0.8])
        search_q = sc1.text_input(
            "Search by Alert Reference or Details",
            value="",
            placeholder="e.g. Hill Top, missed delivery, or Alert Reference...",
            key="af_search",
        )
        officer_name = sc2.text_input(
            "Updated By (Demo Operator Name)",
            value="Water Supply Desk",
            help="No login is configured in this prototype; actions are recorded as Demo Operator entries.",
            key="af_officer",
        )
        max_show_opt = sc3.selectbox("Alerts per View", ["15", "25", "50", "All"], index=0, key="af_limit")

        matching_alerts = filter_alerts(
            all_alerts,
            localities=f_locs or None,
            alert_types=f_types or None,
            severities=f_sevs or None,
            statuses=f_stats or None,
            search_query=search_q,
        )

        if matching_alerts:
            export_df = pd.DataFrame([
                {
                    "Alert Reference": a["alert_id"],
                    "Area": a["locality"],
                    "Issue Type": format_friendly_alert_type(a["alert_type"]),
                    "Priority Level": format_friendly_severity(a["severity"]),
                    "Current Status": format_friendly_status(a["status"]),
                    "Summary": a["description"],
                    "Recommended Action": a["recommended_action"],
                    "Detected On (IST)": format_ist_datetime(a["detected_at"]),
                    "Alert Created (IST)": format_ist_datetime(a["created_at"]),
                    "Response Time": format_duration_friendly(a["latency_seconds"]),
                    "Met 2-Minute Target": "Yes" if a["within_sla"] else "No",
                    "Official's Remarks": format_friendly_remarks(a.get("response_remarks")) if a.get("response_remarks") else "",
                }
                for a in matching_alerts
            ])
            st.download_button(
                "📥 Download Filtered Alerts (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="JalTrace_Alerts_Report.csv",
                mime="text/csv",
                key="btn_export_alerts",
            )

        if not matching_alerts:
            st.info("No alerts match the selected filters.")
        else:
            limit_n = len(matching_alerts) if max_show_opt == "All" else int(max_show_opt)
            shown_alerts = matching_alerts[:limit_n]
            st.caption(
                f"Showing **{len(shown_alerts)}** of **{len(matching_alerts)}** matching alert(s) "
                "(highest priority and most recent first)."
            )

            sev_palette = {
                SEVERITY_CRITICAL: ("#dc2626", "#fee2e2", "#991b1b"),
                SEVERITY_HIGH: ("#ea580c", "#ffedd5", "#9a3412"),
                SEVERITY_MODERATE: ("#d97706", "#fef3c7", "#92400e"),
                SEVERITY_LOW: ("#16a34a", "#dcfce7", "#166534"),
            }
            status_palette = {
                STATUS_NEW: ("#dbeafe", "#1e40af"),
                STATUS_ACKNOWLEDGED: ("#fef3c7", "#92400e"),
                STATUS_ACTION_TAKEN: ("#e0f2fe", "#075985"),
                STATUS_RESOLVED: ("#dcfce7", "#166534"),
            }

            for alert in shown_alerts:
                aid = alert["alert_id"]
                sev = alert["severity"]
                status = alert["status"]
                border_c, badge_bg, badge_fg = sev_palette.get(sev, ("#64748b", "#f1f5f9", "#334155"))
                st_bg, st_fg = status_palette.get(status, ("#f1f5f9", "#334155"))
                sla_badge = (
                    '<span class="jt-pill" style="background:#dcfce7;color:#166534;">Within 2-Min Target</span>'
                    if alert["within_sla"]
                    else '<span class="jt-pill" style="background:#fee2e2;color:#991b1b;">Exceeded 2-Min Target</span>'
                )
                sev_label = format_friendly_severity(sev)
                status_label = format_friendly_status(status)
                type_label = format_friendly_alert_type(alert["alert_type"])
                latest_rem = alert.get("response_remarks")
                rem_html = (
                    f" | <strong>Official's Remarks:</strong> {html.escape(format_friendly_remarks(latest_rem))}"
                    if latest_rem
                    else ""
                )

                st.markdown(
                    f'<div class="jt-card" style="border-left: 5px solid {border_c};">'
                    f'  <div>'
                    f'    <span class="jt-pill" style="background:{badge_bg};color:{badge_fg};">{html.escape(sev_label)}</span>'
                    f'    <span class="jt-pill" style="background:{st_bg};color:{st_fg};">{html.escape(status_label)}</span>'
                    f'    <span class="jt-pill" style="background:#f1f5f9;color:#334155;">{html.escape(type_label)}</span>'
                    f'    {sla_badge}'
                    f'    <strong style="color:#0e7490;">{html.escape(str(alert["locality"]))}</strong>'
                    f'    <span style="color:#64748b;font-size:0.8rem;"> (Ref: {html.escape(aid)})</span>'
                    f'  </div>'
                    f'  <div class="jt-desc">{html.escape(str(alert["description"]))}</div>'
                    f'  <div class="jt-action"><strong>Recommended Action:</strong> {html.escape(str(alert["recommended_action"]))}</div>'
                    f'  <div class="jt-meta">'
                    f'    <strong>Detected:</strong> {html.escape(format_ist_datetime(alert["detected_at"]))} | '
                    f'    <strong>Alert Raised:</strong> {html.escape(format_ist_datetime(alert["created_at"]))} | '
                    f'    <strong>Generation Time:</strong> {html.escape(format_duration_friendly(alert["latency_seconds"]))}'
                    f'    {rem_html}'
                    f'  </div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                exp_ev, exp_aud, exp_resp = st.columns([1, 1.15, 1.25])
                with exp_ev:
                    with st.expander("📋 Supporting Details", expanded=False):
                        ev_items = format_evidence_items(alert["evidence"], locality=alert["locality"])
                        if ev_items:
                            for label, val in ev_items:
                                st.markdown(f"- **{label}:** {val}")
                        else:
                            st.caption("No additional details recorded.")
                with exp_aud:
                    with st.expander("📜 Action History", expanded=False):
                        history = alert_store.get_audit_history(aid)
                        hist_df = format_audit_history_df(history)
                        if not hist_df.empty:
                            st.dataframe(hist_df, use_container_width=True, hide_index=True)
                        else:
                            st.caption("No history recorded yet.")
                with exp_resp:
                    if status == STATUS_RESOLVED:
                        st.success(f"✓ Resolved on {format_ist_datetime(alert['resolved_at'])}")
                    else:
                        with st.expander("🛠️ Update Status / Respond", expanded=False):
                            actor_clean = officer_name.strip() or "Water Supply Desk"
                            if status == STATUS_NEW:
                                with st.form(key=f"form_ack_{aid}", clear_on_submit=True):
                                    ack_rem = st.text_input("Acknowledgement remarks (optional)", key=f"ack_rem_{aid}")
                                    if st.form_submit_button("✅ Acknowledge Alert", use_container_width=True):
                                        try:
                                            acknowledge_alert_action(alert_store, aid, actor=actor_clean, remarks=ack_rem)
                                            st.session_state["alert_flash_msg"] = ("success", f"Alert for {alert['locality']} ({aid}) has been acknowledged.")
                                            st.rerun()
                                        except Exception as err:
                                            st.error(f"Could not acknowledge this alert: {err}")

                            with st.form(key=f"form_act_{aid}", clear_on_submit=True):
                                act_rem = st.text_input("What action was taken? (required)", key=f"act_rem_{aid}")
                                if st.form_submit_button("🚒 Record Action Taken", use_container_width=True):
                                    try:
                                        record_alert_action(alert_store, aid, remarks=act_rem, actor=actor_clean)
                                        st.session_state["alert_flash_msg"] = ("success", f"Action recorded for {alert['locality']} ({aid}).")
                                        st.rerun()
                                    except Exception as err:
                                        st.error(f"Could not record action: {err}")

                            with st.form(key=f"form_res_{aid}", clear_on_submit=True):
                                res_rem = st.text_input("How was this issue resolved? (required)", key=f"res_rem_{aid}")
                                if st.form_submit_button("🏁 Mark as Resolved", use_container_width=True):
                                    try:
                                        resolve_alert_action(alert_store, aid, remarks=res_rem, actor=actor_clean)
                                        st.session_state["alert_flash_msg"] = ("success", f"Alert for {alert['locality']} ({aid}) has been marked as resolved.")
                                        st.rerun()
                                    except Exception as err:
                                        st.error(f"Could not resolve this alert: {err}")

        st.divider()
        st.caption(
            f"**2-Minute Target & Scope:** Alerts are targeted to be generated within **{ALERT_SLA_SECONDS:.0f} seconds** "
            f"(average: **{format_duration_friendly(kpis['avg_latency_seconds'])}**, "
            f"longest: **{format_duration_friendly(kpis['max_latency_seconds'])}**). "
            "All times above are displayed in **Indian Standard Time (IST)** while stored safely in UTC. "
            "This prototype stores in-app alerts only; email, SMS, and mobile push notifications are not configured. "
            "User login is not enabled, so actions are labeled honestly as System or Demo Operator."
        )

    if auto_scan_on:
        @st.fragment(run_every=AUTO_SCAN_INTERVAL_SECONDS)
        def _auto_refreshing_alert_centre():
            _render_alert_centre_body()

        _auto_refreshing_alert_centre()
    else:
        _render_alert_centre_body()

# --------------------------------------------------
# 12H. R1 – DELIVERY LOGGING (QR & CONFIRMATION)
# --------------------------------------------------
elif page == "Delivery Logging (QR)":
    render_r1_delivery_logging_page(
        current_user=current_user,
        security_store=security_store,
        rate_limiter=rate_limiter,
    )

# --------------------------------------------------
# 12I. R3 – FAIR ALLOCATION DASHBOARD
# --------------------------------------------------
elif page == "Fair Allocation Dashboard (R3)":
    render_r3_fair_allocation_page(
        supply_df=df,
        selected_localities=selected_localities,
        current_user=current_user,
        security_store=security_store,
        rate_limiter=rate_limiter,
        lang=lang,
    )

# --------------------------------------------------
# 12J. R4 – SECURITY, RBAC & AUDIT CENTRE
# --------------------------------------------------
elif page == "Security & Audit Centre (R4)":
    render_r4_security_page(
        current_user=current_user,
        security_store=security_store,
        rate_limiter=rate_limiter,
        lang=lang,
    )

# --------------------------------------------------
# 13. ABOUT PROJECT
# --------------------------------------------------
elif page == "About JalTrace AI":
    st.subheader("💧 About JalTrace AI")
    st.markdown("""\n    **JalTrace AI** is a community water distribution intelligence prototype designed to identify shortages, irregular deliveries, delays, and recurring distribution anomalies.

    ### Problem
    Communities may experience uneven water distribution, delayed deliveries, and recurring shortages. These problems can be difficult to identify when supply records are spread across multiple locations.

    ### Our Solution
    JalTrace AI analyzes water supply records and provides:
    - Water supply monitoring
    - Shortage identification
    - Locality shortage ranking
    - Delivery delay analysis
    - Machine learning anomaly detection
    - AI-based verification recommendations

    ### Technology Stack
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Plotly
    - Scikit-learn
    - Isolation Forest

    ### Responsible AI
    An anomaly does not prove theft, leakage, or misconduct. JalTrace AI provides signals for human verification and decision-making. It does not automatically accuse individuals or organizations.

    The default dashboard uses simulated data for demonstration.
    """)

# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------
st.divider()
st.caption("JalTrace AI | AI for Bharat | Community Water Intelligence Prototype")


# --------------------------------------------------
# 15. AI-POWERED SHORTAGE INSIGHTS
# --------------------------------------------------

if page == "AI Shortage Insights":

    st.title("🤖 AI-Powered Shortage Insights")
    st.caption(
        "Plain-language explanations of water shortages and arrival delays by area, "
        "with practical follow-up steps. Fulfillment means the percentage of planned water actually delivered."
    )

    if df.empty:
        st.warning("No water supply records available.")
    else:
        insights = (
            df.groupby("Locality")
            .agg(
                Planned=("Planned_Liters", "sum"),
                Delivered=("Delivered_Liters", "sum"),
                Avg_Delay=("Delay_Minutes", "mean"),
                Total_Shortage=("Shortage_Liters", "sum")
            )
            .reset_index()
        )

        insights["Fulfillment"] = (
            insights["Delivered"] / insights["Planned"].replace(0, np.nan) * 100
        ).fillna(0)

        insights = insights.sort_values("Fulfillment", ascending=True)

        st.subheader("📍 Area Risk Summary")

        for _, row in insights.iterrows():

            locality = row["Locality"]
            fulfillment = row["Fulfillment"]
            shortage = row["Total_Shortage"]
            delay = row["Avg_Delay"]

            if fulfillment < 70:
                risk = f"🔴 {format_friendly_severity('Critical')}"
                explanation = (
                    f"Only {fulfillment:.1f}% of the planned water was delivered, leaving a shortage of "
                    f"{shortage:,.0f} litres with deliveries arriving about {delay:.0f} minutes late on average."
                )
                action = "Prioritize water supply to this area and verify recent tanker deliveries immediately."

            elif fulfillment < 90:
                risk = f"🟠 {format_friendly_severity('Moderate')}"
                explanation = (
                    f"Delivered water is below target ({fulfillment:.1f}% received), with a total shortage of "
                    f"{shortage:,.0f} litres and an average delay of {delay:.0f} minutes."
                )
                action = "Review the delivery schedule and arrange additional water supply if needed."

            else:
                risk = f"🟢 {format_friendly_severity('Low')}"
                explanation = (
                    f"Water supply is close to the planned amount ({fulfillment:.1f}% received). "
                    f"Average arrival delay is {delay:.0f} minutes."
                )
                action = "Continue routine monitoring for this area."

            with st.expander(f"{risk} — {locality}", expanded=(fulfillment < 70)):

                col1, col2, col3 = st.columns(3)

                col1.metric("Water Fulfillment", f"{fulfillment:.1f}%")
                col2.metric("Total Water Shortage", f"{shortage:,.0f} litres")
                col3.metric("Average Delay", f"{delay:.0f} minutes")

                st.markdown("### 🔍 What This Means")
                st.write(explanation)

                st.markdown("### 📌 Suggested Next Step")
                st.info(action)

        st.divider()

        st.subheader("🏆 Areas Needing Most Attention")

        top_risk = insights.head(5)
        top_risk_display = pd.DataFrame({
            "Area": top_risk["Locality"],
            "Planned Water (litres)": top_risk["Planned"],
            "Delivered Water (litres)": top_risk["Delivered"],
            "Total Water Shortage (litres)": top_risk["Total_Shortage"],
            "Fulfillment (%)": top_risk["Fulfillment"],
            "Average Delay (minutes)": top_risk["Avg_Delay"],
        })

        st.dataframe(
            top_risk_display.style.format({
                "Planned Water (litres)": "{:,.0f}",
                "Delivered Water (litres)": "{:,.0f}",
                "Total Water Shortage (litres)": "{:,.0f}",
                "Fulfillment (%)": "{:.1f}%",
                "Average Delay (minutes)": "{:.0f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "These insights use simple, transparent shortage thresholds based on recorded delivery data "
            "(below 70% = immediate attention, 70–89% = needs attention, 90% and above = informational). "
            "They are signals for human review, not proof of leakage, theft, or misconduct."
        )

# --------------------------------------------------
# 16. HISTORICAL TREND ANALYSIS
# --------------------------------------------------

if page == "Historical Trend Analysis":

    st.title("📈 Historical Trend Analysis")
    st.caption(
        "Shows how water deliveries and shortages changed over time. "
        "Fulfillment (%) is the share of planned water that was actually delivered."
    )

    # Convert Date column to datetime
    trend_df = df.copy()
    trend_df["Date"] = pd.to_datetime(trend_df["Date"])

    # Daily aggregation
    daily = (
        trend_df.groupby("Date")
        .agg(
            Planned=("Planned_Liters", "sum"),
            Delivered=("Delivered_Liters", "sum"),
            Shortage=("Shortage_Liters", "sum")
        )
        .reset_index()
        .sort_values("Date")
    )

    # Calculate fulfillment percentage
    daily["Fulfillment"] = (
        daily["Delivered"] / daily["Planned"].replace(0, np.nan) * 100
    ).fillna(0)

    daily_display = daily.rename(columns={
        "Date": "Delivery Date",
        "Planned": "Planned Water (litres)",
        "Delivered": "Delivered Water (litres)",
        "Shortage": "Total Water Shortage (litres)",
        "Fulfillment": "Water Fulfillment (%)",
    })

    st.subheader("📊 Daily Water Supply Fulfillment")

    # Fulfillment trend
    fig1 = px.line(
        daily_display,
        x="Delivery Date",
        y="Water Fulfillment (%)",
        markers=True,
        hover_data={
            "Planned Water (litres)": ":,.0f",
            "Delivered Water (litres)": ":,.0f",
            "Water Fulfillment (%)": ":.1f",
        },
        title="Share of Planned Water Delivered Each Day (%)",
    )

    fig1.update_layout(
        yaxis_title="Water Fulfillment (%)",
        xaxis_title="Delivery Date",
        xaxis_tickformat="%d %b %Y",
    )

    st.plotly_chart(fig1, use_container_width=True)

    # Shortage trend
    st.subheader("🚰 Daily Water Shortage Over Time")

    fig2 = px.area(
        daily_display,
        x="Delivery Date",
        y="Total Water Shortage (litres)",
        hover_data={
            "Total Water Shortage (litres)": ":,.0f",
            "Planned Water (litres)": ":,.0f",
            "Delivered Water (litres)": ":,.0f",
        },
        title="Total Daily Water Shortage Across All Areas (litres)",
    )

    fig2.update_layout(
        yaxis_title="Water Shortage (litres)",
        xaxis_title="Delivery Date",
        xaxis_tickformat="%d %b %Y",
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Locality comparison
    st.subheader("📍 Daily Fulfillment Comparison by Area")

    locality_trend = (
        trend_df.groupby(["Date", "Locality"])
        .agg(
            Planned=("Planned_Liters", "sum"),
            Delivered=("Delivered_Liters", "sum")
        )
        .reset_index()
    )

    locality_trend["Fulfillment"] = (
        locality_trend["Delivered"]
        / locality_trend["Planned"].replace(0, np.nan)
        * 100
    ).fillna(0)

    loc_trend_display = locality_trend.rename(columns={
        "Date": "Delivery Date",
        "Locality": "Area",
        "Fulfillment": "Water Fulfillment (%)",
    })

    fig3 = px.line(
        loc_trend_display,
        x="Delivery Date",
        y="Water Fulfillment (%)",
        color="Area",
        markers=True,
        hover_data={"Water Fulfillment (%)": ":.1f"},
        title="Daily Water Fulfillment Trend for Each Area (%)",
    )

    fig3.update_layout(
        yaxis_title="Water Fulfillment (%)",
        xaxis_title="Delivery Date",
        xaxis_tickformat="%d %b %Y",
        legend_title="Area",
    )

    st.plotly_chart(fig3, use_container_width=True)

    # Trend summary
    st.subheader("🧠 Overall Trend Summary")

    if len(daily) >= 2:

        first_date_label = format_readable_date(daily.iloc[0]["Date"])
        last_date_label = format_readable_date(daily.iloc[-1]["Date"])
        first_fulfillment = daily.iloc[0]["Fulfillment"]
        last_fulfillment = daily.iloc[-1]["Fulfillment"]

        change = last_fulfillment - first_fulfillment

        col1, col2, col3 = st.columns(3)

        col1.metric(
            f"Starting Day ({first_date_label})",
            f"{first_fulfillment:.1f}%"
        )

        col2.metric(
            f"Most Recent Day ({last_date_label})",
            f"{last_fulfillment:.1f}%"
        )

        col3.metric(
            "Overall Change",
            f"{change:+.1f} percentage points",
            delta=f"{change:+.1f}%"
        )

        if change > 1:
            st.success("Overall water delivery fulfillment improved across this period.")

        elif change < -1:
            st.warning("Overall water delivery fulfillment declined. Further review may be needed.")

        else:
            st.info("Overall water delivery fulfillment remained relatively steady.")

    st.caption(
        "These trends summarize recorded delivery data only and do not independently confirm "
        "the cause of a shortage."
    )

# --------------------------------------------------
# 17. COMMUNITY WATER SHORTAGE REPORTING
# --------------------------------------------------

if page == "Community Water Reports":

    st.title("💧 Community Water Shortage Reporting")
    st.caption("Allow residents to report water supply problems or delayed deliveries in their area")

    # Initialize reports in session memory
    if "community_reports" not in st.session_state:
        st.session_state.community_reports = []

    locality_options = sorted(df["Locality"].dropna().unique().tolist())

    def _format_community_severity(val):
        mapped = "Moderate" if str(val).strip() == "Medium" else val
        return format_friendly_severity(mapped)

    st.subheader("📝 Submit a Water Shortage Report")

    with st.form("water_report_form"):

        locality = st.selectbox(
            "Select your area",
            locality_options
        )

        days_without_water = st.number_input(
            "Days without proper water supply",
            min_value=0,
            max_value=30,
            value=1
        )

        severity = st.selectbox(
            "How urgent is the shortage?",
            ["Low", "Medium", "High", "Critical"],
            format_func=_format_community_severity,
        )

        description = st.text_area(
            "Describe the water problem",
            placeholder="Explain the shortage, low pressure, or delivery delay..."
        )

        submitted = st.form_submit_button("🚨 Submit Report")

        if submitted:

            # Preserve UTC timestamp in stored record; convert to IST strictly for display
            report = {
                "Report ID": len(st.session_state.community_reports) + 1,
                "Locality": locality,
                "Days Without Water": days_without_water,
                "Severity": severity,
                "Description": description,
                "Reported At": pd.Timestamp.now(tz="UTC").isoformat(),
            }

            st.session_state.community_reports.append(report)

            st.success("Your water shortage report has been submitted successfully!")

    st.divider()

    st.subheader("📋 Community Submitted Reports")

    reports = st.session_state.community_reports

    if reports:

        reports_df = pd.DataFrame(reports)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Reports", len(reports))

        col2.metric(
            "Urgent & High-Priority Reports",
            len(reports_df[
                reports_df["Severity"].isin(["High", "Critical"])
            ])
        )

        col3.metric(
            "Areas Reported",
            reports_df["Locality"].nunique()
        )

        st.subheader("🚩 Number of Reports by Area")

        locality_counts = (
            reports_df.groupby("Locality")
            .size()
            .reset_index(name="Number of Reports")
            .sort_values("Number of Reports", ascending=False)
            .rename(columns={"Locality": "Area"})
        )

        fig_rep = px.bar(
            locality_counts,
            x="Area",
            y="Number of Reports",
            color="Number of Reports",
            color_continuous_scale="Blues",
            title="Community Shortage Reports by Area",
        )
        fig_rep.update_layout(
            xaxis_title="Area",
            yaxis_title="Number of Reports",
            yaxis=dict(dtick=1),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_rep, use_container_width=True)

        st.subheader("📄 All Submitted Reports")

        reports_display = pd.DataFrame({
            "Report Number": reports_df["Report ID"],
            "Area": reports_df["Locality"],
            "Days Without Proper Water": reports_df["Days Without Water"].apply(
                lambda d: f"{int(d)} day" if int(d) == 1 else f"{int(d)} days"
            ),
            "Urgency Level": reports_df["Severity"].apply(_format_community_severity),
            "Description": reports_df["Description"].replace("", "No description provided."),
            "Reported On (IST)": reports_df["Reported At"].apply(format_ist_datetime),
            "Review Status": "Pending Verification",
        })

        st.dataframe(
            reports_display,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No community reports submitted yet. "
            "Use the form above to report a water shortage."
        )

    st.caption(
        "Community reports are resident-submitted entries held in this demo session "
        "and must be verified by local staff before official action is taken. "
        "All times are displayed in Indian Standard Time (IST)."
    )

# --------------------------------------------------
# 18. SMART PRIORITY RECOMMENDATIONS
# --------------------------------------------------

if page == "Smart Priority Recommendations":

    st.title("🎯 Smart Priority Recommendations")
    st.caption(
        "Combines water supply records and community reports to help officials decide "
        "which areas should receive attention first."
    )

    with st.expander("ℹ️ How Priority Scores Are Calculated", expanded=False):
        st.markdown("""
        Each area receives a **Priority Score from 0 to 100** (higher means more urgent):
        - **45%** — Water supply shortfall (how much planned water was not delivered)
        - **25%** — Number of community shortage reports
        - **20%** — Urgency reported by residents
        - **10%** — Average days without proper water reported by residents

        **Priority Level Guide:**
        - **Immediate Attention Required (70–100):** Urgent review and water supply verification needed
        - **High Priority (45–69):** Prioritize upcoming water delivery and check community reports
        - **Needs Attention (25–44):** Watch delivery schedules closely for recurring shortages
        - **Informational (0–24):** Continue routine monitoring
        """)

    # Supply data summary
    priority_df = (
        df.groupby("Locality")
        .agg(
            Planned=("Planned_Liters", "sum"),
            Delivered=("Delivered_Liters", "sum"),
            Shortage=("Shortage_Liters", "sum"),
            Avg_Delay=("Delay_Minutes", "mean")
        )
        .reset_index()
    )

    priority_df["Fulfillment"] = (
        priority_df["Delivered"]
        / priority_df["Planned"].replace(0, np.nan)
        * 100
    ).fillna(0).clip(upper=100)

    priority_df["Supply_Risk"] = (
        100 - priority_df["Fulfillment"]
    ).clip(lower=0, upper=100)

    # Initialize complaint metrics
    priority_df["Report_Count"] = 0
    priority_df["Severity_Score"] = 0
    priority_df["Days_Score"] = 0

    # Add community reports if available
    if "community_reports" in st.session_state and st.session_state.community_reports:

        reports_df = pd.DataFrame(st.session_state.community_reports)

        severity_mapping = {
            "Low": 1,
            "Medium": 2,
            "High": 3,
            "Critical": 4
        }

        reports_df["Severity_Value"] = (
            reports_df["Severity"].map(severity_mapping).fillna(1)
        )

        report_summary = (
            reports_df.groupby("Locality")
            .agg(
                Report_Count=("Locality", "size"),
                Severity_Score=("Severity_Value", "mean"),
                Days_Score=("Days Without Water", "mean")
            )
            .reset_index()
        )

        priority_df = priority_df.merge(
            report_summary,
            on="Locality",
            how="left",
            suffixes=("", "_Report")
        )

        priority_df["Report_Count"] = (
            priority_df["Report_Count_Report"].fillna(0)
        )

        priority_df["Severity_Score"] = (
            priority_df["Severity_Score_Report"].fillna(0)
        )

        priority_df["Days_Score"] = (
            priority_df["Days_Score_Report"].fillna(0)
        )

        priority_df = priority_df.drop(
            columns=[
                "Report_Count_Report",
                "Severity_Score_Report",
                "Days_Score_Report"
            ]
        )

    # Normalize complaint volume
    max_reports = priority_df["Report_Count"].max()

    if max_reports > 0:
        priority_df["Complaint_Risk"] = (
            priority_df["Report_Count"] / max_reports * 100
        )
    else:
        priority_df["Complaint_Risk"] = 0

    # Normalize complaint severity (1-4 scale)
    priority_df["Severity_Risk"] = (
        priority_df["Severity_Score"] / 4 * 100
    )

    # Normalize reported days without proper water (max 30)
    priority_df["Days_Risk"] = (
        priority_df["Days_Score"].clip(upper=30) / 30 * 100
    )

    # Calculate combined priority score
    priority_df["Priority_Score"] = (
        priority_df["Supply_Risk"] * 0.45
        + priority_df["Complaint_Risk"] * 0.25
        + priority_df["Severity_Risk"] * 0.20
        + priority_df["Days_Risk"] * 0.10
    )

    # Sort highest priority first
    priority_df = priority_df.sort_values(
        "Priority_Score", ascending=False
    ).reset_index(drop=True)

    # Assign priority category
    def classify_priority(score):
        if score >= 70:
            return "Critical"
        elif score >= 45:
            return "High"
        elif score >= 25:
            return "Medium"
        else:
            return "Low"

    priority_df["Priority_Level"] = (
        priority_df["Priority_Score"].apply(classify_priority)
    )

    def _friendly_priority(level):
        mapped = "Moderate" if level == "Medium" else level
        return format_friendly_severity(mapped)

    priority_display = pd.DataFrame({
        "Area": priority_df["Locality"],
        "Priority Score (out of 100)": priority_df["Priority_Score"],
        "Priority Level": priority_df["Priority_Level"].apply(_friendly_priority),
        "Fulfillment (%)": priority_df["Fulfillment"],
        "Water Shortage (litres)": priority_df["Shortage"],
        "Community Reports": priority_df["Report_Count"].astype(int),
        "Average Delay (minutes)": priority_df["Avg_Delay"],
    })

    # Dashboard metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Highest Priority Score",
        f"{priority_df['Priority_Score'].max():.1f} / 100"
    )

    col2.metric(
        "Areas Reviewed",
        len(priority_df)
    )

    col3.metric(
        "Community Reports Included",
        int(priority_df["Report_Count"].sum())
    )

    st.divider()

    # Priority chart
    st.subheader("📊 Priority Score Ranking by Area")

    fig = px.bar(
        priority_display,
        x="Area",
        y="Priority Score (out of 100)",
        color="Priority Level",
        title="Recommended Water-Response Priority by Area",
        color_discrete_map={
            _friendly_priority("Critical"): "#dc2626",
            _friendly_priority("High"): "#ea580c",
            _friendly_priority("Medium"): "#d97706",
            _friendly_priority("Low"): "#16a34a",
        },
        hover_data={
            "Priority Score (out of 100)": ":.1f",
            "Fulfillment (%)": ":.1f",
            "Community Reports": True,
            "Water Shortage (litres)": ":,.0f",
            "Average Delay (minutes)": ":.0f",
        },
    )

    fig.update_layout(
        yaxis_title="Priority Score (0 = Lowest, 100 = Most Urgent)",
        xaxis_title="Area",
        yaxis_range=[0, 100],
        legend_title="Priority Level",
    )

    st.plotly_chart(fig, use_container_width=True)

    # Priority table
    st.subheader("🏆 Priority Action List")

    st.dataframe(
        priority_display.style.format({
            "Priority Score (out of 100)": "{:.1f}",
            "Fulfillment (%)": "{:.1f}%",
            "Water Shortage (litres)": "{:,.0f}",
            "Average Delay (minutes)": "{:.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Recommendations
    st.subheader("💡 Recommended Next Steps")

    for _, row in priority_df.iterrows():

        locality = row["Locality"]
        score = row["Priority_Score"]
        level = row["Priority_Level"]
        friendly_level = _friendly_priority(level)
        fulfillment = row["Fulfillment"]
        reports = row["Report_Count"]
        shortage = row["Shortage"]
        delay = row["Avg_Delay"]

        if level == "Critical":
            action = "Arrange an urgent supply review, verify tanker deliveries, and investigate the reported shortage."

        elif level == "High":
            action = "Prioritize the next water delivery and verify recent community reports."

        elif level == "Medium":
            action = "Watch delivery schedules closely and check whether the shortage is repeating."

        else:
            action = "Continue routine monitoring and maintain the planned supply schedule."

        with st.expander(
            f"{friendly_level} — {locality} | Priority Score: {score:.1f} / 100"
        ):

            st.write(f"**Water Fulfillment:** {fulfillment:.1f}%")
            st.write(f"**Total Water Shortage:** {shortage:,.0f} litres")
            st.write(f"**Average Delivery Delay:** {delay:.0f} minutes")
            st.write(f"**Community Reports:** {int(reports)}")
            st.info(action)

    st.caption(
        "Priority scores are simple, rule-based planning estimates designed to support human decisions. "
        "Community reports and sample records may be incomplete or unverified. "
        "Scores do not prove leakage, theft, or misconduct."
    )