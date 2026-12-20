"""Streamlit UI for R1 – Delivery Logging (HackWithAditya 2026 Phase-2).

All database access, QR encoding/decoding, validation, and overdue logic live in
`delivery_logging.py` and `qr_utils.py`. This module handles presentation only
and reuses `ui_formatters.py` for consistent Indian Standard Time (IST) display.
"""

from datetime import timedelta
from typing import Optional
import pandas as pd
import streamlit as st

from delivery_logging import (
    DEFAULT_R1_DB_PATH,
    OVERDUE_THRESHOLD_SECONDS,
    STATUS_CONFIRMED,
    STATUS_OVERDUE,
    STATUS_PENDING,
    DeliveryLogStore,
    compute_r1_kpis,
    format_r1_status,
    get_area_history_summary,
    get_household_history_summary,
    utc_now,
)
from qr_utils import decode_and_parse_qr, generate_qr_png_bytes
from ui_formatters import format_duration_friendly, format_ist_datetime, format_liters


def _get_store(db_path: str = DEFAULT_R1_DB_PATH) -> DeliveryLogStore:
    """Return a persistent R1 DeliveryLogStore using the isolated R1 database."""
    return DeliveryLogStore(db_path=db_path, seed_demo_households=True)


def _format_sensor_value(val: Optional[float]) -> str:
    return format_liters(val) if val is not None else "Not attached"


def _format_variance(val: Optional[float]) -> str:
    if val is None:
        return "—"
    if val == 0:
        return "Exact match (0 litres)"
    sign = "higher" if val > 0 else "lower"
    return f"{abs(val):,.0f} litres {sign}"


def _highlight_r1_status(row):
    status = row.get("Delivery Status", "")
    if status == "Confirmed":
        return ["background-color: #dcfce7; color: #166534; font-weight: 600;"] * len(row)
    if status == "Unconfirmed / Overdue":
        return ["background-color: #fde8e8; color: #9b1c1c; font-weight: 600;"] * len(row)
    if status == "Pending Confirmation":
        return ["background-color: #fef3c7; color: #92400e;"] * len(row)
    return [""] * len(row)


def render_r1_delivery_logging_page(
    db_path: str = DEFAULT_R1_DB_PATH,
    current_user: dict = None,
    security_store=None,
    rate_limiter=None,
) -> None:
    """Render the R1 Delivery Logging page scoped by R4 role permissions."""
    store = _get_store(db_path)
    role = (current_user or {}).get("role", "admin")

    st.subheader("🚚 Tanker Delivery Logging (QR & One-Tap Confirmation)")
    st.caption(
        "Log water tanker deliveries by scanning a drop-point QR code, attach an optional "
        "flow sensor reading, collect one-tap resident confirmations, and track delivery "
        "history per area and per household."
    )

    # Controlled demo time simulation (never mutates stored delivery timestamps!)
    sim_col1, sim_col2 = st.columns([2.2, 1.4])
    simulate_overdue = sim_col1.checkbox(
        "Demo: Simulate 2 hours 15 minutes elapsed (to test automatic Unconfirmed / Overdue flagging without changing stored timestamps)",
        value=False,
        key="r1_simulate_overdue",
    )
    if simulate_overdue:
        sim_ref_time = utc_now() + timedelta(hours=2, minutes=15)
        sim_col2.warning(f"Simulated clock: {format_ist_datetime(sim_ref_time)}")
    else:
        sim_ref_time = utc_now()
        sim_col2.caption(f"Live clock: **{format_ist_datetime(sim_ref_time)}**")

    # Persist real overdue status transitions only when using live wall-clock time
    if not simulate_overdue:
        store.refresh_overdue_statuses(reference_time=sim_ref_time)

    # Display one-shot feedback after rerun
    flash = st.session_state.pop("r1_flash_msg", None)
    if flash:
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    households = store.list_households()
    all_areas = sorted({h["locality"] for h in households})

    # Role-based tab visibility (R4):
    # - Tanker Operator: Log Delivery, Delivery History, QR Code Directory
    # - Resident: Resident Confirmation, Delivery History
    # - Admin: All tabs
    tab_specs = []
    if role in ("tanker_operator", "admin"):
        tab_specs.append(("log", "📷 Log Delivery (QR Scan)"))
    if role in ("resident", "admin"):
        tab_specs.append(("confirm", "✅ Resident Confirmation"))
    tab_specs.append(("history", "📋 Delivery History"))
    if role in ("tanker_operator", "admin"):
        tab_specs.append(("qr", "🏷️ QR Code Directory"))

    rendered_tabs = st.tabs([label for _, label in tab_specs])
    tabs_by_key = {key: tab_obj for (key, _), tab_obj in zip(tab_specs, rendered_tabs)}

    # --------------------------------------------------
    # TAB 1: QR-BASED DELIVERY LOGGING (OPERATOR / ADMIN)
    # --------------------------------------------------
    if "log" in tabs_by_key:
        with tabs_by_key["log"]:
            st.markdown("### 1. Scan or Verify Drop-Point QR Code")
            scan_left, scan_right = st.columns([1.2, 1.0])

            with scan_left:
                scan_mode = st.radio(
                    "How would you like to read the QR code?",
                    ["Camera Scan (Webcam)", "Upload QR Image (PNG / JPG)", "Use Demo QR Code"],
                    horizontal=True,
                    key="r1_scan_mode",
                )

                decoded_result = None
                if scan_mode == "Camera Scan (Webcam)":
                    cam_img = st.camera_input(
                        "Point camera at a JalTrace drop-point QR code",
                        key="r1_camera_input",
                    )
                    if cam_img is not None:
                        decoded_result = decode_and_parse_qr(cam_img.getvalue())

                elif scan_mode == "Upload QR Image (PNG / JPG)":
                    uploaded_qr = st.file_uploader(
                        "Upload a QR code image to decode",
                        type=["png", "jpg", "jpeg"],
                        key="r1_qr_upload",
                    )
                    if uploaded_qr is not None:
                        decoded_result = decode_and_parse_qr(uploaded_qr.getvalue())

                else:
                    demo_area = st.selectbox("Choose Area", all_areas, key="r1_demo_qr_area")
                    area_hhs = [h for h in households if h["locality"] == demo_area]
                    demo_hh = st.selectbox(
                        "Choose Household / Drop Point",
                        area_hhs,
                        format_func=lambda h: f"{h['display_name']} ({h['household_id']})",
                        key="r1_demo_qr_hh",
                    )
                    if st.button("Load Selected Demo QR", key="r1_btn_load_demo_qr"):
                        # Roundtrip through real PNG generation + OpenCV decoding!
                        qr_bytes = generate_qr_png_bytes(demo_hh["qr_payload"])
                        decoded_result = decode_and_parse_qr(qr_bytes)

                if decoded_result is not None:
                    if decoded_result.get("valid"):
                        matched_hh = store.get_household(str(decoded_result["household_id"]))
                        if matched_hh is None:
                            st.error(
                                f"QR decoded, but delivery point **{decoded_result['household_id']}** "
                                "is not registered in this system."
                            )
                        elif matched_hh["locality"].strip().casefold() != str(decoded_result["locality"]).strip().casefold():
                            st.error("QR area does not match the registered delivery point record.")
                        else:
                            st.session_state["r1_active_qr_payload"] = matched_hh["qr_payload"]
                            st.session_state["r1_active_hh_id"] = matched_hh["household_id"]
                            st.success(
                                f"QR verified! Delivery point: **{matched_hh['display_name']}** "
                                f"({matched_hh['household_id']})."
                            )
                    else:
                        st.error(str(decoded_result.get("error", "Invalid QR code.")))

            with scan_right:
                st.caption("**Quick Preview: Sample Drop-Point QR Code**")
                preview_area = st.selectbox("Preview Area", all_areas, key="r1_preview_area")
                preview_hhs = [h for h in households if h["locality"] == preview_area]
                preview_hh = st.selectbox(
                    "Preview Drop Point",
                    preview_hhs,
                    format_func=lambda h: f"{h['display_name']} ({h['household_id']})",
                    key="r1_preview_hh",
                )
                preview_bytes = generate_qr_png_bytes(preview_hh["qr_payload"], box_size=6, border=3)
                st.image(preview_bytes, caption=f"{preview_hh['display_name']} • {preview_hh['household_id']}", width=210)
                st.download_button(
                    "📥 Download This QR Code (PNG)",
                    data=preview_bytes,
                    file_name=f"{preview_hh['household_id']}_QR.png",
                    mime="image/png",
                    key="r1_dl_preview_qr",
                )

            st.divider()
            st.markdown("### 2. Enter Water Delivery Details")

            active_hh_id = st.session_state.get("r1_active_hh_id")
            active_hh = store.get_household(active_hh_id) if active_hh_id else None

            if active_hh is None:
                st.warning("Scan a valid QR code above (or load a demo QR code) before logging a delivery.")
            else:
                st.success(
                    f"Active Delivery Point: **{active_hh['display_name']}** | "
                    f"Area: **{active_hh['locality']}** | "
                    f"Household ID: `{active_hh['household_id']}` | "
                    f"Resident: **{active_hh['resident_label']}** (demo)"
                )
                if st.button("Clear Selected QR Point", key="r1_clear_qr"):
                    st.session_state.pop("r1_active_hh_id", None)
                    st.session_state.pop("r1_active_qr_payload", None)
                    st.rerun()

                with st.form("r1_delivery_log_form", clear_on_submit=True):
                    c1, c2 = st.columns(2)
                    entered_vol_str = c1.text_input(
                        "Manually Entered Water Volume (litres) *",
                        value="",
                        placeholder="e.g. 2500",
                        help="Required. Must be greater than 0 and at most 50,000 litres.",
                    )
                    sensor_vol_str = c2.text_input(
                        "Optional Flow Sensor Reading (litres)",
                        value="",
                        placeholder="Leave blank if no sensor attached",
                        help="Optional simulated sensor reading (0 to 60,000 litres). Recorded separately from manual volume.",
                    )
                    c3, c4 = st.columns(2)
                    operator_label = c3.text_input(
                        "Operator Name (Demo Label)",
                        value="Demo Tanker Operator",
                    )
                    notes = c4.text_input(
                        "Delivery Notes (optional)",
                        value="",
                        placeholder="e.g. Morning tanker drop",
                    )
                    submitted = st.form_submit_button("💧 Save Delivery Record", use_container_width=True)

                    if submitted:
                        def _do_log():
                            return store.log_delivery(
                                qr_payload=active_hh["qr_payload"],
                                entered_volume_liters=entered_vol_str,
                                sensor_reading_liters=sensor_vol_str,
                                operator_label=(current_user or {}).get("username", operator_label),
                                notes=notes,
                            )
                        try:
                            if security_store is not None and current_user is not None:
                                res = security_store.execute_protected_action(
                                    user=current_user,
                                    action="log_delivery",
                                    resource=f"deliveries/{active_hh['household_id']}",
                                    handler=_do_log,
                                    rate_limiter=rate_limiter,
                                )
                                if not res["ok"]:
                                    st.error(f"HTTP {res['status_code']}: {res['error']}")
                                    st.stop()
                                delivery, was_created = res["data"]
                            else:
                                delivery, was_created = _do_log()
                            if was_created:
                                sensor_note = (
                                    f", sensor reading: {format_liters(delivery['sensor_reading_liters'])}"
                                    if delivery["sensor_attached"]
                                    else ", no sensor reading attached"
                                )
                                st.session_state["r1_flash_msg"] = (
                                    "success",
                                    f"Delivery logged! Reference: **{delivery['delivery_id']}** | "
                                    f"Area: **{delivery['locality']}** | "
                                    f"Manual volume: **{format_liters(delivery['entered_volume_liters'])}**"
                                    f"{sensor_note} | "
                                    f"Logged at: **{format_ist_datetime(delivery['delivered_at'])}**.",
                                )
                            else:
                                st.session_state["r1_flash_msg"] = (
                                    "warning",
                                    f"Duplicate delivery prevented! An identical drop for **{active_hh['display_name']}** "
                                    f"was already logged under reference **{delivery['delivery_id']}** "
                                    f"at {format_ist_datetime(delivery['delivered_at'])}.",
                                )
                            st.rerun()
                        except Exception as err:
                            st.error(f"Could not save delivery: {err}")

    # --------------------------------------------------
    # TAB 2: ONE-TAP RESIDENT CONFIRMATION
    # --------------------------------------------------
    if "confirm" in tabs_by_key:
        with tabs_by_key["confirm"]:
            st.markdown("### Demo Resident Identity Selector")
            st.caption(
                "Prototype stand-in for resident access (not real user authentication). "
                "Pick a synthetic household to view and confirm its logged tanker deliveries."
            )
            rc1, rc2 = st.columns(2)
            res_area = rc1.selectbox("Resident's Area", all_areas, key="r1_res_area")
            res_hhs = [h for h in households if h["locality"] == res_area]
            res_hh = rc2.selectbox(
                "Household (Demo Identity)",
                res_hhs,
                format_func=lambda h: f"{h['resident_label']} — {h['display_name']}",
                key="r1_res_hh",
            )

            hh_deliveries = store.list_deliveries(household_id=res_hh["household_id"], reference_time=sim_ref_time)
            open_deliveries = [d for d in hh_deliveries if d["effective_status"] != STATUS_CONFIRMED]
            confirmed_deliveries = [d for d in hh_deliveries if d["effective_status"] == STATUS_CONFIRMED]

            st.markdown(f"#### Awaiting Confirmation ({len(open_deliveries)})")
            if not open_deliveries:
                st.info(
                    f"No pending deliveries for **{res_hh['resident_label']}** right now. "
                    "Log a delivery in the **Log Delivery (QR Scan)** tab to test one-tap confirmation."
                )
            else:
                for d in open_deliveries:
                    is_overdue = d["effective_status"] == STATUS_OVERDUE
                    if is_overdue:
                        st.error(
                            f"🚨 **Unconfirmed / Overdue** — Ref: `{d['delivery_id']}` | "
                            f"Delivered on **{format_ist_datetime(d['delivered_at'])}** "
                            f"({format_duration_friendly(d['elapsed_seconds'])} elapsed — over the 2-hour limit)"
                        )
                    else:
                        st.warning(
                            f"⏳ **Pending Confirmation** — Ref: `{d['delivery_id']}` | "
                            f"Delivered on **{format_ist_datetime(d['delivered_at'])}** "
                            f"({format_duration_friendly(d['remaining_seconds'])} left before overdue flag)"
                        )

                    det_col, btn_col = st.columns([2.5, 1.0])
                    with det_col:
                        st.markdown(
                            f"- **Manually Entered Volume:** {format_liters(d['entered_volume_liters'])}\n"
                            f"- **Flow Sensor Reading:** {_format_sensor_value(d['sensor_reading_liters'])}\n"
                            f"- **Difference (Sensor vs Manual):** {_format_variance(d['volume_variance_liters'])}\n"
                            f"- **Logged By:** {d['operator_label']}"
                            + (f"\n- **Notes:** {d['notes']}" if d["notes"] else "")
                        )
                    with btn_col:
                        if st.button(
                            "✅ Confirm Receipt",
                            key=f"r1_confirm_{d['delivery_id']}",
                            use_container_width=True,
                            type="primary",
                        ):
                            def _do_confirm():
                                return store.confirm_delivery(
                                    delivery_id=d["delivery_id"],
                                    household_id=res_hh["household_id"],
                                    confirmed_by=(current_user or {}).get("username", res_hh["resident_label"]),
                                )
                            try:
                                if security_store is not None and current_user is not None:
                                    res = security_store.execute_protected_action(
                                        user=current_user,
                                        action="confirm_delivery",
                                        resource=f"deliveries/{d['delivery_id']}/confirm",
                                        handler=_do_confirm,
                                        rate_limiter=rate_limiter,
                                    )
                                    if not res["ok"]:
                                        st.error(f"HTTP {res['status_code']}: {res['error']}")
                                        st.stop()
                                    updated = res["data"]
                                else:
                                    updated = _do_confirm()
                                st.session_state["r1_flash_msg"] = (
                                    "success",
                                    f"Receipt confirmed for delivery **{updated['delivery_id']}** "
                                    f"at **{format_ist_datetime(updated['confirmed_at'])}**.",
                                )
                                st.rerun()
                            except Exception as err:
                                st.error(f"Could not confirm receipt: {err}")
                    st.divider()

            if confirmed_deliveries:
                st.markdown(f"#### Recently Confirmed ({len(confirmed_deliveries)})")
                conf_df = pd.DataFrame([
                    {
                        "Delivery Reference": d["delivery_id"],
                        "Delivered On (IST)": format_ist_datetime(d["delivered_at"]),
                        "Manual Volume (litres)": d["entered_volume_liters"],
                        "Flow Sensor Reading": _format_sensor_value(d["sensor_reading_liters"]),
                        "Confirmed On (IST)": format_ist_datetime(d["confirmed_at"]),
                        "Confirmed By": d["confirmed_by"] or res_hh["resident_label"],
                        "Delivery Status": format_r1_status(d["effective_status"]),
                    }
                    for d in confirmed_deliveries
                ])
                st.dataframe(
                    conf_df.style.apply(_highlight_r1_status, axis=1).format({
                        "Manual Volume (litres)": "{:,.0f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

    # --------------------------------------------------
    # TAB 3: DELIVERY HISTORY (AREA & HOUSEHOLD)
    # --------------------------------------------------
    if "history" in tabs_by_key:
        with tabs_by_key["history"]:
            all_deliveries = store.list_deliveries(reference_time=sim_ref_time)
            kpis = compute_r1_kpis(all_deliveries)

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Total Deliveries", kpis["total_deliveries"])
            k2.metric("Confirmed", kpis["confirmed_count"])
            k3.metric("Pending Confirmation", kpis["pending_count"])
            k4.metric("Unconfirmed / Overdue", kpis["overdue_count"])
            k5.metric("Total Water Logged", format_liters(kpis["total_entered_liters"]))
            k6.metric("With Sensor Reading", kpis["sensor_attached_count"])

            st.divider()

            # Filters: Area, Household, Date, Status
            f1, f2, f3, f4 = st.columns(4)
            sel_area = f1.selectbox("Filter by Area", ["All Areas"] + all_areas, key="r1_hf_area")
            hh_pool = households if sel_area == "All Areas" else [h for h in households if h["locality"] == sel_area]
            hh_options = ["All Households"] + [f"{h['household_id']} — {h['display_name']}" for h in hh_pool]
            sel_hh_label = f2.selectbox("Filter by Household", hh_options, key="r1_hf_hh")
            sel_hh_id = None if sel_hh_label == "All Households" else sel_hh_label.split(" — ", 1)[0]

            use_date_filter = f3.checkbox("Filter by Specific Date", value=False, key="r1_hf_use_date")
            sel_date = f3.date_input("Delivery Date", key="r1_hf_date", disabled=not use_date_filter)
            date_filter_str = sel_date.strftime("%Y-%m-%d") if use_date_filter else None

            sel_status = f4.selectbox(
                "Filter by Status",
                ["All Statuses", STATUS_PENDING, STATUS_OVERDUE, STATUS_CONFIRMED],
                format_func=lambda s: "All Statuses" if s == "All Statuses" else format_r1_status(s),
                key="r1_hf_status",
            )

            filtered_items = store.list_deliveries(
                locality=None if sel_area == "All Areas" else sel_area,
                household_id=sel_hh_id,
                date_filter=date_filter_str,
                status=None if sel_status == "All Statuses" else sel_status,
                reference_time=sim_ref_time,
            )

            st.subheader("📄 Logged Delivery Records")
            if not filtered_items:
                st.info(
                    "No delivery records match the current filters. "
                    "Log a delivery in the **Log Delivery (QR Scan)** tab to see it here."
                )
            else:
                history_df = pd.DataFrame([
                    {
                        "Delivery Reference": d["delivery_id"],
                        "Area": d["locality"],
                        "Household / Drop Point": d["display_name"] or d["household_id"],
                        "Delivered On (IST)": format_ist_datetime(d["delivered_at"]),
                        "Manual Volume (litres)": d["entered_volume_liters"],
                        "Flow Sensor Reading": _format_sensor_value(d["sensor_reading_liters"]),
                        "Sensor vs Manual": _format_variance(d["volume_variance_liters"]),
                        "Delivery Status": format_r1_status(d["effective_status"]),
                        "Confirmed On (IST)": format_ist_datetime(d["confirmed_at"], fallback="Not confirmed yet"),
                        "Confirmed By": d["confirmed_by"] or "—",
                        "Operator": d["operator_label"],
                        "Notes": d["notes"] or "—",
                    }
                    for d in filtered_items
                ])
                st.dataframe(
                    history_df.style.apply(_highlight_r1_status, axis=1).format({
                        "Manual Volume (litres)": "{:,.0f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "📥 Download Delivery History (CSV)",
                    data=history_df.to_csv(index=False).encode("utf-8"),
                    file_name="JalTrace_R1_Delivery_History.csv",
                    mime="text/csv",
                    key="r1_dl_history_csv",
                )

            st.divider()
            sum_col1, sum_col2 = st.columns(2)
            with sum_col1:
                st.subheader("📍 History Summary by Area")
                area_sum = get_area_history_summary(filtered_items)
                st.dataframe(area_sum, use_container_width=True, hide_index=True)
            with sum_col2:
                st.subheader("🏠 History Summary by Household")
                hh_sum = get_household_history_summary(filtered_items)
                st.dataframe(hh_sum, use_container_width=True, hide_index=True)

            st.caption(
                f"Unconfirmed deliveries are flagged as **Unconfirmed / Overdue** after "
                f"**{int(OVERDUE_THRESHOLD_SECONDS // 3600)} hours** without resident confirmation. "
                "Stored timestamps are kept in UTC and displayed in Indian Standard Time (IST)."
            )

    # --------------------------------------------------
    # TAB 4: PRINTABLE QR CODE DIRECTORY
    # --------------------------------------------------
    if "qr" in tabs_by_key:
        with tabs_by_key["qr"]:
            st.markdown("### Synthetic Demo Household QR Code Directory")
            st.caption(
                "Download or scan any drop-point QR code below using a phone or webcam. "
                "All households shown here are synthetic demonstration records."
            )
            dir_area = st.selectbox("Select Area to View QR Codes", all_areas, key="r1_dir_area")
            dir_hhs = [h for h in households if h["locality"] == dir_area]
            cols = st.columns(min(2, max(1, len(dir_hhs))))
            for idx, hh in enumerate(dir_hhs):
                with cols[idx % len(cols)]:
                    qr_png = generate_qr_png_bytes(hh["qr_payload"], box_size=7, border=3)
                    st.image(qr_png, width=220, caption=hh["display_name"])
                    st.markdown(
                        f"**Household ID:** `{hh['household_id']}`  \n"
                        f"**Area:** {hh['locality']}  \n"
                        f"**Resident (Demo):** {hh['resident_label']}"
                    )
                    st.download_button(
                        f"📥 Download {hh['household_id']} QR",
                        data=qr_png,
                        file_name=f"{hh['household_id']}_QR.png",
                        mime="image/png",
                        key=f"r1_dir_dl_{hh['household_id']}",
                    )
