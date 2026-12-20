"""Streamlit UI for R3: Fair Allocation Dashboard, Equity Index, Complaints & Monthly PDF."""

from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import streamlit as st

from auth_rbac import SecurityStore, SlidingWindowRateLimiter
from delivery_logging import DEFAULT_R1_DB_PATH, DeliveryLogStore, EXISTING_LOCALITIES
from i18n_r5 import build_spoken_summary, t
from r5_ui import render_voice_readout_widget
from fair_allocation import (
    DEFAULT_R3_DB_PATH,
    EQUITY_THRESHOLD,
    VALID_COMPLAINT_CATEGORIES,
    VALID_COMPLAINT_SEVERITIES,
    VALID_COMPLAINT_STATUSES,
    FairAllocationStore,
    compute_area_equity_index,
    compute_household_allocation,
    generate_monthly_pdf_report,
)


@st.cache_resource
def get_r3_store(db_path: str = DEFAULT_R3_DB_PATH) -> FairAllocationStore:
    return FairAllocationStore(db_path=db_path, seed_demo_data=True)


def render_r3_fair_allocation_page(
    supply_df: pd.DataFrame,
    selected_localities: list,
    current_user: dict,
    security_store: SecurityStore,
    rate_limiter: SlidingWindowRateLimiter,
    lang: str = "en",
) -> None:
    """Render the R3 Fair Allocation Dashboard integrated with R4 RBAC & R5 i18n/TTS."""
    st.subheader(t("r3_title", lang))
    st.caption(t("r3_subtitle", lang))

    r3_store = get_r3_store()
    r1_store = DeliveryLogStore(db_path=DEFAULT_R1_DB_PATH, seed_demo_households=True)
    r1_deliveries = r1_store.list_deliveries()[:500]

    filtered_supply = supply_df[supply_df["Locality"].isin(selected_localities)].copy()
    households = [
        hh for hh in r3_store.list_household_profiles()
        if hh["locality"] in selected_localities
    ]

    hh_alloc_df = compute_household_allocation(filtered_supply, households, r1_deliveries=r1_deliveries)
    equity_df = compute_area_equity_index(filtered_supply, hh_alloc_df, threshold=EQUITY_THRESHOLD)
    complaints = [
        c for c in r3_store.list_complaints()
        if c["locality"] in selected_localities
    ]

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    avg_lpcd = round(float(hh_alloc_df["delivered_lpcd"].mean()), 1) if not hh_alloc_df.empty else 0.0
    below_need_cnt = int((hh_alloc_df["allocation_status"] != "Adequate").sum()) if not hh_alloc_df.empty else 0
    low_equity_areas = equity_df[equity_df["Below_Threshold"]]["Locality"].tolist() if not equity_df.empty else []
    open_complaints_cnt = sum(1 for c in complaints if c["status"] in ("RAISED", "IN_PROGRESS"))

    c1.metric(t("kpi_avg_lpcd", lang), f"{avg_lpcd} L/p/day", delta="55.0 L")
    c2.metric(t("kpi_below_need", lang), below_need_cnt)
    c3.metric(t("kpi_low_equity", lang), len(low_equity_areas))
    c4.metric(t("kpi_open_complaints", lang), open_complaints_cnt)

    st.markdown(f"##### {t('voice_section_title', lang)}")
    spoken_summary = build_spoken_summary(
        lang=lang,
        avg_lpcd=avg_lpcd,
        low_equity_count=len(low_equity_areas),
        open_complaints=open_complaints_cnt,
        flagged_areas=low_equity_areas,
    )
    render_voice_readout_widget(spoken_summary, lang)

    if low_equity_areas:
        st.error(
            f"🚨 {t('r3_equity_alert', lang)}: **{', '.join(low_equity_areas)}**"
        )

    is_official_or_admin = current_user.get("role") in ("official", "admin")

    if is_official_or_admin:
        tab_hh, tab_eq, tab_cmp, tab_pdf = st.tabs([
            t("r3_tab_hh", lang),
            t("r3_tab_eq", lang),
            t("r3_tab_cmp", lang),
            t("r3_tab_pdf", lang),
        ])
    else:
        tab_hh, tab_eq, tab_cmp = st.tabs([
            t("r3_tab_hh", lang),
            t("r3_tab_eq", lang),
            t("r3_tab_cmp", lang),
        ])
        tab_pdf = None

    # --------------------------------------------------
    # TAB 1: HOUSEHOLD LPCD VS NEED
    # --------------------------------------------------
    with tab_hh:
        if hh_alloc_df.empty:
            st.info("No households found for the selected localities.")
        else:
            melted = hh_alloc_df.melt(
                id_vars=["household_id", "locality"],
                value_vars=["delivered_lpcd", "need_lpcd"],
                var_name="Metric",
                value_name="LPCD",
            )
            melted["Metric"] = melted["Metric"].map({
                "delivered_lpcd": "Delivered LPCD",
                "need_lpcd": "Daily Need (LPCD)",
            })
            fig_hh = px.bar(
                melted,
                x="household_id",
                y="LPCD",
                color="Metric",
                barmode="group",
                hover_data=["locality"],
                title=t("r3_chart_hh", lang),
            )
            fig_hh.update_layout(xaxis_title="Household ID", yaxis_title="Litres / Person / Day")
            st.plotly_chart(fig_hh, use_container_width=True)

            st.dataframe(
                hh_alloc_df[[
                    "household_id", "locality", "household_size", "need_lpcd",
                    "daily_need_liters", "delivered_liters_per_day", "delivered_lpcd",
                    "lpcd_gap", "fulfillment_pct", "allocation_status", "data_source",
                ]],
                use_container_width=True,
                hide_index=True,
            )

            if is_official_or_admin:
                with st.expander(t("r3_update_hh_expander", lang)):
                    with st.form("update_hh_need_form"):
                        sel_hh = st.selectbox("Household", hh_alloc_df["household_id"].tolist())
                        cur_row = hh_alloc_df[hh_alloc_df["household_id"] == sel_hh].iloc[0]
                        new_size = st.number_input("Household Members", min_value=1, max_value=30, value=int(cur_row["household_size"]))
                        new_lpcd = st.number_input("Daily Need (LPCD)", min_value=10.0, max_value=300.0, value=float(cur_row["need_lpcd"]), step=5.0)
                        submitted = st.form_submit_button(t("r3_save_hh_btn", lang))
                        if submitted:
                            res = security_store.execute_protected_action(
                                user=current_user,
                                action="update_household_need",
                                resource=f"household/{sel_hh}",
                                handler=lambda: r3_store.update_household_need(sel_hh, int(new_size), float(new_lpcd)),
                                rate_limiter=rate_limiter,
                            )
                            if res["ok"]:
                                st.success(f"Updated {sel_hh}: {new_size} members @ {new_lpcd} LPCD.")
                                st.rerun()
                            else:
                                st.error(f"HTTP {res['status_code']}: {res['error']}")

    # --------------------------------------------------
    # TAB 2: AREA EQUITY INDEX (0-1)
    # --------------------------------------------------
    with tab_eq:
        if equity_df.empty:
            st.info("No supply data available to compute Area Equity Index.")
        else:
            equity_df_plot = equity_df.copy()
            equity_df_plot["Status"] = equity_df_plot["Below_Threshold"].map({
                True: "Below 0.70 (Action Needed)",
                False: "Fair (>= 0.70)",
            })
            fig_eq = px.bar(
                equity_df_plot,
                x="Locality",
                y="Equity_Index",
                color="Status",
                color_discrete_map={
                    "Below 0.70 (Action Needed)": "#EF4444",
                    "Fair (>= 0.70)": "#10B981",
                },
                title=t("r3_chart_eq", lang),
            )
            fig_eq.add_hline(
                y=EQUITY_THRESHOLD,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Threshold ({EQUITY_THRESHOLD:.2f})",
            )
            fig_eq.update_yaxes(range=[0, 1.05])
            st.plotly_chart(fig_eq, use_container_width=True)

            def _highlight_low_equity(row):
                if row["Below_Threshold"]:
                    return ["background-color: rgba(239, 68, 68, 0.18)"] * len(row)
                return [""] * len(row)

            st.dataframe(
                equity_df.style.apply(_highlight_low_equity, axis=1),
                use_container_width=True,
                hide_index=True,
            )

    # --------------------------------------------------
    # TAB 3: WATER COMPLAINTS LIFECYCLE
    # --------------------------------------------------
    with tab_cmp:
        if is_official_or_admin:
            col_raise, col_update = st.columns(2)
        else:
            col_raise = st.container()
            col_update = None
        with col_raise:
            st.markdown(f"#### {t('r3_raise_cmp_hdr', lang)}")
            with st.form("raise_complaint_form"):
                c_loc = st.selectbox("Locality", selected_localities or EXISTING_LOCALITIES)
                loc_hhs = [h["household_id"] for h in households if h["locality"] == c_loc]
                c_hh = st.selectbox("Household (optional)", ["None"] + loc_hhs)
                c_cat = st.selectbox("Category", VALID_COMPLAINT_CATEGORIES)
                c_sev = st.selectbox("Severity", VALID_COMPLAINT_SEVERITIES, index=1)
                c_desc = st.text_area("Complaint Description", placeholder="Describe shortage, missed tanker, or water issue...")
                submit_cmp = st.form_submit_button(t("r3_submit_cmp_btn", lang))
                if submit_cmp:
                    res = security_store.execute_protected_action(
                        user=current_user,
                        action="raise_complaint",
                        resource=f"complaints/{c_loc}",
                        handler=lambda: r3_store.raise_complaint(
                            locality=c_loc,
                            raised_by=current_user.get("username", "unknown"),
                            category=c_cat,
                            description=c_desc,
                            severity=c_sev,
                            household_id=None if c_hh == "None" else c_hh,
                        ),
                        rate_limiter=rate_limiter,
                    )
                    if res["ok"]:
                        st.success(f"Complaint {res['data']['complaint_id']} raised.")
                        st.rerun()
                    else:
                        st.error(f"HTTP {res['status_code']}: {res['error']}")

        if col_update is not None:
            with col_update:
                st.markdown(f"#### {t('r3_update_cmp_hdr', lang)}")
                if complaints:
                    with st.form("update_complaint_form"):
                        cid_list = [f"{c['complaint_id']} ({c['locality']} - {c['status']})" for c in complaints]
                        sel_label = st.selectbox("Select Complaint", cid_list)
                        sel_cid = sel_label.split(" ", 1)[0]
                        new_status = st.selectbox("New Status", VALID_COMPLAINT_STATUSES, index=3)
                        res_notes = st.text_input("Resolution Notes", value="Verified and resolved by water board.")
                        submit_upd = st.form_submit_button(t("r3_update_cmp_btn", lang))
                        if submit_upd:
                            res = security_store.execute_protected_action(
                                user=current_user,
                                action="update_complaint",
                                resource=f"complaints/{sel_cid}",
                                handler=lambda: r3_store.update_complaint_status(
                                    complaint_id=sel_cid,
                                    new_status=new_status,
                                    resolution_notes=res_notes,
                                    assigned_to=current_user.get("username"),
                                ),
                                rate_limiter=rate_limiter,
                            )
                            if res["ok"]:
                                st.success(f"Complaint {sel_cid} updated to {new_status}.")
                                st.rerun()
                            else:
                                st.error(f"HTTP {res['status_code']}: {res['error']}")
                else:
                    st.info("No complaints to update.")

        st.markdown(f"#### {t('r3_cmp_tracker_hdr', lang)}")
        if complaints:
            cmp_df = pd.DataFrame(complaints)
            for col in ("raised_at", "resolved_at", "closed_at"):
                if col in cmp_df.columns:
                    cmp_df[col] = cmp_df[col].fillna("-").astype(str).str.slice(0, 19).str.replace("T", " ")
            st.dataframe(
                cmp_df[[
                    "complaint_id", "locality", "household_id", "category",
                    "severity", "status", "raised_at", "resolved_at", "closed_at",
                    "resolution_notes", "raised_by",
                ]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No water complaints recorded for the selected localities.")

    # --------------------------------------------------
    # TAB 4: MONTHLY PDF REPORT (OFFICIAL / ADMIN ONLY)
    # --------------------------------------------------
    if tab_pdf is not None:
        with tab_pdf:
            st.markdown(f"#### {t('r3_pdf_hdr', lang)}")
            available_months = sorted(
                pd.to_datetime(filtered_supply["Date"], errors="coerce").dropna().dt.strftime("%Y-%m").unique().tolist(),
                reverse=True,
            ) if not filtered_supply.empty else [datetime.now(timezone.utc).strftime("%Y-%m")]
            if not available_months:
                available_months = [datetime.now(timezone.utc).strftime("%Y-%m")]

            sel_month = st.selectbox(t("r3_pdf_month_lbl", lang), available_months)
            if st.button(t("r3_pdf_gen_btn", lang)):
                res = security_store.execute_protected_action(
                    user=current_user,
                    action="export_pdf_report",
                    resource=f"reports/monthly/{sel_month}",
                    handler=lambda: generate_monthly_pdf_report(
                        month_label=sel_month,
                        supply_df=filtered_supply,
                        equity_df=equity_df,
                        complaints=complaints,
                    ),
                    rate_limiter=rate_limiter,
                )
                if res["ok"]:
                    st.session_state["r3_latest_pdf"] = res["data"]
                    st.session_state["r3_latest_pdf_month"] = sel_month
                    st.success(f"Monthly PDF report for {sel_month} generated ({len(res['data']):,} bytes).")
                else:
                    st.error(f"HTTP {res['status_code']}: {res['error']}")

            if "r3_latest_pdf" in st.session_state:
                m = st.session_state.get("r3_latest_pdf_month", sel_month)
                st.download_button(
                    label=f"{t('r3_pdf_dl_btn', lang)} ({m})",
                    data=st.session_state["r3_latest_pdf"],
                    file_name=f"JalTrace_{m}_Report.pdf",
                    mime="application/pdf",
                )
