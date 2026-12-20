"""Streamlit UI for R4: Role-Based Login, RBAC Tester, Rate Limiting & Admin Audit Logs."""

import pandas as pd
import streamlit as st

from auth_rbac import (
    DEFAULT_R4_DB_PATH,
    ROLE_DISPLAY_NAMES,
    ROLE_PERMISSIONS,
    ROLE_RESIDENT,
    ROLE_TANKER_OPERATOR,
    SecurityError,
    SecurityStore,
    SlidingWindowRateLimiter,
    VALID_ROLES,
    verify_session_token,
)
from delivery_logging import EXISTING_LOCALITIES
from i18n_r5 import t


@st.cache_resource
def get_security_store(db_path: str = DEFAULT_R4_DB_PATH) -> SecurityStore:
    return SecurityStore(db_path=db_path, seed_demo_users=True)


@st.cache_resource
def get_rate_limiter() -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter()


def render_sidebar_auth(security_store: SecurityStore, rate_limiter: SlidingWindowRateLimiter):
    """Show active session & Log Out in sidebar; return authenticated user dict or None."""
    lang = st.session_state.get("lang", "en")
    token = st.session_state.get("auth_token")
    current_user = st.session_state.get("auth_user")

    if token and current_user:
        try:
            verify_session_token(token, security_store.config["JALTRACE_SECRET_KEY"])
            st.sidebar.header(t("login_header", lang))
            role_label = ROLE_DISPLAY_NAMES.get(current_user["role"], current_user["role"])
            st.sidebar.success(f"{t('signed_in_as', lang)}: **{current_user['display_name']}** (`{role_label}`)")
            if st.sidebar.button(t("sign_out", lang), use_container_width=True):
                security_store.write_audit_log(
                    username=current_user["username"],
                    role=current_user["role"],
                    action="LOGOUT",
                    resource="auth/logout",
                    status_code=200,
                    details={},
                )
                st.session_state.pop("auth_token", None)
                st.session_state.pop("auth_user", None)
                st.rerun()
            return current_user
        except SecurityError:
            st.session_state.pop("auth_token", None)
            st.session_state.pop("auth_user", None)

    return None


def render_auth_page(
    security_store: SecurityStore,
    rate_limiter: SlidingWindowRateLimiter,
    lang: str = "en",
) -> None:
    """Render the dedicated Login & Registration page."""
    st.info(f"🔐 {t('login_prompt', lang)}")

    tab_login, tab_register = st.tabs([t("login_tab", lang), t("register_tab", lang)])

    with tab_login:
        with st.form("r4_main_login_form"):
            username = st.text_input(t("username", lang), placeholder="e.g. resident1, operator1, official1, admin1")
            password = st.text_input(t("password", lang), type="password", placeholder="Enter password")
            login_btn = st.form_submit_button(t("sign_in", lang), use_container_width=True)
            if login_btn:
                try:
                    auth_res = security_store.authenticate_user(username, password, rate_limiter=rate_limiter)
                    st.session_state["auth_token"] = auth_res["session_token"]
                    st.session_state["auth_user"] = auth_res["user"]
                    st.rerun()
                except SecurityError as exc:
                    st.error(f"HTTP {exc.status_code}: {exc.message}")

        with st.expander(t("demo_creds_title", lang)):
            st.markdown(
                f"**{t('roles_heading', lang)}:**\n"
                f"- `resident1` / `Resident@123` — {t('role_desc_resident', lang)}\n"
                f"- `operator1` / `Operator@123` — {t('role_desc_operator', lang)}\n"
                f"- `official1` / `Official@123` — {t('role_desc_official', lang)}\n"
                f"- `admin1` / `Admin@123` — {t('role_desc_admin', lang)}"
            )

    with tab_register:
        with st.form("r4_main_register_form"):
            reg_username = st.text_input(t("username", lang), placeholder="3-32 chars (letters, digits, ., _, -)")
            reg_display = st.text_input(t("display_name", lang), placeholder="e.g. Ravi Kumar")
            reg_role = st.selectbox(
                t("role_select", lang),
                options=[ROLE_RESIDENT, ROLE_TANKER_OPERATOR],
                format_func=lambda r: ROLE_DISPLAY_NAMES.get(r, r),
            )
            reg_locality = st.selectbox(t("locality_select", lang), options=EXISTING_LOCALITIES)
            reg_password = st.text_input(t("password", lang), type="password", placeholder="Min 6 characters")
            reg_confirm = st.text_input(t("confirm_password", lang), type="password", placeholder="Re-enter password")
            reg_btn = st.form_submit_button(t("register_btn", lang), use_container_width=True)

            if reg_btn:
                if reg_password != reg_confirm:
                    st.error("HTTP 400: Passwords do not match.")
                else:
                    try:
                        created = security_store.create_user(
                            username=reg_username,
                            password=reg_password,
                            role=reg_role,
                            display_name=reg_display or reg_username,
                            locality=reg_locality,
                        )
                        security_store.write_audit_log(
                            username=created["username"],
                            role=created["role"],
                            action="USER_REGISTERED",
                            resource=f"users/{created['username']}",
                            status_code=201,
                            details={"locality": reg_locality},
                        )
                        auth_res = security_store.authenticate_user(reg_username, reg_password, rate_limiter=rate_limiter)
                        st.session_state["auth_token"] = auth_res["session_token"]
                        st.session_state["auth_user"] = auth_res["user"]
                        st.rerun()
                    except SecurityError as exc:
                        st.error(f"HTTP {exc.status_code}: {exc.message}")


def render_r4_security_page(
    current_user: dict,
    security_store: SecurityStore,
    rate_limiter: SlidingWindowRateLimiter,
    lang: str = "en",
) -> None:
    """Render the R4 Security, RBAC, Rate-Limit & Admin Audit Log page."""
    st.subheader(t("r4_title", lang))
    st.caption(t("r4_subtitle", lang))

    role = current_user.get("role", "none")
    role_label = ROLE_DISPLAY_NAMES.get(role, role)

    c1, c2, c3 = st.columns(3)
    c1.metric(t("r4_active_user", lang), current_user.get("username", "-"))
    c2.metric(t("r4_active_role", lang), role_label)
    allowed_actions = [act for act, roles in ROLE_PERMISSIONS.items() if role in roles]
    c3.metric(t("r4_auth_actions", lang), f"{len(allowed_actions)} / {len(ROLE_PERMISSIONS)}")

    tab_rbac, tab_rl, tab_audit = st.tabs([
        t("r4_tab_rbac", lang),
        t("r4_tab_rl", lang),
        t("r4_tab_audit", lang),
    ])

    with tab_rbac:
        st.markdown("#### Role-to-Action Permission Matrix")
        matrix_rows = []
        for act, roles in ROLE_PERMISSIONS.items():
            row = {"Action": act}
            for r in VALID_ROLES:
                row[ROLE_DISPLAY_NAMES[r]] = "✅ Allowed" if r in roles else "⛔ 403"
            matrix_rows.append(row)
        st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Live RBAC Action Check (Test 200 vs 403)")
        test_action = st.selectbox("Select Protected Action to Test as Current Role", list(ROLE_PERMISSIONS.keys()))
        if st.button("Execute Protected Action Check"):
            res = security_store.execute_protected_action(
                user=current_user,
                action=test_action,
                resource=f"rbac_test/{test_action}",
                handler=lambda: {"message": f"Action '{test_action}' succeeded for role '{role}'."},
                rate_limiter=rate_limiter,
            )
            if res["ok"]:
                st.success(f"HTTP {res['status_code']} OK — {res['data']['message']}")
            else:
                st.error(f"HTTP {res['status_code']} — {res['error']}")

    with tab_rl:
        st.markdown("#### Sliding-Window Rate Limiter Demo (HTTP 429)")
        st.info(
            "Click below to simulate rapid API bursts against a 5-request/60s endpoint limit. "
            "Requests 1–5 succeed (200), and request 6+ returns **429 Too Many Requests** without crashing."
        )
        col_b1, col_b2 = st.columns(2)
        if col_b1.button("Send 1 Request (Demo Endpoint)"):
            res = security_store.execute_protected_action(
                user=current_user,
                action="view_dashboard",
                resource="demo/rate_limit_probe",
                handler=lambda: {"pong": True},
                rate_limiter=rate_limiter,
                endpoint="demo/rate_limit_probe",
                max_requests=5,
                window_seconds=60,
            )
            if res["ok"]:
                st.success(f"HTTP {res['status_code']} OK — Request accepted.")
            else:
                st.warning(f"HTTP {res['status_code']} — {res['error']}")

        if col_b2.button("Trigger Burst (7 Rapid Requests → 429)"):
            burst_results = []
            for i in range(1, 8):
                res = security_store.execute_protected_action(
                    user=current_user,
                    action="view_dashboard",
                    resource="demo/rate_limit_probe",
                    handler=lambda: {"pong": True},
                    rate_limiter=rate_limiter,
                    endpoint="demo/rate_limit_probe",
                    max_requests=5,
                    window_seconds=60,
                )
                burst_results.append({
                    "Request #": i,
                    "HTTP Status": res["status_code"],
                    "Outcome": "OK" if res["ok"] else res["error"],
                })
            st.dataframe(pd.DataFrame(burst_results), use_container_width=True, hide_index=True)

        if st.button("Reset Demo Rate Limiter"):
            rate_limiter.reset(current_user.get("username"))
            st.success("Rate limiter window cleared for current user.")

    with tab_audit:
        st.markdown("#### Critical Action Audit Log (Admin Role Only)")
        try:
            logs = security_store.list_audit_logs(actor_user=current_user, limit=250)
            if not logs:
                st.info("No audit log entries recorded yet.")
            else:
                audit_df = pd.DataFrame(logs)
                col_f1, col_f2 = st.columns(2)
                role_opt = col_f1.selectbox("Filter by Role", ["All"] + sorted(audit_df["role"].unique().tolist()))
                status_opt = col_f2.selectbox("Filter by HTTP Status", ["All"] + sorted([str(s) for s in audit_df["status_code"].unique().tolist()]))

                view_df = audit_df.copy()
                if role_opt != "All":
                    view_df = view_df[view_df["role"] == role_opt]
                if status_opt != "All":
                    view_df = view_df[view_df["status_code"].astype(str) == status_opt]

                st.dataframe(view_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Export Audit Logs CSV",
                    data=view_df.to_csv(index=False).encode("utf-8"),
                    file_name="jaltrace_audit_logs.csv",
                    mime="text/csv",
                )
        except SecurityError as exc:
            st.error(f"HTTP {exc.status_code} Forbidden — {exc.message}")
            st.info("Log in as **admin1** (`Admin@123`) to view the audit trail.")
