"""Streamlit UI components for R5: Language Switcher, Voice TTS, 360px Mobile CSS & Onboarding."""

import html
import json
import streamlit as st
import streamlit.components.v1 as components

from i18n_r5 import (
    LANGUAGE_LABELS,
    SPEECH_LOCALES,
    SUPPORTED_LANGUAGES,
    get_onboarding_steps,
    t,
)


def inject_accessible_mobile_css() -> None:
    """Inject responsive 360px mobile-friendly & accessible CSS without horizontal scroll."""
    st.markdown(
        """
        <style>
        html, body, .stApp, .main .block-container {
            max-width: 100vw !important;
            overflow-x: hidden !important;
            box-sizing: border-box !important;
        }
        button, [role="button"], input, select, textarea {
            min-height: 44px;
        }
        button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
            outline: 3px solid #2563EB !important;
            outline-offset: 2px !important;
        }
        @media (max-width: 480px) {
            .main .block-container {
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-top: 1rem !important;
            }
            [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.5rem !important;
            }
            [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 0 !important;
            }
            [data-testid="stDataFrame"], .js-plotly-plot {
                max-width: 100% !important;
                overflow-x: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_language_selector() -> str:
    """Render sidebar language selector (en / te / hi)."""
    if "lang" not in st.session_state or st.session_state["lang"] not in SUPPORTED_LANGUAGES:
        st.session_state["lang"] = "en"

    current_lang = st.session_state["lang"]
    selected = st.sidebar.selectbox(
        t("language_label", current_lang),
        options=list(SUPPORTED_LANGUAGES),
        index=list(SUPPORTED_LANGUAGES).index(current_lang),
        format_func=lambda code: LANGUAGE_LABELS.get(code, code),
        key="r5_lang_select",
    )
    if selected != st.session_state["lang"]:
        st.session_state["lang"] = selected
        st.rerun()

    return selected


def render_onboarding_guide(lang: str) -> None:
    """Render the first-run 5-step onboarding guide (replayable anytime)."""
    if st.session_state.get("onboarding_completed", False):
        return

    steps = get_onboarding_steps(lang)
    idx = int(st.session_state.get("onboarding_step", 0))
    idx = max(0, min(idx, len(steps) - 1))
    step = steps[idx]

    with st.container(border=True):
        st.markdown(f"### {step['title']}  ({idx + 1}/{len(steps)})")
        st.write(step["body"])
        st.progress((idx + 1) / len(steps))

        col_prev, col_next, col_skip = st.columns([1, 1, 1])
        if col_prev.button(t("btn_back", lang), disabled=(idx == 0), key="onb_prev"):
            st.session_state["onboarding_step"] = max(0, idx - 1)
            st.rerun()

        if idx < len(steps) - 1:
            if col_next.button(t("btn_next", lang), key="onb_next"):
                st.session_state["onboarding_step"] = idx + 1
                st.rerun()
        else:
            if col_next.button(t("btn_finish", lang), key="onb_finish"):
                st.session_state["onboarding_completed"] = True
                st.rerun()

        if col_skip.button(t("btn_skip", lang), key="onb_skip"):
            st.session_state["onboarding_completed"] = True
            st.rerun()


def render_voice_readout_widget(spoken_text: str, lang: str) -> None:
    """Render an accessible Web Speech API readout widget for te-IN / hi-IN / en-IN."""
    locale = SPEECH_LOCALES.get(lang, "en-IN")
    speak_label = html.escape(t("speak_button", lang))
    stop_label = html.escape(t("stop_speak_button", lang))
    safe_preview = html.escape(spoken_text)
    js_text = json.dumps(spoken_text)
    js_locale = json.dumps(locale)

    widget_html = f"""
    <div style="font-family: sans-serif; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 10px; background: #f8fafc;">
      <div style="font-size: 14px; color: #0f172a; margin-bottom: 8px; line-height: 1.4;">{safe_preview}</div>
      <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center;">
        <button type="button" aria-label="{speak_label}" onclick="jaltraceSpeak()"
          style="min-height: 44px; padding: 8px 14px; background: #1d4ed8; color: #ffffff; border: none; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer;">
          {speak_label}
        </button>
        <button type="button" aria-label="{stop_label}" onclick="jaltraceStop()"
          style="min-height: 44px; padding: 8px 14px; background: #e2e8f0; color: #0f172a; border: none; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer;">
          {stop_label}
        </button>
        <span id="tts-status" style="font-size: 12px; color: #475569;"></span>
      </div>
    </div>
    <script>
      function jaltraceSpeak() {{
        const statusEl = document.getElementById("tts-status");
        if (!("speechSynthesis" in window)) {{
          statusEl.textContent = "Speech not supported in this browser.";
          return;
        }}
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance({js_text});
        utt.lang = {js_locale};
        utt.rate = 0.95;
        utt.onstart = () => {{ statusEl.textContent = "Speaking (" + {js_locale} + ")..."; }};
        utt.onend = () => {{ statusEl.textContent = ""; }};
        utt.onerror = () => {{ statusEl.textContent = "Audio playback ready."; }};
        window.speechSynthesis.speak(utt);
      }}
      function jaltraceStop() {{
        if ("speechSynthesis" in window) {{
          window.speechSynthesis.cancel();
        }}
        document.getElementById("tts-status").textContent = "";
      }}
    </script>
    """
    components.html(widget_html, height=130)
