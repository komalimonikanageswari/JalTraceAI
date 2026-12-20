"""R5 Multilingual (English, Telugu, Hindi) & Voice Summary Engine for JalTrace AI.

Zero Streamlit dependency so all translations, spoken alert summaries, and
5-step onboarding flows can be unit-tested directly.
"""

from typing import Dict, List

SUPPORTED_LANGUAGES = ("en", "te", "hi")

LANGUAGE_LABELS: Dict[str, str] = {
    "en": "English",
    "te": "తెలుగు",
    "hi": "हिन्दी",
}

SPEECH_LOCALES: Dict[str, str] = {
    "en": "en-IN",
    "te": "te-IN",
    "hi": "hi-IN",
}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "app_title": {
        "en": "💧 JalTrace AI",
        "te": "💧 జల్‌ట్రేస్ ఏఐ",
        "hi": "💧 जलट्रेस एआई",
    },
    "app_subtitle": {
        "en": "AI-Powered Community Water Distribution Anomaly & Shortage Intelligence",
        "te": "కమ్యూనిటీ నీటి పంపిణీ లోపాలు మరియు కొరత గుర్తింపు వేదిక",
        "hi": "सामुदायिक जल वितरण विसंगति और कमी पहचान मंच",
    },
    "language_label": {
        "en": "🌐 Language",
        "te": "🌐 భాష",
        "hi": "🌐 भाषा",
    },
    "login_header": {
        "en": "🔐 Account & Role Access",
        "te": "🔐 ఖాతా & పాత్ర లాగిన్",
        "hi": "🔐 खाता और भूमिका लॉगिन",
    },
    "login_prompt": {
        "en": "Please sign in using the sidebar to access JalTrace AI delivery, anomaly, and allocation data.",
        "te": "నీటి పంపిణీ, లోపాలు మరియు న్యాయమైన కేటాయింపు వివరాలు చూడటానికి సైడ్‌బార్ ద్వారా లాగిన్ చేయండి.",
        "hi": "जल वितरण, विसंगति और उचित आवंटन डेटा देखने के लिए साइडबार से साइन इन करें।",
    },
    "roles_heading": {
        "en": "Available Roles",
        "te": "అందుబాటులో ఉన్న పాత్రలు",
        "hi": "उपलब्ध भूमिकाएँ",
    },
    "role_desc_resident": {
        "en": "Resident — view dashboard, confirm deliveries, raise complaints",
        "te": "నివాసి — డాష్‌బోర్డ్ చూడటం, నీటి సరఫరా నిర్ధారించడం, ఫిర్యాదు చేయడం",
        "hi": "निवासी — डैशबोर्ड देखना, डिलीवरी की पुष्टि करना, शिकायत दर्ज करना",
    },
    "role_desc_operator": {
        "en": "Tanker Operator — log QR deliveries, view supply records",
        "te": "ట్యాంకర్ ఆపరేటర్ — క్యూఆర్ ద్వారా సరఫరా నమోదు చేయడం, రికార్డులు చూడటం",
        "hi": "टैंकर ऑपरेटर — क्यूआर से डिलीवरी दर्ज करना, आपूर्ति रिकॉर्ड देखना",
    },
    "role_desc_official": {
        "en": "Official — manage alerts, update/close complaints, export monthly PDF",
        "te": "అధికారి — హెచ్చరికలు నిర్వహించడం, ఫిర్యాదులు పరిష్కరించడం, నెలవారీ నివేదిక డౌన్‌లోడ్ చేయడం",
        "hi": "अधिकारी — अलर्ट प्रबंधित करना, शिकायतें बंद करना, मासिक पीडीएफ रिपोर्ट निर्यात करना",
    },
    "role_desc_admin": {
        "en": "Admin — full access and Security & Audit Log viewer",
        "te": "అడ్మిన్ — పూర్తి నియంత్రణ మరియు భద్రత & ఆడిట్ లాగ్ పరిశీలన",
        "hi": "एडमिन — पूर्ण पहुंच और सुरक्षा एवं ऑडिट लॉग व्यूअर",
    },
    "demo_creds_title": {
        "en": "Demo Role Credentials",
        "te": "డెమో లాగిన్ వివరాలు",
        "hi": "डेमो लॉगिन विवरण",
    },
    "signed_in_as": {
        "en": "Signed in",
        "te": "లాగిన్ అయినవారు",
        "hi": "लॉग इन",
    },
    "username": {
        "en": "Username",
        "te": "వినియోగదారు పేరు",
        "hi": "उपयोगकर्ता नाम",
    },
    "password": {
        "en": "Password",
        "te": "పాస్‌వర్డ్",
        "hi": "पासवर्ड",
    },
    "sign_in": {
        "en": "Sign In",
        "te": "లాగిన్ చేయండి",
        "hi": "साइन इन करें",
    },
    "sign_out": {
        "en": "Log Out",
        "te": "లాగ్ అవుట్",
        "hi": "लॉग आउट",
    },
    "login_tab": {
        "en": "🔑 Sign In",
        "te": "🔑 లాగిన్",
        "hi": "🔑 साइन इन",
    },
    "register_tab": {
        "en": "📝 Register Account",
        "te": "📝 కొత్త ఖాతా నమోదు",
        "hi": "📝 नया खाता पंजीकरण",
    },
    "register_btn": {
        "en": "Create Account",
        "te": "ఖాతా సృష్టించండి",
        "hi": "खाता बनाएं",
    },
    "display_name": {
        "en": "Full Name",
        "te": "పూర్తి పేరు",
        "hi": "पूरा नाम",
    },
    "confirm_password": {
        "en": "Confirm Password",
        "te": "పాస్‌వర్డ్ నిర్ధారించండి",
        "hi": "पासवर्ड की पुष्टि करें",
    },
    "role_select": {
        "en": "Account Role",
        "te": "ఖాతా పాత్ర",
        "hi": "खाता भूमिका",
    },
    "locality_select": {
        "en": "Locality",
        "te": "ప్రాంతం",
        "hi": "क्षेत्र",
    },
    "navigation": {
        "en": "Navigation",
        "te": "మెనూ",
        "hi": "मेनू",
    },
    "select_localities": {
        "en": "Select Localities",
        "te": "ప్రాంతాలను ఎంచుకోండి",
        "hi": "क्षेत्र चुनें",
    },
    "replay_onboarding": {
        "en": "🎓 Replay 5-Step Guide",
        "te": "🎓 5-అంచెల మార్గదర్శిని మళ్లీ చూడండి",
        "hi": "🎓 5-चरणीय गाइड फिर से देखें",
    },
    "btn_back": {
        "en": "⬅️ Back",
        "te": "⬅️ వెనుకకు",
        "hi": "⬅️ पीछे",
    },
    "btn_next": {
        "en": "Next ➡️",
        "te": "తర్వాత ➡️",
        "hi": "अगला ➡️",
    },
    "btn_finish": {
        "en": "✅ Finish",
        "te": "✅ పూర్తి",
        "hi": "✅ समाप्त",
    },
    "btn_skip": {
        "en": "Skip Guide",
        "te": "దాటవేయండి",
        "hi": "गाइड छोड़ें",
    },
    "voice_section_title": {
        "en": "🔊 Voice Alert Readout",
        "te": "🔊 వాయిస్ అలర్ట్",
        "hi": "🔊 वॉयस अलर्ट",
    },
    "speak_button": {
        "en": "🔊 Read Result Aloud",
        "te": "🔊 తెలుగులో వినండి",
        "hi": "🔊 हिंदी में सुनें",
    },
    "stop_speak_button": {
        "en": "⏹ Stop",
        "te": "⏹ ఆపండి",
        "hi": "⏹ रोकें",
    },
    # Overview Dashboard
    "overview_title": {
        "en": "📊 Overview Dashboard",
        "te": "📊 సమగ్ర డాష్‌బోర్డ్",
        "hi": "📊 मुख्य डैशबोर्ड",
    },
    "overview_planned": {
        "en": "Total Planned Water (L)",
        "te": "మొత్తం ప్రణాళికాబద్ధమైన నీరు (లీ.)",
        "hi": "कुल नियोजित जल (लीटर)",
    },
    "overview_delivered": {
        "en": "Total Delivered Water (L)",
        "te": "మొత్తం సరఫరా అయిన నీరు (లీ.)",
        "hi": "कुल वितरित जल (लीटर)",
    },
    "overview_shortage": {
        "en": "Total Shortage (L)",
        "te": "మొత్తం నీటి కొరత (లీ.)",
        "hi": "कुल जल कमी (लीटर)",
    },
    "overview_fulfillment": {
        "en": "Average Fulfillment (%)",
        "te": "సగటు సరఫరా శాతం (%)",
        "hi": "औसत आपूर्ति प्रतिशत (%)",
    },
    # R3 Fair Allocation
    "r3_title": {
        "en": "⚖️ Fair Water Allocation Dashboard",
        "te": "⚖️ న్యాయమైన నీటి కేటాయింపు డాష్‌బోర్డ్",
        "hi": "⚖️ उचित जल आवंटन डैशबोर्ड",
    },
    "r3_subtitle": {
        "en": "Track household Litres Per Person Per Day vs need, area Equity Index (0–1), water complaints, and monthly PDF reports.",
        "te": "ఇంటింటికి రోజువారీ తలసరి నీటి సరఫరా, ప్రాంతీయ సమానత్వ సూచిక (0–1), నీటి ఫిర్యాదులు మరియు నెలవారీ నివేదికలు.",
        "hi": "प्रति व्यक्ति प्रति दिन लीटर, क्षेत्र समता सूचकांक (0–1), जल शिकायतें और मासिक पीडीएफ रिपोर्ट देखें।",
    },
    "kpi_avg_lpcd": {
        "en": "Avg Delivered (L/person/day)",
        "te": "సగటు తలసరి సరఫరా (లీ./రోజు)",
        "hi": "औसत आपूर्ति (लीटर/व्यक्ति/दिन)",
    },
    "kpi_below_need": {
        "en": "Households Below Need",
        "te": "అవసరం కంటే తక్కువ ఉన్న ఇళ్ళు",
        "hi": "आवश्यकता से कम वाले घर",
    },
    "kpi_low_equity": {
        "en": "Areas Below 0.70 Equity",
        "te": "0.70 కంటే తక్కువ సమానత్వ ప్రాంతాలు",
        "hi": "0.70 से कम समता वाले क्षेत्र",
    },
    "kpi_open_complaints": {
        "en": "Open Water Complaints",
        "te": "పరిష్కారం కాని ఫిర్యాదులు",
        "hi": "लंबित जल शिकायतें",
    },
    "r3_equity_alert": {
        "en": "Equity Alert: areas below the 0.70 equity threshold",
        "te": "సమానత్వ హెచ్చరిక: 0.70 కంటే తక్కువ ఉన్న ప్రాంతాలు",
        "hi": "समता चेतावनी: 0.70 से कम समता वाले क्षेत्र",
    },
    "r3_tab_hh": {
        "en": "🏠 Household Supply vs Need",
        "te": "🏠 ఇంటింటి సరఫరా vs అవసరం",
        "hi": "🏠 घरेलू आपूर्ति बनाम आवश्यकता",
    },
    "r3_tab_eq": {
        "en": "📊 Area Equity Index (0–1)",
        "te": "📊 ప్రాంతీయ సమానత్వ సూచిక (0–1)",
        "hi": "📊 क्षेत्र समता सूचकांक (0–1)",
    },
    "r3_tab_cmp": {
        "en": "📝 Water Complaints",
        "te": "📝 నీటి ఫిర్యాదులు",
        "hi": "📝 जल शिकायतें",
    },
    "r3_tab_pdf": {
        "en": "📄 Monthly PDF Report",
        "te": "📄 నెలవారీ పిడిఎఫ్ నివేదిక",
        "hi": "📄 मासिक पीडीएफ रिपोर्ट",
    },
    "r3_chart_hh": {
        "en": "Litres Per Person Per Day: Delivered vs Need",
        "te": "రోజుకు తలసరి లీటర్లు: సరఫరా vs అవసరం",
        "hi": "प्रति व्यक्ति प्रति दिन लीटर: आपूर्ति बनाम आवश्यकता",
    },
    "r3_chart_eq": {
        "en": "Area Equity Index (0–1) — Areas Below 0.70 Highlighted",
        "te": "ప్రాంతీయ సమానత్వ సూచిక (0–1) — 0.70 కంటే తక్కువ ప్రాంతాలు",
        "hi": "क्षेत्र समता सूचकांक (0–1) — 0.70 से कम क्षेत्र",
    },
    "r3_update_hh_expander": {
        "en": "Update Household Size / Daily Need (Official / Admin Only)",
        "te": "కుటుంబ సభ్యులు / రోజువారీ అవసరం మార్చండి (అధికారి / అడ్మిన్ మాత్రమే)",
        "hi": "परिवार के सदस्य / दैनिक आवश्यकता बदलें (केवल अधिकारी / एडमिन)",
    },
    "r3_save_hh_btn": {
        "en": "Save Household Allocation Need",
        "te": "వివరాలు సేవ్ చేయండి",
        "hi": "आवंटन आवश्यकता सहेजें",
    },
    "r3_raise_cmp_hdr": {
        "en": "Raise Water Complaint",
        "te": "కొత్త నీటి ఫిర్యాదు నమోదు చేయండి",
        "hi": "नई जल शिकायत दर्ज करें",
    },
    "r3_update_cmp_hdr": {
        "en": "Update / Close Complaint (Official / Admin Only)",
        "te": "ఫిర్యాదు స్థితి మార్చండి / మూసివేయండి (అధికారి / అడ్మిన్ మాత్రమే)",
        "hi": "शिकायत की स्थिति अपडेट / बंद करें (केवल अधिकारी / एडमिन)",
    },
    "r3_submit_cmp_btn": {
        "en": "Submit Complaint",
        "te": "ఫిర్యాదు సమర్పించండి",
        "hi": "शिकायत दर्ज करें",
    },
    "r3_update_cmp_btn": {
        "en": "Update Complaint Status",
        "te": "స్థితిని అప్‌డేట్ చేయండి",
        "hi": "स्थिति अपडेट करें",
    },
    "r3_cmp_tracker_hdr": {
        "en": "Complaints Lifecycle Tracker (Raised → Closed)",
        "te": "ఫిర్యాదుల స్థితి పట్టిక (నమోదు → ముగింపు)",
        "hi": "शिकायत ट्रैकर (दर्ज → बंद)",
    },
    "r3_pdf_hdr": {
        "en": "Monthly Fair Allocation PDF Report",
        "te": "నెలవారీ న్యాయమైన కేటాయింపు పిడిఎఫ్ నివేదిక",
        "hi": "मासिक उचित आवंटन पीडीएफ रिपोर्ट",
    },
    "r3_pdf_month_lbl": {
        "en": "Select Report Month",
        "te": "నెలను ఎంచుకోండి",
        "hi": "रिपोर्ट का महीना चुनें",
    },
    "r3_pdf_gen_btn": {
        "en": "Generate Monthly PDF Report",
        "te": "నెలవారీ పిడిఎఫ్ నివేదిక తయారు చేయండి",
        "hi": "मासिक पीडीएफ रिपोर्ट तैयार करें",
    },
    "r3_pdf_dl_btn": {
        "en": "⬇️ Download Monthly PDF",
        "te": "⬇️ పిడిఎఫ్ డౌన్‌లోడ్ చేయండి",
        "hi": "⬇️ पीडीएफ डाउनलोड करें",
    },
    # R4 Security
    "r4_title": {
        "en": "🛡️ Security, RBAC & Audit Centre",
        "te": "🛡️ భద్రత, పాత్రల నియంత్రణ & ఆడిట్ కేంద్రం",
        "hi": "🛡️ सुरक्षा, भूमिका नियंत्रण और ऑडिट केंद्र",
    },
    "r4_subtitle": {
        "en": "Role-based access control (403), input validation (400), rate limiting (429), hashed credentials, and admin-only audit trail.",
        "te": "పాత్రల ఆధారిత అనుమతులు (403), ఇన్‌పుట్ తనిఖీ (400), రేట్ లిమిటింగ్ (429), మరియు అడ్మిన్ ఆడిట్ లాగ్.",
        "hi": "भूमिका-आधारित पहुंच नियंत्रण (403), इनपुट सत्यापन (400), रेट लिमिटिंग (429), और एडमिन ऑडिट लॉग।",
    },
    "r4_active_user": {
        "en": "Active User",
        "te": "ప్రస్తుత వినియోగదారు",
        "hi": "सक्रिय उपयोगकर्ता",
    },
    "r4_active_role": {
        "en": "Active Role",
        "te": "ప్రస్తుత పాత్ర",
        "hi": "सक्रिय भूमिका",
    },
    "r4_auth_actions": {
        "en": "Authorized Actions",
        "te": "అనుమతించబడిన చర్యలు",
        "hi": "अनुमत कार्य",
    },
    "r4_tab_rbac": {
        "en": "🔑 Role Permissions & 403 Tester",
        "te": "🔑 పాత్రల అనుమతులు & 403 పరీక్ష",
        "hi": "🔑 भूमिका अनुमतियां और 403 परीक्षण",
    },
    "r4_tab_rl": {
        "en": "⏱️ Rate Limit (429) Tester",
        "te": "⏱️ రేట్ లిమిట్ (429) పరీక్ష",
        "hi": "⏱️ रेट लिमिट (429) परीक्षण",
    },
    "r4_tab_audit": {
        "en": "📜 Admin Audit Logs",
        "te": "📜 అడ్మిన్ ఆడిట్ లాగ్స్",
        "hi": "📜 एडमिन ऑडिट लॉग",
    },
    # Navigation Labels
    "nav_Overview Dashboard": {
        "en": "Overview Dashboard",
        "te": "సమగ్ర డాష్‌బోర్డ్",
        "hi": "मुख्य डैशबोर्ड",
    },
    "nav_Delivery Logging (QR)": {
        "en": "Delivery Logging (QR)",
        "te": "క్యూఆర్ డెలివరీ లాగింగ్",
        "hi": "क्यूआर डिलीवरी लॉगिंग",
    },
    "nav_Fair Allocation Dashboard (R3)": {
        "en": "Fair Allocation Dashboard",
        "te": "న్యాయమైన నీటి కేటాయింపు",
        "hi": "उचित जल आवंटन डैशबोर्ड",
    },
    "nav_Security & Audit Centre (R4)": {
        "en": "Security & Audit Centre",
        "te": "భద్రత & ఆడిట్ కేంద్రం",
        "hi": "सुरक्षा और ऑडिट केंद्र",
    },
    "nav_Alert & Response Centre": {
        "en": "Alert & Response Centre",
        "te": "అలర్ట్ & స్పందన కేంద్రం",
        "hi": "अलर्ट और प्रतिक्रिया केंद्र",
    },
    "nav_Water Supply Records": {
        "en": "Water Supply Records",
        "te": "నీటి సరఫరా రికార్డులు",
        "hi": "जल आपूर्ति रिकॉर्ड",
    },
    "nav_Missed Deliveries": {
        "en": "Missed Deliveries",
        "te": "తప్పిపోయిన సరఫరాలు",
        "hi": "छूटी हुई डिलीवरी",
    },
    "nav_Short-Volume Detection": {
        "en": "Short-Volume Detection",
        "te": "తక్కువ నీటి గుర్తింపు",
        "hi": "कम मात्रा की पहचान",
    },
    "nav_Irregular Schedule Detection": {
        "en": "Irregular Schedule Detection",
        "te": "సమయ లోపాల గుర్తింపు",
        "hi": "अनियमित समय पहचान",
    },
    "nav_Synthetic Anomaly Evaluation": {
        "en": "Synthetic Anomaly Evaluation",
        "te": "కృత్రిమ లోపాల మూల్యాంకనం",
        "hi": "सिंथेटिक विसंगति मूल्यांकन",
    },
    "nav_7-Day Shortage Forecast": {
        "en": "7-Day Shortage Forecast",
        "te": "7-రోజుల కొరత అంచనా",
        "hi": "7-दिन की कमी का पूर्वानुमान",
    },
    "nav_Shortage Analysis": {
        "en": "Shortage Analysis",
        "te": "కొరత విశ్లేషణ",
        "hi": "कमी विश्लेषण",
    },
    "nav_AI Anomaly Detection": {
        "en": "AI Anomaly Detection",
        "te": "ఏఐ లోపాల గుర్తింపు",
        "hi": "एआई विसंगति पहचान",
    },
    "nav_Shortage Hotspot Map": {
        "en": "Shortage Hotspot Map",
        "te": "కొరత ప్రాంతాల పటం",
        "hi": "कमी वाले क्षेत्रों का नक्शा",
    },
    "nav_AI Shortage Insights": {
        "en": "AI Shortage Insights",
        "te": "ఏఐ కొరత సూచనలు",
        "hi": "एआई कमी अंतर्दृष्टि",
    },
    "nav_Historical Trend Analysis": {
        "en": "Historical Trend Analysis",
        "te": "గత సరఫరా ధోరణి విశ్లేషణ",
        "hi": "ऐतिहासिक रुझान विश्लेषण",
    },
    "nav_Community Water Reports": {
        "en": "Community Water Reports",
        "te": "కమ్యూనిటీ నీటి నివేదికలు",
        "hi": "सामुदायिक जल रिपोर्ट",
    },
    "nav_Smart Priority Recommendations": {
        "en": "Smart Priority Recommendations",
        "te": "ప్రాధాన్యత సిఫార్సులు",
        "hi": "स्मार्ट प्राथमिकता सिफारिशें",
    },
    "nav_About JalTrace AI": {
        "en": "About JalTrace AI",
        "te": "జల్‌ట్రేస్ ఏఐ గురించి",
        "hi": "जलट्रेस एआई के बारे में",
    },
}

ONBOARDING_STEPS: Dict[str, List[Dict[str, str]]] = {
    "en": [
        {"title": "Step 1: Sign In by Role", "body": "Log in from the sidebar as Resident, Tanker Operator, Official, or Admin."},
        {"title": "Step 2: Log & Confirm Delivery", "body": "Tanker operators scan household QR codes to log drops; residents confirm in one tap."},
        {"title": "Step 3: Detect Shortages & Alerts", "body": "JalTrace AI flags missed deliveries, short volumes, and 7-day shortage risks."},
        {"title": "Step 4: Track Fair Allocation", "body": "View litres per person per day, area Equity Index (<0.70), and raise water complaints."},
        {"title": "Step 5: Language & Voice Support", "body": "Switch anytime between English, Telugu, and Hindi and tap 'Read Result Aloud' to listen."},
    ],
    "te": [
        {"title": "అంచె 1: మీ పాత్రతో లాగిన్ అవ్వండి", "body": "నివాసి, ట్యాంకర్ ఆపరేటర్, అధికారి లేదా అడ్మిన్‌గా సైడ్‌బార్‌లో లాగిన్ అవ్వండి."},
        {"title": "అంచె 2: నీటి సరఫరా నమోదు & నిర్ధారణ", "body": "ట్యాంకర్ ఆపరేటర్ క్యూఆర్ స్కాన్ చేసి నీటిని నమోదు చేస్తారు; నివాసులు ఒక్క ట్యాప్‌తో నిర్ధారిస్తారు."},
        {"title": "అంచె 3: కొరత & లోపాల గుర్తింపు", "body": "తప్పిపోయిన ట్యాంకర్లు, తక్కువ నీరు మరియు 7 రోజుల కొరత హెచ్చరికలను చూడండి."},
        {"title": "అంచె 4: న్యాయమైన కేటాయింపు & ఫిర్యాదులు", "body": "తలసరి రోజువారీ లీటర్లు, సమానత్వ సూచిక (<0.70) చూడండి మరియు ఫిర్యాదు చేయండి."},
        {"title": "అంచె 5: తెలుగు & వాయిస్ సహాయం", "body": "తెలుగు, హిందీ, ఇంగ్లీష్ భాషలలోకి మారండి మరియు ఫలితాలను వినడానికి వాయిస్ బటన్ నొక్కండి."},
    ],
    "hi": [
        {"title": "चरण 1: अपनी भूमिका से लॉगिन करें", "body": "साइडबार से निवासी, टैंकर ऑपरेटर, अधिकारी या एडमिन के रूप में साइन इन करें।"},
        {"title": "चरण 2: डिलीवरी लॉग और पुष्टि करें", "body": "टैंकर ऑपरेटर क्यूआर स्कैन करके पानी दर्ज करते हैं; निवासी एक टैप में पुष्टि करते हैं।"},
        {"title": "चरण 3: कमी और विसंगति की पहचान", "body": "छूटी हुई डिलीवरी, कम पानी और 7-दिन की कमी का पूर्वानुमान देखें।"},
        {"title": "चरण 4: उचित आवंटन और शिकायतें", "body": "प्रति व्यक्ति दैनिक लीटर, समता सूचकांक (<0.70) देखें और शिकायत दर्ज करें।"},
        {"title": "चरण 5: भाषा और वॉयस सहायता", "body": "अंग्रेजी, तेलुगु और हिंदी में बदलें और परिणाम सुनने के लिए वॉयस बटन दबाएं।"},
    ],
}


def t(key: str, lang: str = "en") -> str:
    """Translate `key` into `lang` ('en', 'te', 'hi'), falling back cleanly to English."""
    selected = lang if lang in SUPPORTED_LANGUAGES else "en"
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    return entry.get(selected) or entry.get("en") or key


def translate_nav_label(page_name: str, lang: str = "en") -> str:
    """Return localized display label for a navigation page while preserving internal key."""
    key = f"nav_{page_name}"
    if key in TRANSLATIONS:
        return t(key, lang)
    return page_name


def get_onboarding_steps(lang: str = "en") -> List[Dict[str, str]]:
    """Return the 5-step onboarding guide in the selected language."""
    selected = lang if lang in SUPPORTED_LANGUAGES else "en"
    return list(ONBOARDING_STEPS[selected])


def build_spoken_summary(
    lang: str,
    avg_lpcd: float,
    low_equity_count: int,
    open_complaints: int,
    flagged_areas: List[str],
) -> str:
    """Build a natural spoken alert/result summary in English, Telugu, or Hindi."""
    areas_text = ", ".join(flagged_areas[:3]) if flagged_areas else None
    if lang == "te":
        area_part = f"అత్యవసర ప్రాంతాలు: {areas_text}." if areas_text else "అన్ని ప్రాంతాల్లో నీటి పంపిణీ సమతుల్యంగా ఉంది."
        return (
            f"జల్‌ట్రేస్ నీటి నివేదిక. సగటు నీటి సరఫరా వ్యక్తికి రోజుకు {avg_lpcd:.1f} లీటర్లు. "
            f"సమానత్వ సూచిక 0.70 కంటే తక్కువగా ఉన్న ప్రాంతాలు {low_equity_count}. "
            f"పరిష్కారం కాని ఫిర్యాదులు {open_complaints}. {area_part}"
        )
    if lang == "hi":
        area_part = f"प्रभावित क्षेत्र: {areas_text}।" if areas_text else "सभी क्षेत्रों में जल वितरण संतुलित है।"
        return (
            f"जलट्रेस जल रिपोर्ट। औसत आपूर्ति {avg_lpcd:.1f} लीटर प्रति व्यक्ति प्रति दिन है। "
            f"0.70 से कम समता वाले क्षेत्र {low_equity_count} हैं। "
            f"लंबित शिकायतें {open_complaints} हैं। {area_part}"
        )
    area_part = f"Priority areas needing water: {areas_text}." if areas_text else "All monitored areas meet the equity threshold."
    return (
        f"JalTrace water summary. Average supply is {avg_lpcd:.1f} litres per person per day. "
        f"{low_equity_count} areas are below the 0.70 equity threshold, with {open_complaints} open complaints. {area_part}"
    )
