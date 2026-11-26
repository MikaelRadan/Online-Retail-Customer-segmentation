import base64
import hashlib
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# 1. LOGO DISCOVERY & PAGE CONFIG (MUST RUN FIRST)
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LOGO_CANDIDATES = [
    os.path.join(BASE_DIR, "..", "images", "MR_logo_clean.png"),
    os.path.join(BASE_DIR, "images", "MR_logo_clean.png"),
    os.path.join(BASE_DIR, "MR_logo_clean.png"),
    os.path.join("images", "MR_logo_clean.png"),
    "MR_logo_clean.png",
]


def find_logo_path():
    for path in LOGO_CANDIDATES:
        if os.path.exists(path):
            return os.path.abspath(path)
    return None


LOGO_PATH = find_logo_path()

st.set_page_config(
    page_title="Retail Pulse | Customer Segmentation",
    page_icon=LOGO_PATH if LOGO_PATH else "🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_logo_b64(path):
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None


LOGO_B64 = load_logo_b64(LOGO_PATH)

PAGE_SINGLE = "👤 Single Customer Predictor"
PAGE_UPLOAD = "📂 Upload Batch Dataset"
PAGE_EXPLORE = "📊 Search & Explore Row-by-Row"
PAGE_MANUAL = "📘 User Guide & Model Specs"

FEATURE_COLS = [
    "Recency", "Frequency", "Monetary",
    "AvgBasketValue", "UniqueProducts", "CancelRate"
]

# Fallback defaults only if loading a legacy bundle without embedded metadata
DEFAULT_STORE_BENCHMARK = {
    "Recency": 51.0,
    "Frequency": 2.0,
    "Monetary": 662.57,
    "AvgBasketValue": 289.56,
    "UniqueProducts": 35.0,
    "CancelRate": 0.1057,  # Store mean cancel rate (median is 0.00)
}
DEFAULT_P95_MONETARY = 5735.22

SEGMENT_ORDER = [
    "VIP Wholesale / Anomalies",
    "Loyal Champions",
    "Steady Core Shoppers",
    "High-Return / Risky Buyers",
    "Hibernating / Low-Value",
]

# -----------------------------------------------------------------------------
# 2. OPTRIXX-INSPIRED DARK BENTO GRID CSS + LIVE MOTION
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }

@keyframes fadeSlideUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
@keyframes barGrow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes subtlePulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(124, 92, 255, 0.35); } 50% { box-shadow: 0 0 0 6px rgba(124, 92, 255, 0); } }

.stApp {
    background-color: #0B0B10 !important;
    background-image:
        radial-gradient(circle at 12% 8%, rgba(124, 92, 255, 0.08), transparent 34%),
        radial-gradient(circle at 88% 12%, rgba(244, 63, 94, 0.045), transparent 32%) !important;
    color: #F4F4F6 !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"], .main { background: transparent !important; }
.block-container { padding-top: 1.75rem !important; padding-bottom: 2.2rem !important; max-width: 1440px !important; }

[data-testid="stSidebar"] { background-color: #101017 !important; border-right: 1px solid rgba(255, 255, 255, 0.07) !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 6px !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent !important; border-radius: 10px !important; padding: 10px 12px !important;
    border: 1px solid transparent !important; transition: all 0.22s ease !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.045) !important; border-color: rgba(255, 255, 255, 0.07) !important; transform: translateX(3px);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(90deg, rgba(124, 92, 255, 0.18), rgba(124, 92, 255, 0.03)) !important;
    border-left: 3px solid #7C5CFF !important; border-radius: 4px 10px 10px 4px !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #14141C !important; border: 1px solid rgba(255, 255, 255, 0.075) !important;
    border-radius: 18px !important; padding: 18px 20px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35) !important;
    transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
    animation: fadeSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(124, 92, 255, 0.30) !important; box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45) !important;
}

h1, h2, h3, h4 { color: #F8FAFC !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }
p, span, label, li, .stMarkdown { color: #E2E8F0 !important; }
small, [data-testid="stCaptionContainer"] p { color: #8B92A5 !important; }

[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input, [data-baseweb="select"] > div {
    background-color: #0D0D13 !important; border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important; color: #F8FAFC !important;
}
[data-testid="stNumberInput"] input:focus, [data-baseweb="select"] > div:focus-within {
    border-color: #7C5CFF !important; box-shadow: 0 0 0 1px #7C5CFF !important;
}
[data-testid="stFileUploader"] section {
    background: #0F0F16 !important; border: 1px dashed rgba(124, 92, 255, 0.45) !important;
    border-radius: 14px !important; transition: border-color 0.2s ease, background 0.2s ease !important;
}
[data-testid="stFileUploader"] section:hover { border-color: #7C5CFF !important; background: rgba(124, 92, 255, 0.05) !important; }

.stButton > button, [data-testid="stDownloadButton"] > button, [data-testid="stPopover"] > button {
    background: #1B1B26 !important; color: #E2E8F0 !important; border: 1px solid rgba(255, 255, 255, 0.11) !important;
    border-radius: 999px !important; font-weight: 600 !important; font-size: 0.85rem !important;
    padding: 0.45rem 1.05rem !important; transition: all 0.2s ease !important;
}
.stButton > button:hover, [data-testid="stDownloadButton"] > button:hover, [data-testid="stPopover"] > button:hover {
    background: #232333 !important; border-color: #7C5CFF !important; color: #FFFFFF !important;
    transform: translateY(-1px); box-shadow: 0 0 16px rgba(124, 92, 255, 0.28) !important;
}
.stButton > button[kind="primary"], [data-testid="stDownloadButton"] > button[kind="primary"] {
    background: #FFFFFF !important; color: #0B0B10 !important; border: 1px solid #FFFFFF !important; font-weight: 700 !important;
}
.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] > button[kind="primary"]:hover {
    background: #E9E5FF !important; color: #0B0B10 !important; border-color: #E9E5FF !important;
    box-shadow: 0 0 20px rgba(124, 92, 255, 0.45) !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
[data-testid="stDownloadButton"] > button[kind="primary"] p,
[data-testid="stDownloadButton"] > button[kind="primary"] span {
    color: #0B0B10 !important;
}
[data-testid="stPopoverBody"] {
    background: #14141F !important; border: 1px solid rgba(124, 92, 255, 0.35) !important;
    border-radius: 16px !important; box-shadow: 0 18px 45px rgba(0, 0, 0, 0.6) !important;
}
[data-testid="stExpander"] {
    background: #111118 !important; border: 1px solid rgba(255, 255, 255, 0.07) !important; border-radius: 14px !important;
}

.brand-box { padding: 6px 4px 18px 4px; border-bottom: 1px solid rgba(255, 255, 255, 0.07); margin-bottom: 14px; text-align: center; }
.brand-crest-img {
    height: 104px; width: auto; object-fit: contain; mix-blend-mode: lighten;
    filter: drop-shadow(0 0 14px rgba(244, 63, 94, 0.42)); pointer-events: none; user-select: none;
    -webkit-user-drag: none; margin: 0 auto 8px auto; display: block;
}
.brand-mark {
    width: 44px; height: 44px; border-radius: 12px; background: linear-gradient(135deg, #7C5CFF, #38BDF8);
    display: flex; align-items: center; justify-content: center; font-size: 1.25rem; margin: 0 auto 8px auto;
    box-shadow: 0 0 18px rgba(124, 92, 255, 0.45);
}
.brand-title { font-size: 1.15rem; font-weight: 800; color: #FFFFFF; margin: 0; line-height: 1.2; letter-spacing: -0.01em; }
.brand-sub { font-size: 0.75rem; color: #94A3B8; margin: 3px 0 0 0; }
.sidebar-section-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #64748B; margin: 14px 0 6px 6px; }
.sidebar-footer-card {
    background: linear-gradient(135deg, rgba(124, 92, 255, 0.14), rgba(20, 20, 28, 0.92));
    border: 1px solid rgba(124, 92, 255, 0.25); border-radius: 14px; padding: 12px 14px; margin-top: 22px;
}
.live-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #10B981; margin-right: 6px; animation: subtlePulse 2.2s infinite; }

.bento-kpi {
    background: #14141C; border: 1px solid rgba(255, 255, 255, 0.075); border-radius: 18px;
    padding: 18px 20px; height: 100%; display: flex; flex-direction: column; justify-content: space-between;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3);
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.24s ease, box-shadow 0.24s ease;
    animation: fadeSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.bento-kpi:hover { transform: translateY(-3px); border-color: rgba(124, 92, 255, 0.36); box-shadow: 0 16px 36px rgba(0, 0, 0, 0.45); }
.bento-kpi-label { font-size: 0.8rem; font-weight: 500; color: #94A3B8; margin-bottom: 6px; }
.bento-kpi-value { font-size: 1.72rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.025em; line-height: 1.15; }
.bento-kpi-sub { font-size: 0.76rem; color: #7E879D; margin-top: 8px; }

.delta-pill { display: inline-flex; align-items: center; gap: 4px; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 700; margin-top: 8px; }
.delta-pos { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.28); }
.delta-neg { background: rgba(244, 63, 94, 0.14); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.28); }
.delta-neu { background: rgba(124, 92, 255, 0.16); color: #A78BFA; border: 1px solid rgba(124, 92, 255, 0.30); }
.delta-warn { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.30); }

.persona-hero {
    background: linear-gradient(135deg, rgba(24, 24, 36, 0.98), rgba(18, 18, 26, 0.95));
    border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 18px; padding: 20px 22px;
    position: relative; overflow: hidden; margin-bottom: 14px; animation: fadeSlideUp 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.persona-pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px; font-size: 0.85rem; font-weight: 700; letter-spacing: 0.01em; }

.glow-action-card {
    background: linear-gradient(135deg, #27225A 0%, #1B183B 55%, #161624 100%);
    border: 1px solid rgba(124, 92, 255, 0.45); border-radius: 18px; padding: 18px 22px;
    box-shadow: 0 12px 32px rgba(124, 92, 255, 0.16); margin-top: 12px;
    transition: transform 0.24s ease, box-shadow 0.24s ease; animation: fadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.glow-action-card:hover { transform: translateY(-2px); box-shadow: 0 16px 38px rgba(124, 92, 255, 0.26); }
.glow-action-eyebrow { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: #A78BFA; margin-bottom: 6px; }
.glow-action-text { font-size: 0.94rem; color: #F8FAFC; line-height: 1.55; margin: 0; }

.perf-row { margin-bottom: 14px; }
.perf-row:last-child { margin-bottom: 2px; }
.perf-header { display: flex; justify-content: space-between; align-items: center; font-size: 0.84rem; margin-bottom: 6px; }
.perf-name { color: #F1F5F9; font-weight: 600; }
.perf-stat { color: #CBD5E1; font-weight: 700; }
.perf-track { width: 100%; height: 11px; background: rgba(255, 255, 255, 0.05); border-radius: 999px; overflow: hidden; }
.perf-fill { height: 100%; border-radius: 999px; transform-origin: left center; animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both; }

.whatif-tile {
    background: #101018; border: 1px solid rgba(255, 255, 255, 0.075); border-radius: 14px;
    padding: 14px 16px; margin-bottom: 10px; transition: transform 0.22s ease, border-color 0.22s ease;
}
.whatif-tile:hover { transform: translateY(-2px); border-color: rgba(124, 92, 255, 0.35); }
.whatif-title { font-size: 0.86rem; font-weight: 700; color: #FFFFFF; margin-bottom: 4px; }
.whatif-desc { font-size: 0.8rem; color: #94A3B8; margin: 0; line-height: 1.45; }

.bench-tile { background: #101018; border: 1px solid rgba(255, 255, 255, 0.065); border-radius: 14px; padding: 12px 14px; height: 100%; }
.bench-label { font-size: 0.74rem; color: #8B92A5; font-weight: 600; margin-bottom: 4px; }
.bench-val { font-size: 1.18rem; font-weight: 700; color: #F8FAFC; }

.brand-footer {
    margin-top: 2.2rem; padding-top: 14px; border-top: 1px solid rgba(255, 255, 255, 0.06);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    color: #64748B; font-size: 0.78rem;
}
.brand-footer-left { display: flex; align-items: center; gap: 10px; }
.brand-footer-logo {
    height: 30px; width: auto; object-fit: contain; mix-blend-mode: lighten;
    filter: drop-shadow(0 0 6px rgba(244, 63, 94, 0.35)); pointer-events: none; user-select: none; -webkit-user-drag: none;
}
</style>
""",
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# 3. SEGMENT METADATA & PLAYBOOK
# -----------------------------------------------------------------------------
SEGMENT_DETAILS = {
    "VIP Wholesale / Anomalies": {
        "short": "VIP Wholesale",
        "icon": "💎",
        "badge": "💎 VIP Wholesale / Anomalies",
        "color": "#F43F5E",
        "grad": "linear-gradient(90deg, rgba(244,63,94,0.95), rgba(251,113,133,0.22))",
        "bg_tint": "rgba(244, 63, 94, 0.14)",
        "desc": "Extreme high-volume B2B wholesale buyers or unusual behavioral edge-cases isolated by the Stage-1 Isolation Forest gate.",
        "action": "Assign dedicated B2B account managers, offer tiered wholesale volume contracts, and audit low-spend edge-cases for return or service anomalies."
    },
    "Loyal Champions": {
        "short": "Loyal Champions",
        "icon": "🏆",
        "badge": "🏆 Loyal Champions",
        "color": "#10B981",
        "grad": "linear-gradient(90deg, rgba(16,185,129,0.95), rgba(52,211,153,0.22))",
        "bg_tint": "rgba(16, 185, 129, 0.14)",
        "desc": "Frequent, recent, high-spending retail shoppers with wide catalog engagement — the primary core retail revenue driver.",
        "action": "Enroll in VIP loyalty rewards and early seasonal catalog drops; avoid margin-eroding heavy discounts."
    },
    "Steady Core Shoppers": {
        "short": "Steady Core",
        "icon": "⚡",
        "badge": "⚡ Steady Core Shoppers",
        "color": "#38BDF8",
        "grad": "linear-gradient(90deg, rgba(56,189,248,0.95), rgba(124,92,255,0.25))",
        "bg_tint": "rgba(56, 189, 248, 0.14)",
        "desc": "Reliable mid-value repeat buyers with moderate recency and near-zero invoice cancellation rates.",
        "action": "Trigger personalized cross-sell bundles and free-shipping basket thresholds to upgrade them into Loyal Champions."
    },
    "High-Return / Risky Buyers": {
        "short": "High-Return Risk",
        "icon": "⚠️",
        "badge": "⚠️ High-Return / Risky Buyers",
        "color": "#F59E0B",
        "grad": "linear-gradient(90deg, rgba(245,158,11,0.95), rgba(251,191,36,0.22))",
        "bg_tint": "rgba(245, 158, 11, 0.14)",
        "desc": "Moderate-spend accounts exhibiting unusually high invoice cancellation rates (averaging ~39%).",
        "action": "Audit top-cancelled SKUs, improve product descriptions and packaging, and review return policy friction."
    },
    "Hibernating / Low-Value": {
        "short": "Hibernating",
        "icon": "🌙",
        "badge": "🌙 Hibernating / Low-Value",
        "color": "#94A3B8",
        "grad": "linear-gradient(90deg, rgba(148,163,184,0.85), rgba(148,163,184,0.18))",
        "bg_tint": "rgba(148, 163, 184, 0.14)",
        "desc": "Infrequent, low-spend buyers who have remained inactive for an extended time window.",
        "action": "Run automated low-cost email reactivation flows and suppress expensive paid retargeting spend."
    }
}

# -----------------------------------------------------------------------------
# 4. MODEL LOADER & CORE INFERENCE ENGINE
# -----------------------------------------------------------------------------
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "..", "models", "customer_segmentation_pipeline.joblib"),
    os.path.join(BASE_DIR, "models", "customer_segmentation_pipeline.joblib"),
    os.path.join(BASE_DIR, "customer_segmentation_pipeline.joblib"),
    os.path.join("models", "customer_segmentation_pipeline.joblib"),
    "customer_segmentation_pipeline.joblib",
]


@st.cache_resource
def load_model_bundle():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            hasher = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
            return joblib.load(path), os.path.abspath(path), hasher.hexdigest(), os.path.getsize(path) / 1024
    return None, None, None, None


bundle, model_path, sha_hex, size_kb = load_model_bundle()

if bundle is None:
    st.error("Model file `customer_segmentation_pipeline.joblib` not found. Place it inside `models/` or beside `app.py`.")
    st.stop()

EXPECTED_COLS = list(getattr(bundle["kmeans_pipeline"], "feature_names_in_", FEATURE_COLS))
STORE_BENCHMARK = bundle.get("store_benchmark", DEFAULT_STORE_BENCHMARK)
P95_MONETARY = float(bundle.get("p95_monetary", DEFAULT_P95_MONETARY))

DEMO_DF = pd.DataFrame([
    {"CustomerID": 14646, "Recency": 2,   "Frequency": 72, "Monetary": 279138.02, "AvgBasketValue": 3876.92,  "UniqueProducts": 699, "CancelRate": 0.04},
    {"CustomerID": 18102, "Recency": 1,   "Frequency": 60, "Monetary": 259657.30, "AvgBasketValue": 4327.62,  "UniqueProducts": 150, "CancelRate": 0.03},
    {"CustomerID": 12346, "Recency": 326, "Frequency": 1,  "Monetary": 77183.60,  "AvgBasketValue": 77183.60, "UniqueProducts": 1,   "CancelRate": 0.50},
    {"CustomerID": 12362, "Recency": 3,   "Frequency": 10, "Monetary": 5220.74,   "AvgBasketValue": 522.07,   "UniqueProducts": 264, "CancelRate": 0.00},
    {"CustomerID": 12347, "Recency": 2,   "Frequency": 7,  "Monetary": 4310.00,   "AvgBasketValue": 615.71,   "UniqueProducts": 103, "CancelRate": 0.00},
    {"CustomerID": 14334, "Recency": 17,  "Frequency": 8,  "Monetary": 2552.21,   "AvgBasketValue": 319.03,   "UniqueProducts": 98,  "CancelRate": 0.11},
    {"CustomerID": 12356, "Recency": 22,  "Frequency": 3,  "Monetary": 2811.43,   "AvgBasketValue": 937.14,   "UniqueProducts": 53,  "CancelRate": 0.00},
    {"CustomerID": 12360, "Recency": 52,  "Frequency": 3,  "Monetary": 2662.06,   "AvgBasketValue": 887.35,   "UniqueProducts": 129, "CancelRate": 0.00},
    {"CustomerID": 12348, "Recency": 75,  "Frequency": 4,  "Monetary": 1437.24,   "AvgBasketValue": 359.31,   "UniqueProducts": 21,  "CancelRate": 0.00},
    {"CustomerID": 13034, "Recency": 55,  "Frequency": 2,  "Monetary": 642.77,    "AvgBasketValue": 321.38,   "UniqueProducts": 37,  "CancelRate": 0.00},
    {"CustomerID": 12352, "Recency": 36,  "Frequency": 8,  "Monetary": 2506.04,   "AvgBasketValue": 313.26,   "UniqueProducts": 59,  "CancelRate": 0.38},
    {"CustomerID": 17462, "Recency": 60,  "Frequency": 2,  "Monetary": 675.69,    "AvgBasketValue": 337.84,   "UniqueProducts": 25,  "CancelRate": 0.33},
    {"CustomerID": 12350, "Recency": 310, "Frequency": 1,  "Monetary": 294.40,    "AvgBasketValue": 294.40,   "UniqueProducts": 16,  "CancelRate": 0.00},
    {"CustomerID": 15663, "Recency": 106, "Frequency": 1,  "Monetary": 138.14,    "AvgBasketValue": 138.14,   "UniqueProducts": 9,   "CancelRate": 0.00},
    {"CustomerID": 16482, "Recency": 16,  "Frequency": 1,  "Monetary": 220.62,    "AvgBasketValue": 220.62,   "UniqueProducts": 14,  "CancelRate": 0.00},
])


def format_customer_id(val):
    """Safely format both numeric (14646 / 14646.0) and alphanumeric (CUST-1042) IDs."""
    if pd.isna(val):
        return "N/A"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val).strip()


def run_predictions(df_batch):
    X = df_batch[EXPECTED_COLS].copy()
    iso_flags = bundle["anomaly_pipeline"].predict(X)
    all_dists = bundle["kmeans_pipeline"].transform(X)
    sorted_idx = np.argsort(all_dists, axis=1)
    sorted_dists = np.sort(all_dists, axis=1)

    preds, runners, margins, borderlines, actions = [], [], [], [], []
    for i in range(len(X)):
        if iso_flags[i] == -1:
            seg = "VIP Wholesale / Anomalies"
            runner = bundle["persona_map"][int(sorted_idx[i, 0])]
            margin_val = np.nan
            is_border = False
        else:
            p_id = int(sorted_idx[i, 0])
            r_id = int(sorted_idx[i, 1])
            seg = bundle["persona_map"][p_id]
            runner = bundle["persona_map"][r_id]
            margin_val = round(float(sorted_dists[i, 1] - sorted_dists[i, 0]), 4)
            is_border = margin_val < 0.15

        preds.append(seg)
        runners.append(runner)
        margins.append(margin_val if not np.isnan(margin_val) else None)
        borderlines.append(is_border)
        actions.append(SEGMENT_DETAILS[seg]["action"])

    out = df_batch.copy().reset_index(drop=True)
    out["Predicted_Segment"] = preds
    out["RunnerUp_Segment"] = runners
    out["Boundary_Margin"] = margins
    out["Is_Borderline"] = borderlines
    out["Recommended_Action"] = actions
    return out


def predict_single_detailed(payload):
    X = pd.DataFrame([payload])[EXPECTED_COLS]
    iso_flag = int(bundle["anomaly_pipeline"].predict(X)[0])
    dists = bundle["kmeans_pipeline"].transform(X)[0]
    sorted_idx = np.argsort(dists)
    sorted_dists = np.sort(dists)

    dist_map = {
        bundle["persona_map"][int(cid)]: round(float(dists[cid]), 4)
        for cid in range(len(dists))
    }

    if iso_flag == -1:
        seg = "VIP Wholesale / Anomalies"
        runner = bundle["persona_map"][int(sorted_idx[0])]
        margin = None
        is_border = False
    else:
        seg = bundle["persona_map"][int(sorted_idx[0])]
        runner = bundle["persona_map"][int(sorted_idx[1])]
        margin = round(float(sorted_dists[1] - sorted_dists[0]), 4)
        is_border = margin < 0.15

    return {
        "segment": seg,
        "runner_up": runner,
        "margin": margin,
        "is_borderline": is_border,
        "distances": dist_map,
    }


def predict_labels_batch(payloads):
    """Vectorized single-call batch inference for fast What-If counterfactual checks."""
    if not payloads:
        return []
    X = pd.DataFrame(payloads)[EXPECTED_COLS]
    iso_flags = bundle["anomaly_pipeline"].predict(X)
    km_ids = bundle["kmeans_pipeline"].predict(X)
    return [
        "VIP Wholesale / Anomalies" if iso_flags[i] == -1 else bundle["persona_map"][int(km_ids[i])]
        for i in range(len(payloads))
    ]


# -----------------------------------------------------------------------------
# 5. UI VISUAL HELPERS (POPOVER DRAWER, KPI CARDS, PLOTLY CHARTS, WHAT-IF)
# -----------------------------------------------------------------------------
def render_pipeline_popover():
    with st.popover("⚡ Pipeline & Specs", use_container_width=True):
        st.markdown("**Two-Stage Inference Engine**")
        st.caption("Stage 1: `IsolationForest (2%)` → Stage 2: `K-Means (K=4, 6D)`")
        st.markdown(
            f"- **Multi-Seed ARI:** `0.9967`\n"
            f"- **Bootstrap ARI:** `0.9349` (Min `0.8702`)\n"
            f"- **Silhouette (6D):** `0.2529` *(vs. GMM `0.1865`, Ward `0.2341`)*\n"
            f"- **Artifact Size:** `{size_kb:.1f} KB`"
        )
        st.caption("Live SHA-256 Preview:")
        st.code(f"{sha_hex[:24]}…", language="text")


def render_brand_footer():
    if LOGO_B64:
        footer_img = f"<img src='data:image/png;base64,{LOGO_B64}' class='brand-footer-logo' draggable='false' />"
    else:
        footer_img = ""
    st.markdown(
        f"<div class='brand-footer'>"
        f"<div class='brand-footer-left'>{footer_img}"
        f"<span><strong style='color:#CBD5E1;'>Retail Pulse</strong> • Crafted by <strong style='color:#E2E8F0;'>Mikail Radan (MR)</strong></span>"
        f"</div>"
        f"<span>UCI Online Retail Benchmark • IsolationForest + K-Means • © Mikail Radan</span>"
        f"</div>",
        unsafe_allow_html=True
    )


def render_kpi_card(label, value, badge_text="", badge_cls="delta-neu", sub=""):
    badge_html = f"<div class='delta-pill {badge_cls}'>{badge_text}</div>" if badge_text else ""
    sub_html = f"<div class='bento-kpi-sub'>{sub}</div>" if sub else ""
    html = (
        f"<div class='bento-kpi'>"
        f"<div><div class='bento-kpi-label'>{label}</div>"
        f"<div class='bento-kpi-value'>{value}</div></div>"
        f"<div>{badge_html}{sub_html}</div>"
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def benchmark_badge(val, bench, lower_is_better=False, suffix="vs store baseline"):
    if bench <= 0:
        return "At baseline", "delta-neu"
    pct = ((val - bench) / bench) * 100.0
    is_good = (pct <= 0) if lower_is_better else (pct >= 0)
    arrow = "▼" if pct < 0 else "▲"
    cls = "delta-pos" if is_good else "delta-neg"
    if abs(pct) < 3.0:
        cls = "delta-neu"
    return f"{arrow} {abs(pct):.0f}% {suffix}", cls


def normalize_radar(profile):
    freshness = 100.0 * max(0.0, 1.0 - (min(profile["Recency"], 365.0) / 365.0) ** 0.5)
    freq_score = 100.0 * min(np.log1p(profile["Frequency"]) / np.log1p(30.0), 1.0)
    mon_score = 100.0 * min(np.log1p(profile["Monetary"] / 50.0) / np.log1p(20000.0 / 50.0), 1.0)
    basket_score = 100.0 * min(np.log1p(profile["AvgBasketValue"] / 25.0) / np.log1p(4000.0 / 25.0), 1.0)
    sku_score = 100.0 * min(np.log1p(profile["UniqueProducts"]) / np.log1p(300.0), 1.0)
    reliability = 100.0 * (1.0 - min(max(profile["CancelRate"], 0.0), 1.0))
    return [freshness, freq_score, mon_score, basket_score, sku_score, reliability]


def build_radar_chart(customer_profile, seg_color, comp_profile=None, comp_name="UCI Store Baseline"):
    categories = ["Freshness", "Frequency", "Total Spend", "Avg Basket", "Catalog Breadth", "Reliability"]
    cust_vals = normalize_radar(customer_profile)
    base_prof = comp_profile if comp_profile is not None else STORE_BENCHMARK
    base_vals = normalize_radar(base_prof)

    cust_raw = [
        f"{customer_profile['Recency']:.0f} days",
        f"{customer_profile['Frequency']:.0f} orders",
        f"£{customer_profile['Monetary']:,.2f}",
        f"£{customer_profile['AvgBasketValue']:,.2f}",
        f"{customer_profile['UniqueProducts']:.0f} SKUs",
        f"{(1 - customer_profile['CancelRate']) * 100:.1f}% kept",
    ]
    base_raw = [
        f"{base_prof['Recency']:.0f} days",
        f"{base_prof['Frequency']:.0f} orders",
        f"£{base_prof['Monetary']:,.2f}",
        f"£{base_prof['AvgBasketValue']:,.2f}",
        f"{base_prof['UniqueProducts']:.0f} SKUs",
        f"{(1 - base_prof['CancelRate']) * 100:.1f}% kept",
    ]

    theta = categories + [categories[0]]
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=base_vals + [base_vals[0]],
        theta=theta,
        fill="toself",
        fillcolor="rgba(148, 163, 184, 0.12)",
        line=dict(color="#64748B", width=1.8, dash="dot"),
        name=comp_name,
        customdata=base_raw + [base_raw[0]],
        hovertemplate="<b>%{theta}</b><br>" + comp_name + ": %{customdata}<extra></extra>",
    ))

    r_int = int(seg_color[1:3], 16)
    g_int = int(seg_color[3:5], 16)
    b_int = int(seg_color[5:7], 16)

    fig.add_trace(go.Scatterpolar(
        r=cust_vals + [cust_vals[0]],
        theta=theta,
        fill="toself",
        fillcolor=f"rgba({r_int}, {g_int}, {b_int}, 0.24)",
        line=dict(color=seg_color, width=2.8),
        marker=dict(size=6, color=seg_color),
        name="Active Customer",
        customdata=cust_raw + [cust_raw[0]],
        hovertemplate="<b>%{theta}</b><br>Customer: %{customdata}<extra></extra>",
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=False,
                gridcolor="rgba(255,255,255,0.08)",
                linecolor="rgba(255,255,255,0.06)",
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.08)",
                linecolor="rgba(255,255,255,0.08)",
                tickfont=dict(color="#CBD5E1", size=11),
            ),
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color="#CBD5E1", size=11),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=38, r=38, t=22, b=36),
        height=300,
        hoverlabel=dict(bgcolor="#1C1C28", bordercolor=seg_color, font=dict(color="#F8FAFC")),
    )
    return fig


def build_centroid_distance_chart(dist_map):
    sorted_items = sorted(dist_map.items(), key=lambda kv: kv[1], reverse=True)
    names = [SEGMENT_DETAILS[k]["short"] for k, _ in sorted_items]
    vals = [v for _, v in sorted_items]
    colors = [SEGMENT_DETAILS[k]["color"] for k, _ in sorted_items]

    fig = go.Figure(go.Bar(
        x=vals,
        y=names,
        orientation="h",
        marker=dict(color=colors, opacity=0.88, line=dict(width=0)),
        text=[f"{v:.2f}" for v in vals],
        textposition="outside",
        textfont=dict(color="#E2E8F0", size=11),
        hovertemplate="<b>%{y}</b><br>Euclidean Distance: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Distance to Centroid (Lower = Closer Fit)",
            title_font=dict(color="#8B92A5", size=11),
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            range=[0, max(vals) * 1.24 if vals else 4],
        ),
        yaxis=dict(tickfont=dict(color="#E2E8F0", size=11)),
        margin=dict(l=10, r=28, t=12, b=36),
        height=240,
        hoverlabel=dict(bgcolor="#1C1C28", bordercolor="#7C5CFF", font=dict(color="#F8FAFC")),
    )
    return fig


def compute_what_if_scenarios(payload, current_seg):
    """Run vectorized single-batch counterfactual simulations through the serialized model."""
    scenarios = []
    base_basket = max(payload["AvgBasketValue"], 250.0)

    if current_seg == "High-Return / Risky Buyers":
        cr_steps = [round(max(float(cr), 0.0), 2) for cr in np.arange(max(payload["CancelRate"] - 0.05, 0.0), -0.001, -0.05)]
        cancel_cands = [dict(payload, CancelRate=cr) for cr in cr_steps]
        order_steps = list(range(1, 15))
        loyal_cands = [
            dict(
                payload,
                Recency=min(payload["Recency"], 14.0),
                Frequency=payload["Frequency"] + eo,
                Monetary=payload["Monetary"] + eo * base_basket,
                AvgBasketValue=(payload["Monetary"] + eo * base_basket) / (payload["Frequency"] + eo),
                UniqueProducts=payload["UniqueProducts"] + eo * 10,
                CancelRate=min(payload["CancelRate"], 0.12),
            )
            for eo in order_steps
        ]
        all_labels = predict_labels_batch(cancel_cands + loyal_cands)
        cancel_labels = all_labels[:len(cancel_cands)]
        loyal_labels = all_labels[len(cancel_cands):]

        for cr, new_seg in zip(cr_steps, cancel_labels):
            if new_seg in ("Steady Core Shoppers", "Loyal Champions"):
                scenarios.append({
                    "badge": "UPGRADE PATH",
                    "badge_cls": "delta-pos",
                    "title": f"Reduce Cancel Rate to ≤ {cr*100:.0f}% → {new_seg}",
                    "desc": f"Cutting cancellations from {payload['CancelRate']*100:.0f}% to {cr*100:.0f}% moves this buyer out of the risky tier immediately."
                })
                break

        for eo, new_seg in zip(order_steps, loyal_labels):
            if new_seg == "Loyal Champions":
                scenarios.append({
                    "badge": "GROWTH GOAL",
                    "badge_cls": "delta-neu",
                    "title": f"Resolve Returns + Add {eo} Orders (+£{eo * base_basket:,.0f}) → Loyal Champions",
                    "desc": "Fixing SKU satisfaction and winning recent repeat orders converts this account into a high-margin Champion."
                })
                break

    elif current_seg == "Hibernating / Low-Value":
        core_steps = list(range(1, 8))
        core_cands = [
            dict(
                payload,
                Recency=14.0,
                Frequency=payload["Frequency"] + eo,
                Monetary=payload["Monetary"] + eo * base_basket,
                AvgBasketValue=(payload["Monetary"] + eo * base_basket) / (payload["Frequency"] + eo),
                UniqueProducts=payload["UniqueProducts"] + eo * 12,
            )
            for eo in core_steps
        ]
        loyal_steps = list(range(2, 16))
        loyal_basket = max(base_basket, 320.0)
        loyal_cands = [
            dict(
                payload,
                Recency=10.0,
                Frequency=payload["Frequency"] + eo,
                Monetary=payload["Monetary"] + eo * loyal_basket,
                AvgBasketValue=(payload["Monetary"] + eo * loyal_basket) / (payload["Frequency"] + eo),
                UniqueProducts=payload["UniqueProducts"] + eo * 15,
            )
            for eo in loyal_steps
        ]
        all_labels = predict_labels_batch(core_cands + loyal_cands)
        core_labels = all_labels[:len(core_cands)]
        loyal_labels = all_labels[len(core_cands):]

        for eo, new_seg in zip(core_steps, core_labels):
            if new_seg in ("Steady Core Shoppers", "Loyal Champions"):
                scenarios.append({
                    "badge": "REACTIVATION",
                    "badge_cls": "delta-pos",
                    "title": f"Win Back with +{eo} Order(s) (+£{eo * base_basket:,.0f}) → {new_seg}",
                    "desc": "A timely win-back campaign generating a fresh order (Recency ≤ 14d) immediately reactivates this buyer."
                })
                break

        for eo, new_seg in zip(loyal_steps, loyal_labels):
            if new_seg == "Loyal Champions":
                scenarios.append({
                    "badge": "LONG-TERM TARGET",
                    "badge_cls": "delta-neu",
                    "title": f"Scale to +{eo} Orders (+£{eo * loyal_basket:,.0f}) → Loyal Champions",
                    "desc": "Expanding catalog discovery across repeat seasonal drops lifts this account into the top retail tier."
                })
                break

    elif current_seg == "Steady Core Shoppers":
        loyal_steps = list(range(1, 16))
        loyal_cands = [
            dict(
                payload,
                Recency=min(payload["Recency"], 14.0),
                Frequency=payload["Frequency"] + eo,
                Monetary=payload["Monetary"] + eo * base_basket,
                AvgBasketValue=(payload["Monetary"] + eo * base_basket) / (payload["Frequency"] + eo),
                UniqueProducts=payload["UniqueProducts"] + eo * 12,
            )
            for eo in loyal_steps
        ]
        churn_cand = dict(payload, Recency=payload["Recency"] + 140.0)
        all_labels = predict_labels_batch(loyal_cands + [churn_cand])
        loyal_labels = all_labels[:-1]
        churn_seg = all_labels[-1]

        for eo, new_seg in zip(loyal_steps, loyal_labels):
            if new_seg == "Loyal Champions":
                scenarios.append({
                    "badge": "UPGRADE PATH",
                    "badge_cls": "delta-pos",
                    "title": f"Add +{eo} Repeat Order(s) (+£{eo * base_basket:,.0f}) → Loyal Champions",
                    "desc": "Cross-selling new product categories while keeping recency under 14 days unlocks Champion status."
                })
                break

        if churn_seg != current_seg:
            scenarios.append({
                "badge": "CHURN ALERT",
                "badge_cls": "delta-warn",
                "title": f"140 Days Inactivity → Drops to {churn_seg}",
                "desc": "Schedule an automated reminder before 90 days of inactivity to prevent lifecycle slippage."
            })

    elif current_seg == "Loyal Champions":
        mults = [2, 3, 5, 8, 12, 20]
        vip_cands = [
            dict(
                payload,
                Recency=min(payload["Recency"], 5.0),
                Frequency=payload["Frequency"] * m,
                Monetary=payload["Monetary"] * m,
                AvgBasketValue=(payload["Monetary"] * m) / (payload["Frequency"] * m),
                UniqueProducts=min(payload["UniqueProducts"] * min(m, 4), 1500.0),
            )
            for m in mults
        ]
        risk_cand = dict(payload, CancelRate=0.40)
        all_labels = predict_labels_batch(vip_cands + [risk_cand])
        vip_labels = all_labels[:-1]
        risk_seg = all_labels[-1]

        for m, new_seg in zip(mults, vip_labels):
            if new_seg == "VIP Wholesale / Anomalies":
                scenarios.append({
                    "badge": "VIP EXPANSION",
                    "badge_cls": "delta-neu",
                    "title": f"Reach ~£{payload['Monetary'] * m:,.0f} Spend ({m}x Volume) → VIP Wholesale",
                    "desc": "Introduce B2B bulk tiers or trade discounts to test wholesale expansion potential."
                })
                break

        if risk_seg != current_seg:
            scenarios.append({
                "badge": "RISK GUARDRAIL",
                "badge_cls": "delta-warn",
                "title": f"If Cancel Rate Hits 40% → Shifts to {risk_seg}",
                "desc": "Protect Champion satisfaction with priority fulfillment and proactive quality checks."
            })

    else:  # VIP Wholesale / Anomalies
        if payload["Monetary"] >= P95_MONETARY:
            scenarios.append({
                "badge": "HIGH-VALUE WHALE",
                "badge_cls": "delta-pos",
                "title": f"Top 5% Commercial Account (Above £{P95_MONETARY:,.0f} P95 Cutoff)",
                "desc": "Isolated from regular retail clustering to prevent centroid distortion. Prioritize dedicated B2B retention."
            })
        else:
            scenarios.append({
                "badge": "EDGE-CASE AUDIT",
                "badge_cls": "delta-warn",
                "title": f"Behavioral Anomaly Below P95 Spend (£{P95_MONETARY:,.0f})",
                "desc": "Flagged by Isolation Forest due to unusual ratio combination (e.g., extreme recency, SKU count, or cancel rate). Recommend manual review."
            })

        if payload["CancelRate"] > 0.15:
            norm_seg = predict_labels_batch([dict(payload, CancelRate=0.05)])[0]
            scenarios.append({
                "badge": "NORMALIZATION TEST",
                "badge_cls": "delta-neu",
                "title": f"If Cancel Rate Drops to 5% → Classified as {norm_seg}",
                "desc": "Lowering cancellations reveals the account's underlying retail vs. wholesale behavior."
            })

    if not scenarios:
        scenarios.append({
            "badge": "STABLE PROFILE",
            "badge_cls": "delta-neu",
            "title": f"Firmly Anchored in {current_seg}",
            "desc": "Small single-metric tweaks do not shift this account's cluster assignment — indicating strong behavioral stability."
        })

    return scenarios


def build_batch_scatter_chart(res_df):
    fig = go.Figure()
    for seg in SEGMENT_ORDER:
        sub = res_df[res_df["Predicted_Segment"] == seg]
        if sub.empty:
            continue
        meta = SEGMENT_DETAILS[seg]
        id_text = sub["CustomerID"].apply(format_customer_id) if "CustomerID" in sub.columns else sub.index.astype(str)
        fig.add_trace(go.Scatter(
            x=sub["Frequency"],
            y=sub["Monetary"],
            mode="markers",
            name=meta["short"],
            marker=dict(
                size=np.clip(np.sqrt(sub["UniqueProducts"]) * 1.4 + 7, 8, 24),
                color=meta["color"],
                opacity=0.85,
                line=dict(color="#0B0B10", width=1.2),
            ),
            customdata=np.stack([id_text, sub["Recency"], sub["CancelRate"] * 100, sub["UniqueProducts"]], axis=-1),
            hovertemplate=(
                "<b>" + seg + "</b><br>"
                "ID/Row: %{customdata[0]}<br>"
                "Spend: £%{y:,.2f} | Orders: %{x}<br>"
                "Recency: %{customdata[1]:.0f}d | Cancel: %{customdata[2]:.1f}% | SKUs: %{customdata[3]:.0f}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Completed Orders (Log Scale)",
            type="log",
            title_font=dict(color="#8B92A5", size=11),
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(255,255,255,0.06)",
        ),
        yaxis=dict(
            title="Total Spend £ (Log Scale)",
            type="log",
            title_font=dict(color="#8B92A5", size=11),
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(255,255,255,0.06)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#CBD5E1", size=11),
        ),
        margin=dict(l=10, r=12, t=34, b=36),
        height=320,
        hoverlabel=dict(bgcolor="#1C1C28", bordercolor="#7C5CFF", font=dict(color="#F8FAFC")),
    )
    return fig


def build_revenue_wave_chart(res_df):
    ranked = res_df.sort_values("Monetary", ascending=False).reset_index(drop=True)
    x_idx = np.arange(1, len(ranked) + 1)
    cum_rev_pct = (ranked["Monetary"].cumsum() / max(ranked["Monetary"].sum(), 1e-9)) * 100.0
    cum_cust_pct = (x_idx / len(ranked)) * 100.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cum_cust_pct,
        y=cum_rev_pct,
        mode="lines+markers" if len(ranked) <= 40 else "lines",
        line=dict(color="#7C5CFF", width=3, shape="spline"),
        fill="tozeroy",
        fillcolor="rgba(124, 92, 255, 0.16)",
        marker=dict(size=5, color="#C4B5FD"),
        name="Cumulative Revenue %",
        hovertemplate="Top %{x:.1f}% of Buyers<br><b>%{y:.1f}% of Total Revenue</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 100],
        y=[0, 100],
        mode="lines",
        line=dict(color="rgba(148,163,184,0.35)", width=1.4, dash="dash"),
        name="Uniform Baseline",
        hoverinfo="skip",
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Cumulative Share of Customers (%)",
            title_font=dict(color="#8B92A5", size=11),
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(255,255,255,0.05)",
            range=[0, 102],
        ),
        yaxis=dict(
            title="Cumulative Revenue Share (%)",
            title_font=dict(color="#8B92A5", size=11),
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(255,255,255,0.06)",
            range=[0, 105],
        ),
        showlegend=False,
        margin=dict(l=10, r=12, t=16, b=36),
        height=290,
        hoverlabel=dict(bgcolor="#1C1C28", bordercolor="#7C5CFF", font=dict(color="#F8FAFC")),
    )
    return fig


def render_gradient_segment_bars(seg_summary, total_rev, total_n):
    rows_html = []
    for idx, seg in enumerate(SEGMENT_ORDER):
        if seg not in seg_summary.index:
            continue
        row = seg_summary.loc[seg]
        meta = SEGMENT_DETAILS[seg]
        rev_pct = (row["Total_Revenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
        cust_pct = (row["Customers"] / total_n * 100.0) if total_n > 0 else 0.0
        bar_w = max(rev_pct, 4.0)
        delay_s = idx * 0.07
        rows_html.append(
            f"<div class='perf-row'>"
            f"<div class='perf-header'>"
            f"<span class='perf-name'>{meta['icon']} {meta['short']} <span style='color:#64748B;font-weight:500;'>({int(row['Customers'])} • {cust_pct:.1f}%)</span></span>"
            f"<span class='perf-stat'>£{row['Total_Revenue']:,.0f} <span style='color:#94A3B8;font-weight:500;'>({rev_pct:.1f}%)</span></span>"
            f"</div>"
            f"<div class='perf-track'><div class='perf-fill' style='width:{bar_w:.1f}%;background:{meta['grad']};animation-delay:{delay_s:.2f}s;'></div></div>"
            f"</div>"
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 6. MINIMAL OPTRIXX SIDEBAR NAVIGATION + CENTERED MR CREST
# -----------------------------------------------------------------------------
with st.sidebar:
    if LOGO_B64:
        crest_html = f"<img src='data:image/png;base64,{LOGO_B64}' class='brand-crest-img' draggable='false' />"
    else:
        crest_html = "<div class='brand-mark'>🛒</div>"

    st.markdown(
        f"""
<div class="brand-box">
{crest_html}
<p class="brand-title">Retail Pulse</p>
<p class="brand-sub">by Mikail Radan • MR</p>
</div>
<div class="sidebar-section-label">Workspace</div>
""",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Workspace",
        [PAGE_SINGLE, PAGE_UPLOAD, PAGE_EXPLORE, PAGE_MANUAL],
        label_visibility="collapsed"
    )

    st.markdown(
        f"""
<div class="sidebar-footer-card">
<div style="font-size:0.72rem;font-weight:700;color:#A78BFA;letter-spacing:0.06em;text-transform:uppercase;"><span class="live-dot"></span>Pipeline Active</div>
<div style="font-size:0.84rem;color:#F8FAFC;font-weight:600;margin-top:4px;">IsolationForest + K-Means</div>
<div style="font-size:0.74rem;color:#94A3B8;margin-top:4px;">UCI Benchmark • 5 Personas<br>Artifact: {size_kb:.1f} KB (Loaded)</div>
</div>
""",
        unsafe_allow_html=True
    )

if "processed_data" not in st.session_state:
    st.session_state["processed_data"] = None
if "last_uploaded_key" not in st.session_state:
    st.session_state["last_uploaded_key"] = None
if "skipped_ood_count" not in st.session_state:
    st.session_state["skipped_ood_count"] = 0
if "pending_toast" not in st.session_state:
    st.session_state["pending_toast"] = None

if st.session_state["pending_toast"]:
    toast_msg, toast_icon = st.session_state["pending_toast"]
    st.toast(toast_msg, icon=toast_icon)
    st.session_state["pending_toast"] = None

# =============================================================================
# PAGE 1: SINGLE CUSTOMER PREDICTOR (LIVE BENTO WORKSPACE)
# =============================================================================
if page == PAGE_SINGLE:
    h_left, h_right = st.columns([3.2, 1.1])
    with h_left:
        st.title("Customer Persona Predictor")
        st.caption("Adjust RFM+ inputs for instant two-stage classification, radar benchmarking, and live What-If upgrade paths.")
    with h_right:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        render_pipeline_popover()

    defaults = {
        "in_recency": 15,
        "in_frequency": 7,
        "in_monetary": 2500.0,
        "in_unique": 90,
        "in_cancel": 0.08,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    def set_preset(r, f, m, u, c, label):
        st.session_state["in_recency"] = r
        st.session_state["in_frequency"] = f
        st.session_state["in_monetary"] = m
        st.session_state["in_unique"] = u
        st.session_state["in_cancel"] = c
        st.session_state["pending_toast"] = (f"Loaded {label} preset profile", "✨")

    left_col, right_col = st.columns([1.05, 1.95], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Quick Presets")
            st.caption("Load a representative UCI customer archetype:")
            p1, p2 = st.columns(2)
            p1.button("💎 VIP Whale", on_click=set_preset, args=(2, 72, 279138.0, 699, 0.04, "VIP Whale"), use_container_width=True)
            p2.button("🏆 Champion", on_click=set_preset, args=(15, 8, 3200.0, 95, 0.08, "Loyal Champion"), use_container_width=True)
            p3, p4 = st.columns(2)
            p3.button("⚠️ High-Return", on_click=set_preset, args=(60, 2, 675.0, 25, 0.35, "High-Return Buyer"), use_container_width=True)
            p4.button("🌙 Hibernating", on_click=set_preset, args=(220, 1, 140.0, 9, 0.00, "Hibernating Buyer"), use_container_width=True)
            st.button("⚡ Steady Core Shopper", on_click=set_preset, args=(55, 2, 640.0, 35, 0.00, "Steady Core"), use_container_width=True)

        with st.container(border=True):
            st.markdown("#### RFM+ Profile Inputs")
            recency = st.number_input("Recency (Days since last order)", min_value=0, max_value=1500, step=1, key="in_recency")
            frequency = st.number_input("Frequency (Completed orders)", min_value=1, max_value=1000, step=1, key="in_frequency")
            monetary = st.number_input("Monetary (Total spend in £)", min_value=0.01, max_value=1000000.0, step=50.0, format="%.2f", key="in_monetary")
            unique_products = st.number_input("Unique Products (Distinct SKUs)", min_value=1, max_value=5000, step=1, key="in_unique")
            cancel_rate = st.slider("Cancellation Rate (0.00 – 1.00)", min_value=0.0, max_value=1.0, step=0.01, key="in_cancel")
            avg_basket = monetary / frequency

            st.markdown(
                f"<div class='bench-tile' style='margin-top:10px;display:flex;justify-content:space-between;align-items:center;'>"
                f"<span class='bench-label' style='margin:0;'>Auto Avg Basket Value</span>"
                f"<span class='bench-val'>£{avg_basket:,.2f}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

    payload = {
        "Recency": float(recency),
        "Frequency": float(frequency),
        "Monetary": float(monetary),
        "AvgBasketValue": float(avg_basket),
        "UniqueProducts": float(unique_products),
        "CancelRate": float(cancel_rate),
    }
    res = predict_single_detailed(payload)
    seg = res["segment"]
    meta = SEGMENT_DETAILS[seg]

    with right_col:
        stage_text = "Stage 1 • Isolation Forest Anomaly Gate" if seg == "VIP Wholesale / Anomalies" else "Stage 2 • Full 6D K-Means Cluster"
        border_badge = (
            f"<span class='delta-pill delta-warn' style='margin-top:0;'>Borderline (Close to {res['runner_up']})</span>"
            if res["is_borderline"]
            else f"<span class='delta-pill delta-neu' style='margin-top:0;'>{stage_text}</span>"
        )
        st.markdown(
            f"<div class='persona-hero' style='border-left:4px solid {meta['color']};'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>"
            f"<span class='persona-pill' style='background:{meta['bg_tint']};color:{meta['color']};border:1px solid {meta['color']}55;'>{meta['badge']}</span>"
            f"{border_badge}"
            f"</div>"
            f"<p style='margin:12px 0 0 0;color:#CBD5E1;font-size:0.9rem;line-height:1.5;'>{meta['desc']}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

        spend_txt, spend_cls = benchmark_badge(monetary, STORE_BENCHMARK["Monetary"], lower_is_better=False)
        rec_txt, rec_cls = benchmark_badge(recency, STORE_BENCHMARK["Recency"], lower_is_better=True)

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card(
                "Lifetime Spend",
                f"£{monetary:,.2f}",
                badge_text=spend_txt,
                badge_cls=spend_cls,
                sub=f"Store baseline: £{STORE_BENCHMARK['Monetary']:,.2f}",
            )
        with k2:
            render_kpi_card(
                "Recency Window",
                f"{int(recency)} days",
                badge_text=rec_txt,
                badge_cls=rec_cls,
                sub=f"Store baseline: {int(STORE_BENCHMARK['Recency'])} days",
            )
        with k3:
            if res["margin"] is None:
                render_kpi_card(
                    "Closest Retail Fit",
                    SEGMENT_DETAILS[res["runner_up"]]["short"],
                    badge_text="Isolated Outlier",
                    badge_cls="delta-neg",
                    sub="Quarantined before K-Means",
                )
            else:
                m_cls = "delta-warn" if res["is_borderline"] else "delta-pos"
                m_txt = "Borderline (< 0.15)" if res["is_borderline"] else "Clear Separation"
                render_kpi_card(
                    "Boundary Margin",
                    f"{res['margin']:.4f}",
                    badge_text=m_txt,
                    badge_cls=m_cls,
                    sub=f"Runner-up: {SEGMENT_DETAILS[res['runner_up']]['short']}",
                )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        g1, g2 = st.columns([1.2, 1.0])
        with g1:
            with st.container(border=True):
                st.markdown("**Behavioral Fingerprint vs. UCI Store Baseline**")
                st.plotly_chart(build_radar_chart(payload, meta["color"], comp_name="UCI Store Baseline"), use_container_width=True, config={"displayModeBar": False})
        with g2:
            with st.container(border=True):
                st.markdown("**Cluster Centroid Distances (6D Scaled)**")
                st.plotly_chart(build_centroid_distance_chart(res["distances"]), use_container_width=True, config={"displayModeBar": False})

                freq_txt, freq_cls = benchmark_badge(frequency, STORE_BENCHMARK["Frequency"], suffix="vs base")
                sku_txt, sku_cls = benchmark_badge(unique_products, STORE_BENCHMARK["UniqueProducts"], suffix="vs base")
                st.markdown(
                    f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin-top:4px;'>"
                    f"<span class='delta-pill {freq_cls}' style='margin-top:0;'>Orders: {freq_txt}</span>"
                    f"<span class='delta-pill {sku_cls}' style='margin-top:0;'>SKUs: {sku_txt}</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )

        with st.container(border=True):
            st.markdown("**🎯 Live What-If Upgrade & Retention Simulator** *(batch-verified against serialized pipeline)*")
            scenarios = compute_what_if_scenarios(payload, seg)
            sc_cols = st.columns(len(scenarios))
            for idx, sc in enumerate(scenarios):
                with sc_cols[idx]:
                    st.markdown(
                        f"<div class='whatif-tile' style='margin-bottom:0;height:100%;'>"
                        f"<span class='delta-pill {sc['badge_cls']}' style='margin-top:0;margin-bottom:8px;'>{sc['badge']}</span>"
                        f"<div class='whatif-title'>{sc['title']}</div>"
                        f"<p class='whatif-desc'>{sc['desc']}</p>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

        st.markdown(
            f"<div class='glow-action-card'>"
            f"<div class='glow-action-eyebrow'>Recommended Commercial Strategy</div>"
            f"<p class='glow-action-text'>{meta['action']}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

# =============================================================================
# PAGE 2: UPLOAD BATCH DATASET (OPTRIXX EXECUTIVE DASHBOARD)
# =============================================================================
elif page == PAGE_UPLOAD:
    hdr_l, hdr_m, hdr_r = st.columns([2.8, 1.0, 1.15])
    with hdr_l:
        st.title("Batch Segmentation Dashboard")
        st.caption("Upload a customer RFM+ CSV to score every account with OOD guardrails, Pareto analytics, and enriched export.")
    with hdr_m:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        render_pipeline_popover()
    with hdr_r:
        if st.session_state["processed_data"] is not None:
            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Export Enriched CSV ↗",
                data=st.session_state["processed_data"].to_csv(index=False).encode("utf-8"),
                file_name="segmented_customers_enriched.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

    with st.container(border=True):
        up_l, up_r = st.columns([2.2, 1.2], gap="large")
        with up_l:
            uploaded_file = st.file_uploader(
                "Drop your customer CSV file here",
                type=["csv"],
                help="Required columns: Recency, Frequency, Monetary, UniqueProducts, CancelRate (numeric or string CustomerID & AvgBasketValue optional)."
            )
        with up_r:
            st.markdown("**Quick Start Assets**")
            st.caption("Test the dashboard instantly with 15 real UCI archetypes or download the schema template.")
            if st.button("⚡ Load 15-Customer Demo Dataset", type="primary", use_container_width=True):
                st.session_state["processed_data"] = run_predictions(DEMO_DF)
                st.session_state["skipped_ood_count"] = 0
                st.session_state["last_uploaded_key"] = None
                st.session_state["pending_toast"] = ("Scored 15 UCI demo customer profiles!", "⚡")
                st.rerun()
            st.download_button(
                "📄 Download Sample CSV Template",
                data=DEMO_DF.to_csv(index=False).encode("utf-8"),
                file_name="sample_customers_template.csv",
                mime="text/csv",
                use_container_width=True
            )

    if uploaded_file is None:
        st.session_state["last_uploaded_key"] = None
    else:
        file_key = (uploaded_file.name, uploaded_file.size)
        if file_key != st.session_state["last_uploaded_key"]:
            try:
                raw_df = pd.read_csv(uploaded_file)
            except Exception as err:
                st.error(f"Could not read CSV file: {err}")
                st.stop()

            if "AvgBasketValue" not in raw_df.columns and {"Monetary", "Frequency"}.issubset(raw_df.columns):
                raw_df["AvgBasketValue"] = (
                    pd.to_numeric(raw_df["Monetary"], errors="coerce") /
                    pd.to_numeric(raw_df["Frequency"], errors="coerce").replace(0, np.nan)
                )

            missing = [c for c in FEATURE_COLS if c not in raw_df.columns]
            if missing:
                st.error(f"Missing required columns: `{missing}`")
            else:
                num_df = raw_df.copy()
                for c in FEATURE_COLS:
                    num_df[c] = pd.to_numeric(num_df[c], errors="coerce")

                valid_mask = (
                    num_df[FEATURE_COLS].notna().all(axis=1) &
                    (num_df["Recency"] >= 0) &
                    (num_df["Frequency"] >= 1) &
                    (num_df["Monetary"] > 0) &
                    (num_df["AvgBasketValue"] > 0) &
                    (num_df["UniqueProducts"] >= 1) &
                    (num_df["CancelRate"] >= 0.0) &
                    (num_df["CancelRate"] <= 1.0)
                )
                skipped = int((~valid_mask).sum())
                st.session_state["skipped_ood_count"] = skipped

                clean_df = num_df[valid_mask].copy()
                if len(clean_df) == 0:
                    st.error(f"No valid customer rows remain after OOD validation (blocked {skipped:,} row(s)).")
                else:
                    st.session_state["processed_data"] = run_predictions(clean_df)
                    st.session_state["last_uploaded_key"] = file_key
                    st.session_state["pending_toast"] = (f"Classified {len(clean_df):,} customers from {uploaded_file.name}", "✅")
                    st.rerun()

    # Persistent OOD Guardrail alert (survives st.rerun cleanly)
    if st.session_state.get("skipped_ood_count", 0) > 0:
        st.warning(
            f"OOD Guardrail skipped **{st.session_state['skipped_ood_count']:,}** invalid, out-of-range, or missing row(s) during validation."
        )

    if st.session_state["processed_data"] is not None:
        res_df = st.session_state["processed_data"]
        total_rev = float(res_df["Monetary"].sum())
        total_n = len(res_df)
        top_tiers_mask = res_df["Predicted_Segment"].isin(["VIP Wholesale / Anomalies", "Loyal Champions"])
        top_rev_pct = (res_df.loc[top_tiers_mask, "Monetary"].sum() / total_rev * 100.0) if total_rev > 0 else 0.0
        top_cust_pct = (top_tiers_mask.sum() / total_n * 100.0) if total_n > 0 else 0.0

        risky_n = int((res_df["Predicted_Segment"] == "High-Return / Risky Buyers").sum())
        border_n = int(res_df["Is_Borderline"].sum())
        skipped_n = int(st.session_state.get("skipped_ood_count", 0))
        attention_total = risky_n + border_n + skipped_n

        k1, k2, k3 = st.columns([1.45, 1.05, 1.05])
        with k1:
            render_kpi_card(
                "Total Verified Batch Revenue",
                f"£{total_rev:,.2f}",
                badge_text=f"▲ {total_n:,} Customers Scored",
                badge_cls="delta-pos",
                sub=f"Median customer spend: £{res_df['Monetary'].median():,.2f}",
            )
        with k2:
            render_kpi_card(
                "Top-Tier Pareto Share",
                f"{top_rev_pct:.1f}%",
                badge_text=f"{top_cust_pct:.1f}% of buyers",
                badge_cls="delta-neu",
                sub="VIP Wholesale + Loyal Champions",
            )
        with k3:
            att_cls = "delta-warn" if attention_total > 0 else "delta-pos"
            render_kpi_card(
                "Needs Attention",
                f"{attention_total:,}",
                badge_text=f"{risky_n} Risky • {border_n} Borderline",
                badge_cls=att_cls,
                sub=f"OOD rows blocked: {skipped_n}",
            )

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

        seg_summary = (
            res_df.groupby("Predicted_Segment")
            .agg(
                Customers=("Monetary", "count"),
                Total_Revenue=("Monetary", "sum"),
                Median_Spend=("Monetary", "median"),
                Mean_CancelRate=("CancelRate", "mean")
            )
        )

        b_left, b_right = st.columns([1.05, 1.55], gap="medium")
        with b_left:
            with st.container(border=True):
                st.markdown("#### Segment Performance")
                st.caption("Share of batch revenue & customer volume across all 5 personas:")
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                render_gradient_segment_bars(seg_summary, total_rev, total_n)

                st.markdown(
                    "<div class='glow-action-card' style='margin-top:18px;padding:14px 16px;'>"
                    "<div class='glow-action-eyebrow'>Next Step</div>"
                    "<p class='glow-action-text' style='font-size:0.84rem;'>Switch to <b>Search & Explore Row-by-Row</b> to drill down into any individual customer and inspect their radar profile.</p>"
                    "</div>",
                    unsafe_allow_html=True
                )

        with b_right:
            with st.container(border=True):
                tab_scatter, tab_pareto = st.tabs(["✨ Customer Map (Orders vs. Spend)", "📈 Cumulative Revenue Curve (Pareto)"])
                with tab_scatter:
                    st.plotly_chart(build_batch_scatter_chart(res_df), use_container_width=True, config={"displayModeBar": False})
                with tab_pareto:
                    st.plotly_chart(build_revenue_wave_chart(res_df), use_container_width=True, config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("#### Classified Customer Ledger")
            display_df = res_df.copy()
            if "CustomerID" in display_df.columns:
                display_df["CustomerID"] = display_df["CustomerID"].apply(format_customer_id)
            display_df["Cancel_Pct"] = display_df["CancelRate"] * 100.0
            cols_to_show = [c for c in ["CustomerID", "Predicted_Segment", "Monetary", "Frequency", "Recency", "Cancel_Pct", "Is_Borderline"] if c in display_df.columns]
            max_mon = float(max(display_df["Monetary"].max(), 1.0))

            st.dataframe(
                display_df[cols_to_show],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "CustomerID": st.column_config.TextColumn("Customer ID"),
                    "Predicted_Segment": st.column_config.TextColumn("AI Persona"),
                    "Monetary": st.column_config.ProgressColumn(
                        "Total Spend (£)",
                        min_value=0.0,
                        max_value=max_mon,
                        format="£%.0f",
                    ),
                    "Frequency": st.column_config.NumberColumn("Orders", format="%d"),
                    "Recency": st.column_config.NumberColumn("Recency (d)", format="%d"),
                    "Cancel_Pct": st.column_config.ProgressColumn(
                        "Cancel Rate",
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    ),
                    "Is_Borderline": st.column_config.CheckboxColumn("Borderline"),
                }
            )

# =============================================================================
# PAGE 3: SEARCH & EXPLORE ROW-BY-ROW
# =============================================================================
elif page == PAGE_EXPLORE:
    eh_l, eh_r = st.columns([3.2, 1.1])
    with eh_l:
        st.title("Customer Explorer")
        st.caption("Filter any segment and inspect individual customer records with dual benchmarking against your batch and the UCI store baseline.")
    with eh_r:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        render_pipeline_popover()

    if st.session_state["processed_data"] is None:
        with st.container(border=True):
            st.info("No batch dataset loaded yet. Upload a CSV on **Page 2** or load the built-in 15-customer demo dataset below.")
            if st.button("⚡ Load Demo Dataset Now", type="primary"):
                st.session_state["processed_data"] = run_predictions(DEMO_DF)
                st.session_state["skipped_ood_count"] = 0
                st.session_state["last_uploaded_key"] = None
                st.session_state["pending_toast"] = ("Loaded 15 UCI demo customers for exploration!", "⚡")
                st.rerun()
    else:
        data = st.session_state["processed_data"]

        with st.container(border=True):
            f1, f2 = st.columns([1, 2.2])
            with f1:
                seg_options = ["All Segments"] + [s for s in SEGMENT_ORDER if s in data["Predicted_Segment"].values]
                selected_seg_filter = st.selectbox("Filter by Persona", seg_options)
            filtered = data if selected_seg_filter == "All Segments" else data[data["Predicted_Segment"] == selected_seg_filter].reset_index(drop=True)

            with f2:
                if "CustomerID" in filtered.columns and filtered["CustomerID"].notna().any():
                    labels = [
                        f"Row {i}  |  ID: {format_customer_id(row['CustomerID'])}  —  £{row['Monetary']:,.2f}  ({SEGMENT_DETAILS[row['Predicted_Segment']]['short']})"
                        for i, row in filtered.iterrows()
                    ]
                else:
                    labels = [
                        f"Row {i}  —  £{row['Monetary']:,.2f}  ({SEGMENT_DETAILS[row['Predicted_Segment']]['short']})"
                        for i, row in filtered.iterrows()
                    ]
                picked_pos = st.selectbox("Select Customer to Inspect", range(len(filtered)), format_func=lambda idx: labels[idx])

        customer = filtered.iloc[picked_pos]
        seg = customer["Predicted_Segment"]
        meta = SEGMENT_DETAILS[seg]
        cust_title = (
            f"Customer {format_customer_id(customer['CustomerID'])}"
            if "CustomerID" in customer and pd.notna(customer["CustomerID"])
            else f"Customer Row #{picked_pos}"
        )

        cust_profile = {
            "Recency": float(customer["Recency"]),
            "Frequency": float(customer["Frequency"]),
            "Monetary": float(customer["Monetary"]),
            "AvgBasketValue": float(customer["AvgBasketValue"]),
            "UniqueProducts": float(customer["UniqueProducts"]),
            "CancelRate": float(customer["CancelRate"]),
        }
        batch_baseline_profile = {
            "Recency": float(data["Recency"].median()),
            "Frequency": float(data["Frequency"].median()),
            "Monetary": float(data["Monetary"].median()),
            "AvgBasketValue": float(data["AvgBasketValue"].median()),
            "UniqueProducts": float(data["UniqueProducts"].median()),
            "CancelRate": float(data["CancelRate"].mean()),
        }

        st.markdown(
            f"<div class='persona-hero' style='border-left:4px solid {meta['color']};'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>"
            f"<div style='font-size:1.35rem;font-weight:800;color:#FFFFFF;'>{cust_title}</div>"
            f"<span class='persona-pill' style='background:{meta['bg_tint']};color:{meta['color']};border:1px solid {meta['color']}55;'>{meta['badge']}</span>"
            f"</div>"
            f"<p style='margin:10px 0 0 0;color:#CBD5E1;font-size:0.88rem;'>{meta['desc']}</p>"
            f"</div>",
            unsafe_allow_html=True
        )

        spend_b_txt, spend_b_cls = benchmark_badge(cust_profile["Monetary"], batch_baseline_profile["Monetary"], suffix="vs batch")
        rec_s_txt, rec_s_cls = benchmark_badge(cust_profile["Recency"], STORE_BENCHMARK["Recency"], lower_is_better=True, suffix="vs store")
        freq_s_txt, freq_s_cls = benchmark_badge(cust_profile["Frequency"], STORE_BENCHMARK["Frequency"], suffix="vs store")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Total Lifetime Spend", f"£{cust_profile['Monetary']:,.2f}", badge_text=spend_b_txt, badge_cls=spend_b_cls, sub=f"Batch median: £{batch_baseline_profile['Monetary']:,.2f}")
        with c2:
            render_kpi_card("Completed Orders", f"{int(cust_profile['Frequency']):,}", badge_text=freq_s_txt, badge_cls=freq_s_cls, sub=f"Avg basket: £{cust_profile['AvgBasketValue']:,.2f}")
        with c3:
            render_kpi_card("Recency Window", f"{int(cust_profile['Recency'])} days", badge_text=rec_s_txt, badge_cls=rec_s_cls, sub=f"Distinct SKUs: {int(cust_profile['UniqueProducts']):,}")
        with c4:
            c_pct = cust_profile["CancelRate"] * 100.0
            c_cls = "delta-neg" if c_pct >= 20 else ("delta-warn" if c_pct > 5 else "delta-pos")
            c_lbl = "High Risk" if c_pct >= 20 else ("Moderate" if c_pct > 5 else "Clean Record")
            render_kpi_card("Cancel Rate", f"{c_pct:.1f}%", badge_text=c_lbl, badge_cls=c_cls, sub=f"UCI store avg: {STORE_BENCHMARK['CancelRate']*100:.1f}%")

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        ex_l, ex_r = st.columns([1.2, 1.15], gap="medium")
        with ex_l:
            with st.container(border=True):
                st.markdown("**Customer Fingerprint vs. Uploaded Batch Baseline**")
                st.plotly_chart(
                    build_radar_chart(cust_profile, meta["color"], comp_profile=batch_baseline_profile, comp_name="Batch Baseline"),
                    use_container_width=True,
                    config={"displayModeBar": False}
                )
        with ex_r:
            with st.container(border=True):
                st.markdown("**Assignment Stability & Risk Audit**")
                if seg == "VIP Wholesale / Anomalies" or pd.isna(customer["Boundary_Margin"]):
                    st.markdown(
                        f"<div class='whatif-tile'>"
                        f"<span class='delta-pill delta-neg' style='margin-top:0;margin-bottom:6px;'>STAGE-1 ANOMALY GATE</span>"
                        f"<div class='whatif-title'>Isolated by Isolation Forest (2% Gate)</div>"
                        f"<p class='whatif-desc'>Closest regular retail persona would be <b>{customer['RunnerUp_Segment']}</b>.</p>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    b_cls = "delta-warn" if customer["Is_Borderline"] else "delta-pos"
                    b_txt = "BORDERLINE (< 0.15 MARGIN)" if customer["Is_Borderline"] else "CLEAR CLUSTER FIT"
                    st.markdown(
                        f"<div class='whatif-tile'>"
                        f"<span class='delta-pill {b_cls}' style='margin-top:0;margin-bottom:6px;'>{b_txt}</span>"
                        f"<div class='whatif-title'>Centroid Separation Margin: {float(customer['Boundary_Margin']):.4f}</div>"
                        f"<p class='whatif-desc'>Runner-up cluster: <b>{customer['RunnerUp_Segment']}</b>.</p>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f"<div class='glow-action-card'>"
                    f"<div class='glow-action-eyebrow'>Tailored Marketing Action</div>"
                    f"<p class='glow-action-text'>{meta['action']}</p>"
                    f"</div>",
                    unsafe_allow_html=True
                )

        with st.container(border=True):
            st.markdown(f"#### Filtered Segment Ledger ({len(filtered):,} customers)")
            f_disp = filtered.copy()
            if "CustomerID" in f_disp.columns:
                f_disp["CustomerID"] = f_disp["CustomerID"].apply(format_customer_id)
            f_disp["Cancel_Pct"] = f_disp["CancelRate"] * 100.0
            show_cols = [c for c in ["CustomerID", "Predicted_Segment", "Monetary", "Frequency", "Recency", "AvgBasketValue", "UniqueProducts", "Cancel_Pct", "Boundary_Margin", "Is_Borderline"] if c in f_disp.columns]
            max_f_mon = float(max(f_disp["Monetary"].max(), 1.0))
            st.dataframe(
                f_disp[show_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "CustomerID": st.column_config.TextColumn("Customer ID"),
                    "Predicted_Segment": st.column_config.TextColumn("AI Persona"),
                    "Monetary": st.column_config.ProgressColumn("Spend (£)", min_value=0.0, max_value=max_f_mon, format="£%.0f"),
                    "AvgBasketValue": st.column_config.NumberColumn("Avg Basket (£)", format="£%.2f"),
                    "Cancel_Pct": st.column_config.ProgressColumn("Cancel %", min_value=0.0, max_value=100.0, format="%.1f%%"),
                    "Boundary_Margin": st.column_config.NumberColumn("Margin", format="%.4f"),
                    "Is_Borderline": st.column_config.CheckboxColumn("Borderline"),
                }
            )

# =============================================================================
# PAGE 4: USER GUIDE & MODEL SPECS
# =============================================================================
elif page == PAGE_MANUAL:
    st.title("User Guide & Model Specifications")
    st.caption("UCI Online Retail benchmark personas, verified ARI clustering stability, honest limitations, and live SHA-256 integrity audit.")

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Multi-Seed Stability", "0.9967", badge_text="Mean ARI (5 Seeds)", badge_cls="delta-pos", sub="Near-identical partitions")
    with s2:
        render_kpi_card("Bootstrap Stability", "0.9349", badge_text="Min ARI: 0.8702", badge_cls="delta-pos", sub="20 resampling iterations")
    with s3:
        render_kpi_card("Silhouette Score", "0.2529", badge_text="Full 6D Scaled Space", badge_cls="delta-neu", sub="Outperforms GMM (0.1865) & Ward (0.2341)")
    with s4:
        render_kpi_card("Serialized Artifact", f"{size_kb:.1f} KB", badge_text="SHA-256 Computed", badge_cls="delta-pos", sub="zlib compress=3 (< 1 MB)")

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### 1. Benchmark Persona Reference (UCI Online Retail — 4,334 Customers)")
        bench_df = pd.DataFrame([
            {"Segment": "💎 VIP Wholesale / Anomalies", "Share of Buyers": "2.01% (87)",     "Share of Revenue": "35.29% (£3.08M)", "Median Spend": "£18,641", "Median Orders": 27, "Mean Cancel": "25%"},
            {"Segment": "🏆 Loyal Champions",           "Share of Buyers": "25.84% (1,120)", "Share of Revenue": "42.95% (£3.75M)", "Median Spend": "£2,534",  "Median Orders": 7,  "Mean Cancel": "14%"},
            {"Segment": "⚡ Steady Core Shoppers",      "Share of Buyers": "32.26% (1,398)", "Share of Revenue": "12.26% (£1.07M)", "Median Spend": "£600",    "Median Orders": 2,  "Mean Cancel": "0%"},
            {"Segment": "⚠️ High-Return / Risky Buyers","Share of Buyers": "16.27% (705)",   "Share of Revenue": "7.18% (£627K)",   "Median Spend": "£700",    "Median Orders": 2,  "Mean Cancel": "39%"},
            {"Segment": "🌙 Hibernating / Low-Value",   "Share of Buyers": "23.63% (1,024)", "Share of Revenue": "2.33% (£204K)",   "Median Spend": "£177",    "Median Orders": 1,  "Mean Cancel": "1%"},
        ])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    g_l, g_r = st.columns([1.25, 1.0], gap="medium")
    with g_l:
        with st.container(border=True):
            st.markdown("#### 2. Operational Manual & Pipeline Architecture")
            with st.expander("How to use each workspace page", expanded=True):
                st.markdown(
                    """
- **Page 1 (Single Customer Predictor):** Tweak RFM+ inputs or pick a preset for instant classification, radar fingerprinting against the UCI store baseline, centroid distance comparison, and batch-verified What-If upgrade paths.
- **Page 2 (Upload Batch Dataset):** Upload any CSV containing `Recency`, `Frequency`, `Monetary`, `UniqueProducts`, and `CancelRate` (numeric or alphanumeric `CustomerID` and `AvgBasketValue` optional). Inspect Pareto concentration, segment performance bars, interactive scatter plots, and export the enriched CSV.
- **Page 3 (Search & Explore Row-by-Row):** Filter by persona and audit individual customers with dual benchmarking against your uploaded batch baseline and UCI store baseline.
                    """
                )
            with st.expander("Two-stage pipeline, OOD guardrails & honest limitations"):
                st.markdown(
                    f"""
- **Preprocessing:** `FunctionTransformer(np.log1p)` → `StandardScaler()` neutralizes extreme skewness (`AvgBasketValue`: `41.46 → 0.28`) and scaling distortion.
- **Stage 1 — Anomaly Gate:** `IsolationForest(contamination=0.02)` selected via a `1%–5%` sensitivity sweep as a reasonable, pragmatic choice to quarantine extreme wholesale accounts (`35.29%` of revenue; P95 cutoff: `£{P95_MONETARY:,.2f}`).
- **Stage 2 — Segmentation & Benchmark:** `K-Means(K=4)` in the full 6D scaled space (`Silhouette = 0.2529`, `CH = 1,718.5`) outperformed `GMM` (`0.1865`) and `Agglomerative Ward` (`0.2341`), with seed-invariant dynamic persona mapping (`build_persona_map()`).
- **OOD Guardrails:** Rows with `Recency < 0`, `Frequency < 1`, `Monetary <= 0`, `UniqueProducts < 1`, or `CancelRate` outside `[0, 1]` are automatically blocked and reported.
- **Honest Limitations:** `Monetary` reflects **Gross Completed Spend** without upstream credit-note netting (UCI full-reversal accounts `12346` & `16446` remain quarantined in Stage 1); retaining `AvgBasketValue` adds deliberate order-value weighting (`6D vs. 5D ARI = 0.6351`); `8.19%` of clustered accounts sit in boundary zones (`margin < 0.15`); `24.93%` of raw UCI rows lacked `CustomerID` and `89.19%` originated in the UK.
                    """
                )

    with g_r:
        with st.container(border=True):
            st.markdown("#### 3. Live Artifact Integrity (SHA-256)")
            st.caption("Computed dynamically on startup from the serialized binary:")
            st.code(sha_hex, language="text")
            st.markdown(
                f"""
- **Artifact File:** `customer_segmentation_pipeline.joblib`
- **Compressed Size:** `{size_kb:.1f} KB`
- **Loaded P95 Cutoff:** `£{P95_MONETARY:,.2f}` *(from artifact metadata)*
- **Enforced Schema (`feature_names_in_`):** `{", ".join(EXPECTED_COLS)}`
- **Dataset Source:** [UCI Online Retail (Chen et al., 2012)](https://archive.ics.uci.edu/dataset/352/online+retail)
                """
            )

# Persistent Brand Footer across all pages
render_brand_footer()