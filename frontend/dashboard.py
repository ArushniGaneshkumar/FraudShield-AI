from pathlib import Path
import os
import json
import time
from datetime import datetime, timezone
from html import escape

import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# FRAUDSHIELD AI — PHASE 9 FRONTEND
# Existing FastAPI backend is retained; this file is frontend only.
# ============================================================

st.set_page_config(
    page_title="FraudShield AI | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("FRAUDSHIELD_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("FRAUDSHIELD_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY}
TIMEOUT = 30

DOMAINS = {
    "ulb": {"name": "ULB", "full": "Credit Card Fraud", "color": "#35B8FF", "features": 35},
    "ieee_cis": {"name": "IEEE-CIS", "full": "E-commerce Fraud", "color": "#B66BFF", "features": 454},
    "elliptic": {"name": "Elliptic", "full": "Cryptocurrency", "color": "#19D6D0", "features": 180},
}
NAV = [
    ("▦", "Dashboard"),
    ("⌁", "Predict Transaction"),
    ("▤", "Batch Analysis"),
    ("◷", "Transaction History"),
    ("▥", "Model Performance"),
    ("✳", "Explainability"),
    ("♧", "Alerts & Monitoring"),
    ("⚙", "Settings"),
]

# --------------------------- STYLE ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#070D19; --panel:#0D1729; --panel2:#101E33; --line:#233652;
        --muted:#91A6C4; --white:#F2F6FF; --blue:#2684FF; --cyan:#35C5FF;
        --green:#16D69A; --red:#FF5D72; --amber:#FFC857; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 70% -15%, #142849 0%, #080F1E 42%, #070D19 100%); color:var(--white); }
[data-testid="stHeader"] {
    background:transparent !important;
    height:0 !important;
    min-height:0 !important;
    box-shadow:none !important;
}
[data-testid="stToolbar"] { visibility:hidden !important; }
[data-testid="stAppViewBlockContainer"] { padding-top:.8rem !important; }
.block-container { max-width:1540px; padding-top:.8rem; padding-bottom:2.5rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0D192D 0%,#091222 100%); border-right:1px solid #1E304B; }
[data-testid="stSidebar"] > div { padding-top:1.15rem; }
h1,h2,h3,h4 { color:var(--white)!important; font-family:'Space Grotesk',sans-serif!important; letter-spacing:-.45px; }
small, .muted { color:var(--muted)!important; }
hr { border-color:#243650!important; margin:1rem 0!important; }
[data-testid="stMetric"] { background:transparent; }
div[data-testid="stVerticalBlock"] > div:has(> div.metric-shell) { gap:.35rem; }
.metric-shell { background:linear-gradient(145deg,#12223A,#0C1729); border:1px solid #294363; border-radius:15px; padding:16px 17px; min-height:118px; box-shadow:0 8px 24px rgba(0,0,0,.14); }
.metric-top { display:flex; align-items:center; justify-content:space-between; color:#A9BCD6; font-size:12px; font-weight:600; }
.metric-icon { font-size:20px; }
.metric-value { color:#F6F9FF; font-family:'Space Grotesk',sans-serif; font-size:29px; font-weight:700; margin-top:10px; line-height:1.05; }
.metric-note { color:#91A6C4; font-size:11px; margin-top:8px; }
.panel { background:linear-gradient(145deg,rgba(16,30,51,.96),rgba(11,21,37,.96)); border:1px solid #263B59; border-radius:15px; padding:16px 17px; }
.panel-title { font-family:'Space Grotesk',sans-serif; font-size:15px; font-weight:700; color:#EDF4FF; margin-bottom:11px; }
.eyebrow { color:#75A8E8; text-transform:uppercase; letter-spacing:1.5px; font-size:10px; font-weight:800; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:31px; line-height:1.05; font-weight:700; color:#F5F8FF; }
.hero-sub { color:#9DB1CE; font-size:13px; margin-top:5px; }
.pill { display:inline-flex; align-items:center; gap:7px; border:1px solid #1E795F; color:#5BE6B3; background:#0D2B28; border-radius:30px; padding:7px 12px; font-size:11px; font-weight:700; }
.pill-blue { border-color:#245D9C; color:#8CCBFF; background:#102A47; }
.pill-red { border-color:#8A3445; color:#FF9AAA; background:#351925; }
.domain-card { background:#101E33; border:1px solid #263B59; border-radius:13px; padding:14px; min-height:130px; }
.domain-name { font-weight:800; font-size:14px; color:#F2F6FF; }
.domain-meta { color:#9CB0CC; font-size:11px; margin-top:5px; line-height:1.6; }
div.stButton > button, div.stDownloadButton > button { border-radius:9px; border:1px solid #367FEA; background:linear-gradient(100deg,#1764D9,#2788FF); color:white; font-weight:700; min-height:2.55rem; }
div.stButton > button:hover, div.stDownloadButton > button:hover { border-color:#75B9FF; color:white; box-shadow:0 0 0 2px rgba(39,136,255,.15); }
div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea, .stNumberInput input { background:#0D1A2D!important; color:#F1F6FF!important; border-color:#2A4161!important; border-radius:9px!important; }
[data-testid="stFileUploader"] section { background:#0D1A2D; border:1px dashed #365477; border-radius:12px; }
[data-testid="stDataFrame"] { border:1px solid #263B59; border-radius:10px; }
[data-testid="stVerticalBlockBorderWrapper"] {
    background:rgba(13,23,41,.62);
    border:1px solid #263B59 !important;
    border-radius:15px !important;
    padding:12px 14px;
}
[data-testid="stFileUploader"] small { color:#9CB0CC !important; }
[data-testid="stRadio"] label { border:1px solid transparent; transition:all .15s ease; }
[data-testid="stRadio"] label:has(input:checked) {
    background:#142B49; border-color:#2B5F9B; border-radius:9px;
}
[data-testid="stRadio"] label:hover { background:#152A47; border-radius:9px; }
[data-testid="stExpander"] { background:#0D192B; border:1px solid #263B59; border-radius:10px; }
.stAlert { border-radius:10px; }
[data-testid="stSidebar"] .stRadio > div { gap:5px; }
[data-testid="stSidebar"] .stRadio label { padding:8px 10px; border-radius:8px; }
[data-testid="stSidebar"] .stRadio label:hover { background:#152A47; }
div[data-testid="stProgressBar"] > div > div { background:#2684FF; }
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# --------------------------- API ---------------------------
def api_request(method, path, payload=None):
    if not API_KEY:
        raise RuntimeError("FRAUDSHIELD_API_KEY is missing from the Streamlit process environment.")
    url = f"{API_URL}{path}"
    try:
        response = requests.request(
            method, url, headers=HEADERS, json=payload, timeout=TIMEOUT
        )
        if not response.ok:
            try:
                detail = response.json()
            except Exception:
                detail = response.text[:500]
            raise RuntimeError(f"API {response.status_code}: {detail}")
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Cannot reach API at {url}: {exc}") from exc

def safe_get(path):
    try:
        return api_request("GET", path), None
    except Exception as exc:
        return None, str(exc)

def safe_text(value, fallback="—"):
    return fallback if value is None or value == "" else str(value)

def fmt_num(value):
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError):
        return str(value)

def fmt_score(value):
    try:
        return f"{float(value):.4f}"
    except (ValueError, TypeError):
        return "—"

def metric(label, value, note, icon, accent="#35B8FF"):
    st.markdown(
        f"""<div class="metric-shell">
        <div class="metric-top"><span>{escape(label)}</span><span class="metric-icon" style="color:{accent}">{icon}</span></div>
        <div class="metric-value">{escape(str(value))}</div>
        <div class="metric-note">{escape(note)}</div></div>""",
        unsafe_allow_html=True,
    )

def panel_title(title, note=None):
    st.markdown(f'<div class="panel-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.caption(note)

def help_box(title, steps, note=None):
    with st.expander(f"ⓘ How to use: {title}", expanded=False):
        for i, step in enumerate(steps, 1):
            st.markdown(f"**{i}.** {step}")
        if note:
            st.info(note)

def status_pill(label, ok=True):
    cls = "pill" if ok else "pill pill-red"
    dot = "●" if ok else "●"
    st.markdown(f'<span class="{cls}">{dot} {escape(label)}</span>', unsafe_allow_html=True)

def get_model_map(data):
    if not isinstance(data, dict):
        return {}
    models = data.get("models", {})
    return models if isinstance(models, dict) else {}

def add_activity(record):
    st.session_state.setdefault("activity", [])
    st.session_state["activity"].insert(0, record)
    st.session_state["activity"] = st.session_state["activity"][:250]

def plot_layout(fig, height=290):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#C6D5EA", family="DM Sans"),
        margin=dict(l=12, r=12, t=18, b=12), height=height,
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#22344E", zerolinecolor="#22344E")
    fig.update_yaxes(gridcolor="#22344E", zerolinecolor="#22344E")
    return fig


def render_shap_explanation(explanation):
    """Render the actual FastAPI TreeSHAP response as a plain-language chart."""
    data = explanation.get("explanation", explanation) if isinstance(explanation, dict) else {}
    if not isinstance(data, dict):
        st.warning("The explanation response has an unexpected format.")
        return

    positive = data.get("top_positive_contributors", [])
    negative = data.get("top_negative_contributors", [])
    summary = data.get("human_readable_summary")
    note = data.get("interpretation_note")

    rows = []
    for direction, items in [("Pushes toward fraud", positive), ("Pushes away from fraud", negative)]:
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    feature = item.get("feature")
                    value = item.get("shap_value")
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if feature is not None and np.isfinite(value):
                        rows.append({"Feature": str(feature), "SHAP value": value, "Direction": direction})

    if summary:
        st.markdown("#### What influenced this result?")
        st.info(str(summary))

    if rows:
        sdf = pd.DataFrame(rows).drop_duplicates(subset=["Feature"], keep="first")
        sdf["Magnitude"] = sdf["SHAP value"].abs()
        sdf = sdf.sort_values("Magnitude", ascending=True).tail(12)
        colors = ["#FF6478" if v > 0 else "#35B8FF" for v in sdf["SHAP value"]]
        fig = go.Figure(go.Bar(
            x=sdf["SHAP value"], y=sdf["Feature"], orientation="h",
            marker_color=colors,
            customdata=sdf["Direction"],
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:.5f}<br>%{customdata}<extra></extra>"
        ))
        fig.add_vline(x=0, line_color="#A9BCD6", line_width=1)
        fig.update_layout(
            title="Top feature contributions",
            xaxis_title="SHAP contribution (direction and magnitude)",
            yaxis_title="",
            showlegend=False,
            height=max(340, 34 * len(sdf)),
        )
        st.plotly_chart(plot_layout(fig, max(340, 34 * len(sdf))),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:#AFC1D9">'
            '<span><b style="color:#FF6478">■</b> Pushes model output toward fraud</span>'
            '<span><b style="color:#35B8FF">■</b> Pushes model output away from fraud</span>'
            '</div>', unsafe_allow_html=True
        )
    else:
        st.warning("The API returned no usable feature contribution values.")

    if note:
        st.caption(str(note))

    with st.expander("View technical SHAP response"):
        st.json(data)


# --------------------------- LOAD LIVE STATUS ---------------------------
health, health_error = safe_get("/health")
ready, ready_error = safe_get("/ready")
models_data, models_error = safe_get("/v1/models")
stream_data, stream_error = safe_get("/v1/stream/status")
metrics_data, metrics_error = safe_get("/v1/stream/metrics")
models = get_model_map(models_data)
api_online = health is not None
db_online = bool(ready and ready.get("database_connected"))
worker_online = bool(metrics_data and metrics_data.get("worker_running"))
active_models = sum(
    1 for item in models.values()
    if isinstance(item, dict) and str(item.get("status", "")).startswith("ENABLED")
)

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-family:Space Grotesk;font-size:21px;font-weight:800;color:#F5F8FF">🛡️ FraudShield <span style="color:#43B8FF">AI</span></div>'
        '<div style="font-size:9px;letter-spacing:1.6px;color:#829AB9;font-weight:800;margin-top:3px">MULTI-DOMAIN RISK INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    selected = st.radio(
        "NAVIGATION", [f"{icon}  {name}" for icon, name in NAV],
        label_visibility="collapsed", key="navigation"
    )
    page = selected.split("  ", 1)[1]
    st.markdown("---")
    st.markdown('<div class="eyebrow">SYSTEM HEALTH</div>', unsafe_allow_html=True)
    st.markdown(f"{'🟢' if api_online else '🔴'} API  ·  {'Connected' if api_online else 'Offline'}")
    st.markdown(f"{'🟢' if db_online else '🔴'} Database  ·  {'Connected' if db_online else 'Unavailable'}")
    st.markdown(f"{'🟢' if worker_online else '🔴'} Worker  ·  {'Running' if worker_online else 'Stopped'}")
    st.caption(f"Backend: {API_URL}")
    st.markdown("---")
    st.caption("PHASE 9  ·  STREAMLIT ANALYTICS")
    st.caption("Frontend connected to the existing FastAPI service.")

# --------------------------- HEADER ---------------------------
h1, h2 = st.columns([3.4, 1.2], vertical_alignment="center")
with h1:
    st.markdown('<div class="eyebrow">FRAUD INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">FraudShield AI</div><div class="hero-sub">A clear operational view of fraud risk across card, e-commerce and cryptocurrency transactions.</div>', unsafe_allow_html=True)
with h2:
    status_pill("API CONNECTED" if api_online else "API OFFLINE", api_online)
    st.caption(f"Updated {datetime.now().strftime('%d %b %Y · %H:%M:%S')}")
st.markdown("---")

# ============================================================
# 1. DASHBOARD
# ============================================================
if page == "Dashboard":
    st.markdown("### Command Center")
    st.caption("Live operational view from the connected FraudShield backend. Metrics represent durable PostgreSQL event-queue totals, not total transactions across the source datasets.")
    if not api_online:
        st.error(f"Backend unavailable: {health_error}")
    if metrics_data:
        total = metrics_data.get("total_events")
        completed = metrics_data.get("completed_events")
        queued = metrics_data.get("queued_events")
        processing = metrics_data.get("processing_events")
        failed = metrics_data.get("failed_events")
    else:
        total = completed = queued = processing = failed = None

    k = st.columns(5)
    with k[0]: metric("TOTAL EVENTS", fmt_num(total), "Durable queue total", "▤", "#35B8FF")
    with k[1]: metric("COMPLETED", fmt_num(completed), "Successfully processed", "✓", "#20DDA5")
    with k[2]: metric("IN QUEUE", fmt_num(queued), "Awaiting processing", "◷", "#FFC857")
    with k[3]: metric("FAILED", fmt_num(failed), "Failed queue events", "!", "#FF6478")
    with k[4]: metric("ACTIVE MODELS", f"{active_models}/3", "Enabled model domains", "◈", "#B77BFF")

    st.markdown("")
    left, right = st.columns([1.45, 1], gap="medium")
    with left:
        panel_title("Event processing", "Current PostgreSQL queue totals returned by /v1/stream/metrics")
        if metrics_data:
            labels = ["Completed", "Queued", "Processing", "Failed"]
            values = [completed or 0, queued or 0, processing or 0, failed or 0]
            colors = ["#16D69A", "#35B8FF", "#FFC857", "#FF5D72"]
            fig = go.Figure(go.Bar(
                x=labels, y=values, marker_color=colors,
                text=[fmt_num(v) for v in values], textposition="outside",
                hovertemplate="%{x}: %{y}<extra></extra>"
            ))
            fig.update_layout(showlegend=False, yaxis_title="Events", xaxis_title="", height=300)
            st.plotly_chart(plot_layout(fig, 300), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info(f"Queue metrics unavailable: {metrics_error}")
    with right:
        panel_title("Runtime health", "Live checks against the existing backend endpoints")
        health_rows = [
            ("API service", api_online, health_error),
            ("PostgreSQL", db_online, ready_error),
            ("Queue worker", worker_online, metrics_error),
        ]
        for label, ok, err in health_rows:
            a, b = st.columns([2, 1])
            a.markdown(f"**{label}**")
            b.markdown("🟢 Operational" if ok else "🔴 Unavailable")
            if not ok and err:
                st.caption(err[:180])
            st.markdown("<hr style='margin:5px 0!important'>", unsafe_allow_html=True)
        st.markdown(f"**Queue durability:** {safe_text(stream_data.get('queue_durability') if stream_data else None)}")
        st.markdown(f"**Elliptic mode:** {safe_text(stream_data.get('elliptic_status') if stream_data else None)}")

    st.markdown("### Model deployment registry")
    cols = st.columns(3, gap="medium")
    for col, key in zip(cols, ["ulb", "ieee_cis", "elliptic"]):
        item = models.get(key, {})
        info = DOMAINS[key]
        with col:
            enabled = str(item.get("status", "")).startswith("ENABLED")
            st.markdown(
                f"""<div class="domain-card">
                <div class="eyebrow">{escape(info['full'])}</div>
                <div class="domain-name">{escape(info['name'])}</div>
                <div class="domain-meta">Model: {escape(safe_text(item.get('model')))}<br>
                Features: {escape(safe_text(item.get('feature_count')))} · Threshold: {escape(safe_text(item.get('threshold')))}<br>
                Status: <span style="color:{'#36DFA8' if enabled else '#FF7184'}">{'ENABLED' if enabled else escape(safe_text(item.get('status')))}</span></div>
                </div>""", unsafe_allow_html=True
            )
    help_box("Dashboard", [
        "Use the five KPI cards to inspect event-queue totals and enabled model count.",
        "Use Event processing to compare completed, queued, processing and failed events.",
        "Check Runtime health before submitting predictions; API, database and worker are checked independently.",
        "Use Model deployment registry to confirm each domain's model, feature count and threshold.",
    ], "These are backend operational metrics. They are not source-dataset transaction totals, fraud counts, or model evaluation scores.")

# ============================================================
# 2. SINGLE PREDICTION
# ============================================================
elif page == "Predict Transaction":
    st.markdown("### Single transaction scoring")
    st.caption("Submit one pre-engineered feature record to the existing /v1/score endpoint.")
    domain = st.selectbox(
        "Detection domain", list(DOMAINS),
        format_func=lambda x: f"{DOMAINS[x]['name']} — {DOMAINS[x]['full']}",
        key="single_domain"
    )
    st.markdown(f'<div class="panel"><b>{DOMAINS[domain]["name"]} input contract</b><br><span class="muted">Expected feature count: {DOMAINS[domain]["features"]}. Upload features produced by the same preprocessing pipeline used during training. Raw transaction fields are not interchangeable with engineered model features.</span></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload feature JSON", type=["json"], key="single_upload")
    features = None
    if uploaded:
        try:
            payload_obj = json.load(uploaded)
            features = payload_obj.get("features", payload_obj) if isinstance(payload_obj, dict) else None
            if not isinstance(features, dict) or not features:
                raise ValueError("Expected a non-empty JSON object, optionally nested under 'features'.")
            st.success(f"JSON parsed · {len(features)} feature fields supplied")
            with st.expander("Review input features"):
                st.json(features)
        except Exception as exc:
            st.error(f"Invalid JSON input: {exc}")
            features = None
    if st.button("▶  Run fraud assessment", type="primary", disabled=features is None, use_container_width=True):
        try:
            with st.spinner("Sending features to FraudShield inference API..."):
                result = api_request("POST", "/v1/score", {"domain": domain, "features": features})
            st.session_state["last_prediction"] = result
            st.session_state["last_features"] = features
            st.session_state["last_explanation"] = None
            add_activity({
                "time": result.get("timestamp_utc", datetime.now(timezone.utc).isoformat()),
                "request_id": result.get("request_id"), "domain": domain,
                "score": result.get("model_score"), "threshold": result.get("threshold"),
                "risk": result.get("risk_level"), "action": result.get("recommended_action"),
                "source": "Single prediction", "status": "SUCCESS"
            })
            st.success("Prediction completed and recorded in this dashboard session.")
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get("last_prediction")
    if result and result.get("domain") == domain:
        st.markdown("---")
        st.markdown("### Assessment result")
        score = result.get("model_score")
        risk = safe_text(result.get("risk_level"))
        action = safe_text(result.get("recommended_action"))
        score_cols = st.columns(4)
        with score_cols[0]: metric("MODEL SCORE", fmt_score(score), "Raw model output · not calibrated", "◉", "#35B8FF")
        with score_cols[1]: metric("DECISION THRESHOLD", fmt_score(result.get("threshold")), "Configured domain threshold", "⌁", "#B77BFF")
        with score_cols[2]: metric("RISK LEVEL", risk, "Decision-engine category", "⚑", "#FF6478" if risk == "HIGH" else "#FFC857")
        with score_cols[3]: metric("RECOMMENDED ACTION", action, "Backend recommendation", "✓", "#20DDA5")
        st.markdown(f"**Model:** {safe_text(result.get('model'))}  ·  **Request ID:** `{safe_text(result.get('request_id'))}`")
        st.caption(f"Timestamp: {safe_text(result.get('timestamp_utc'))}")
        st.info(safe_text(result.get("score_interpretation"), "No score interpretation returned by the API."))
        if result.get("explanation_available"):
            if st.button("✳  Generate SHAP explanation"):
                try:
                    with st.spinner("Calculating TreeSHAP contributions..."):
                        exp_result = api_request(
                            "POST", "/v1/explain",
                            {"domain": domain, "features": st.session_state["last_features"]}
                        )
                    st.session_state["last_explanation"] = exp_result
                except Exception as exc:
                    st.error(f"SHAP request failed: {exc}")
        else:
            st.info("SHAP explanation is not available for this model.")
        explanation = st.session_state.get("last_explanation")
        if explanation and explanation.get("domain") == domain:
            render_shap_explanation(explanation)
    help_box("Predict Transaction", [
        "Choose the correct domain. The three models require different engineered feature schemas.",
        "Upload a JSON object containing a non-empty 'features' dictionary, or a feature dictionary directly.",
        "Inspect the parsed fields before submitting. The UI cannot convert raw transactions into the training feature schema.",
        "Select Run fraud assessment. The API returns a model score, threshold, risk level, recommended action and request ID.",
        "Select Generate SHAP explanation to inspect the selected model’s feature contributions.",
    ], "A model score is not an independently calibrated real-world fraud probability. REVIEW/APPROVE is the current backend decision output; automatic blocking is disabled.")

# ============================================================
# 3. BATCH ANALYSIS
# ============================================================
elif page == "Batch Analysis":
    st.markdown("### Batch transaction analysis")
    st.caption("Score up to 100 pre-engineered transactions. Each row is sent to the existing scoring API.")
    domain = st.selectbox("Detection domain", list(DOMAINS),
        format_func=lambda x: f"{DOMAINS[x]['name']} — {DOMAINS[x]['full']}", key="batch_domain")
    expected = DOMAINS[domain]["features"]

    with st.container(border=True):
        st.markdown("**Upload transaction feature data**")
        st.caption(f"Selected model: {DOMAINS[domain]['name']} · Expected columns: {expected}")
        csv_file = st.file_uploader("Choose a pre-engineered CSV file", type=["csv"], key="batch_csv",
            help="Each row must contain exactly the model features used during training.")

    df = None
    if csv_file:
        try:
            df = pd.read_csv(csv_file)
            if df.empty:
                st.error("The CSV contains no data rows."); df = None
            elif len(df) > 100:
                st.error("This dashboard supports up to 100 rows per batch."); df = None
            elif len(df.columns) != expected:
                st.error(f"{DOMAINS[domain]['name']} expects {expected} feature columns; this file has {len(df.columns)}. Do not include labels or IDs."); df = None
            else:
                st.success("File structure accepted. The API will validate feature names and values during scoring.")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}"); df = None

    if df is not None:
        a, b, c = st.columns(3)
        with a: metric("TRANSACTIONS", fmt_num(len(df)), "Rows in uploaded file", "▤", "#35B8FF")
        with b: metric("FEATURES", fmt_num(len(df.columns)), "Columns per transaction", "◈", "#B77BFF")
        with c: metric("MISSING VALUES", fmt_num(int(df.isna().sum().sum())), "Nulls passed to API", "!", "#FFC857")
        with st.expander("Preview sample data · first 5 rows and 8 features"):
            st.dataframe(df.iloc[:5, :8], use_container_width=True, hide_index=True)
            if len(df.columns) > 8:
                st.caption(f"Showing 8 of {len(df.columns)} columns to keep the preview readable.")

        if st.button("▶  Start batch scoring", type="primary", use_container_width=True):
            records = []
            progress = st.progress(0)
            status = st.empty()
            for i, (_, row) in enumerate(df.iterrows()):
                features = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
                try:
                    res = api_request("POST", "/v1/score", {"domain": domain, "features": features})
                    rec = {"row": i+1, "request_id": res.get("request_id"), "domain": domain,
                        "model_score": res.get("model_score"), "threshold": res.get("threshold"),
                        "risk_level": res.get("risk_level"), "action": res.get("recommended_action"),
                        "status": "SUCCESS", "error": ""}
                    add_activity({"time": res.get("timestamp_utc", datetime.now(timezone.utc).isoformat()),
                        "request_id": res.get("request_id"), "domain": domain,
                        "score": res.get("model_score"), "threshold": res.get("threshold"),
                        "risk": res.get("risk_level"), "action": res.get("recommended_action"),
                        "source": "Batch analysis", "status": "SUCCESS"})
                except Exception as exc:
                    rec = {"row": i+1, "domain": domain, "status": "FAILED", "error": str(exc)[:300]}
                records.append(rec)
                progress.progress((i+1)/len(df))
                status.write(f"Scored {i+1} of {len(df)} transactions")
            st.session_state["batch_results"] = pd.DataFrame(records)
            st.session_state["batch_domain_result"] = domain
            st.success(f"Batch complete: {(st.session_state['batch_results']['status']=='SUCCESS').sum()} successful, {(st.session_state['batch_results']['status']=='FAILED').sum()} failed.")

    batch = st.session_state.get("batch_results")
    if batch is not None and st.session_state.get("batch_domain_result") == domain:
        st.markdown("---")
        st.markdown("### Batch assessment summary")
        succeeded = int((batch["status"] == "SUCCESS").sum())
        failed = int((batch["status"] == "FAILED").sum())
        a, b, c = st.columns(3)
        with a: metric("PROCESSED", fmt_num(len(batch)), "Rows attempted", "▤", "#35B8FF")
        with b: metric("SUCCESSFUL", fmt_num(succeeded), "Scored by API", "✓", "#20DDA5")
        with c: metric("FAILED", fmt_num(failed), "Require review", "!", "#FF6478")
        successful = batch[batch["status"] == "SUCCESS"].copy()
        if not successful.empty and "risk_level" in successful:
            counts = successful["risk_level"].fillna("Unknown").value_counts()
            colors = ["#FF6478" if str(x).upper()=="HIGH" else "#FFC857" if str(x).upper()=="ELEVATED" else "#16D69A" for x in counts.index]
            fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=colors, text=counts.values, textposition="outside"))
            fig.update_layout(title="Risk categories in this batch", xaxis_title="", yaxis_title="Transactions", showlegend=False, height=280)
            st.plotly_chart(plot_layout(fig, 280), use_container_width=True, config={"displayModeBar": False})
        display_cols = [c for c in ["row","domain","model_score","threshold","risk_level","action","status","error"] if c in batch.columns]
        st.dataframe(batch[display_cols], use_container_width=True, hide_index=True)
        st.download_button("⬇ Download batch results CSV", batch.to_csv(index=False).encode("utf-8"),
            "fraudshield_batch_results.csv", "text/csv")

    help_box("Batch Analysis", [
        "Choose the domain matching your CSV's engineered feature schema.",
        "Upload one row per transaction. Exclude target labels, transaction IDs and extra columns.",
        "Review the compact preview, then start batch scoring.",
        "Inspect the risk distribution and row-level results; download the results CSV if needed."
    ], "The current interface sends one request per row and supports up to 100 rows. Model scores are not independently calibrated fraud probabilities.")

# 4. TRANSACTION HISTORY
# ============================================================
elif page == "Transaction History":
    st.markdown("### Transaction & event lookup")
    st.caption("Inspect known backend event IDs and predictions recorded in this browser session.")
    st.markdown('<div class="panel">The current backend provides event submission and event-ID lookup. It does not expose a paginated historical transaction-list endpoint.</div>', unsafe_allow_html=True)
    event_id = st.text_input("Backend event ID", placeholder="Paste an existing event ID")
    if st.button("⌕  Look up event", type="primary", disabled=not event_id.strip()):
        try:
            found = api_request("GET", f"/v1/events/{requests.utils.quote(event_id.strip(), safe='')}")
            st.session_state["event_lookup"] = found
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.get("event_lookup"):
        st.markdown("#### Backend event record")
        st.json(st.session_state["event_lookup"])
    st.markdown("---")
    st.markdown("### Recent predictions · this session")
    activity = st.session_state.get("activity", [])
    if activity:
        hist = pd.DataFrame(activity)
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.download_button("⬇ Export session activity", hist.to_csv(index=False).encode("utf-8"), "fraudshield_session_history.csv", "text/csv")
    else:
        st.info("No predictions have been submitted from this dashboard session yet.")
    help_box("Transaction History", [
        "For a backend event, paste its exact event ID and select Look up event.",
        "The result is returned by GET /v1/events/{event_id}; the dashboard does not invent or reconstruct missing history.",
        "Recent predictions shows records created during the current Streamlit session.",
        "Export session activity to CSV if you need a local review copy.",
    ], "Session activity is temporary UI state and is not a replacement for durable database history. A full searchable history requires a backend listing endpoint.")

# ============================================================
# 5. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    st.markdown("### Model Performance & Evaluation")
    st.caption(
        "Evaluation results are calculated from saved labelled prediction "
        "files. Dataset splits are shown explicitly."
    )

    evaluation_root = Path(
        os.getenv(
            "FRAUDSHIELD_EVAL_ROOT",
            str(Path(__file__).resolve().parent / "evaluation_data")
        )
    )

    evaluation_config = {
        "ULB": {
            "file": "phase_3_outputs/ulb/predictions/ulb_final_test_predictions.csv",
            "split": "Test",
            "threshold": 0.25,
            "color": "#35B8FF",
            "expected_rows": 42722,
        },
        "IEEE-CIS": {
            "file": "phase_3_outputs/ieee_cis/predictions/ieee_validation_predictions.csv",
            "split": "Validation",
            "threshold": 0.67,
            "color": "#B66BFF",
            "expected_rows": 118108,
        },
        "Elliptic": {
            "file": "phase_3_outputs/elliptic/predictions/elliptic_champion_test_predictions.csv",
            "split": "Test",
            "threshold": 0.76,
            "color": "#19D6D0",
            "expected_rows": 8841,
        },
    }

    @st.cache_data(show_spinner=False)
    def load_evaluation_csv(file_path, modified_time):
        return pd.read_csv(file_path)

    evaluation_results = {}
    evaluation_errors = {}

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score,
        confusion_matrix,
        brier_score_loss,
        roc_curve,
        precision_recall_curve,
    )

    for domain, cfg in evaluation_config.items():
        file_path = evaluation_root / cfg["file"]

        if not file_path.exists():
            evaluation_errors[domain] = f"Prediction file not found: {file_path}"
            continue

        try:
            df = load_evaluation_csv(
                str(file_path),
                file_path.stat().st_mtime
            )

            required = {"actual", "fraud_probability"}
            if not required.issubset(df.columns):
                raise ValueError(
                    f"Missing required columns: {required - set(df.columns)}"
                )

            y = pd.to_numeric(
                df["actual"], errors="coerce"
            )
            scores = pd.to_numeric(
                df["fraud_probability"], errors="coerce"
            )

            valid = y.notna() & scores.notna()
            y = y.loc[valid].astype(int)
            scores = scores.loc[valid].astype(float)

            if len(y) == 0:
                raise ValueError("No valid prediction rows.")

            if not set(y.unique()).issubset({0, 1}):
                raise ValueError("Actual labels must be binary 0/1.")

            if not np.isfinite(scores).all():
                raise ValueError("Scores contain non-finite values.")

            if not scores.between(0, 1).all():
                raise ValueError("Scores must be between 0 and 1.")

            if y.nunique() != 2:
                raise ValueError("Both classes are required for ROC/PR curves.")

            threshold = cfg["threshold"]
            predicted = (scores >= threshold).astype(int)
            cm = confusion_matrix(y, predicted, labels=[0, 1])

            evaluation_results[domain] = {
                "split": cfg["split"],
                "threshold": threshold,
                "rows": len(y),
                "fraud_count": int(y.sum()),
                "prevalence": float(y.mean()),
                "roc_auc": float(roc_auc_score(y, scores)),
                "pr_auc": float(average_precision_score(y, scores)),
                "accuracy": float(accuracy_score(y, predicted)),
                "precision": float(
                    precision_score(y, predicted, zero_division=0)
                ),
                "recall": float(
                    recall_score(y, predicted, zero_division=0)
                ),
                "f1": float(f1_score(y, predicted, zero_division=0)),
                "brier": float(brier_score_loss(y, scores)),
                "confusion": cm,
                "roc_curve": roc_curve(y, scores),
                "pr_curve": precision_recall_curve(y, scores),
                "color": cfg["color"],
                "expected_rows": cfg["expected_rows"],
            }

        except Exception as exc:
            evaluation_errors[domain] = str(exc)

    if evaluation_errors:
        for domain, error in evaluation_errors.items():
            st.error(f"{domain}: {error}")

    if evaluation_results:
        st.markdown("#### Evaluation overview")

        cols = st.columns(len(evaluation_results))

        for col, (domain, result) in zip(
            cols, evaluation_results.items()
        ):
            with col:
                st.markdown(
                    f"""
                    <div class="domain-card">
                    <div class="eyebrow">{result['split']} evaluation</div>
                    <div class="domain-name">{domain}</div>
                    <div class="domain-meta">
                    Records: {result['rows']:,}<br>
                    Fraud cases: {result['fraud_count']:,}<br>
                    Threshold: {result['threshold']:.2f}<br>
                    ROC-AUC: {result['roc_auc']:.4f}<br>
                    PR-AUC: {result['pr_auc']:.4f}
                    </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.markdown("#### Performance metrics comparison")

        metric_rows = []
        for domain, result in evaluation_results.items():
            metric_rows.append({
                "Domain": domain,
                "Split": result["split"],
                "Records": result["rows"],
                "ROC-AUC": result["roc_auc"],
                "PR-AUC": result["pr_auc"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1": result["f1"],
                "Accuracy": result["accuracy"],
                "Brier score": result["brier"],
                "Threshold": result["threshold"],
            })

        metrics_df = pd.DataFrame(metric_rows)
        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Metrics are calculated from the saved prediction scores at "
            "the listed decision thresholds. Brier score is shown as a "
            "scoring metric, not as proof of independent calibration."
        )

        st.markdown("---")
        st.markdown("#### ROC curve")

        roc_fig = go.Figure()

        for domain, result in evaluation_results.items():
            fpr, tpr, _ = result["roc_curve"]
            roc_fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{domain} ({result['roc_auc']:.3f})",
                    line=dict(color=result["color"], width=2.5),
                )
            )

        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random baseline",
                line=dict(color="#91A6C4", dash="dash"),
            )
        )

        roc_fig.update_layout(
            template="plotly_dark",
            height=430,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend_title="Model / ROC-AUC",
            margin=dict(l=25, r=25, t=25, b=25),
        )
        st.plotly_chart(roc_fig, use_container_width=True)

        st.markdown("#### Precision–Recall curve")

        pr_fig = go.Figure()

        for domain, result in evaluation_results.items():
            precision_values, recall_values, _ = result["pr_curve"]

            pr_fig.add_trace(
                go.Scatter(
                    x=recall_values,
                    y=precision_values,
                    mode="lines",
                    name=f"{domain} ({result['pr_auc']:.3f})",
                    line=dict(color=result["color"], width=2.5),
                )
            )

        pr_fig.update_layout(
            template="plotly_dark",
            height=430,
            xaxis_title="Recall",
            yaxis_title="Precision",
            legend_title="Model / Average Precision",
            margin=dict(l=25, r=25, t=25, b=25),
        )
        st.plotly_chart(pr_fig, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Confusion matrices")

        matrix_cols = st.columns(len(evaluation_results))

        for col, (domain, result) in zip(
            matrix_cols, evaluation_results.items()
        ):
            with col:
                st.markdown(
                    f"**{domain} — {result['split']}**"
                )

                cm = result["confusion"]

                fig = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Predicted Normal", "Predicted Fraud"],
                        y=["Actual Normal", "Actual Fraud"],
                        text=cm,
                        texttemplate="%{text:,}",
                        colorscale="Blues",
                        showscale=False,
                    )
                )

                fig.update_layout(
                    template="plotly_dark",
                    height=330,
                    margin=dict(l=10, r=10, t=15, b=10),
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"cm_{domain}",
                )

        st.markdown("---")
        st.markdown("#### Evaluation integrity notes")

        for domain, result in evaluation_results.items():
            if result["rows"] != result["expected_rows"]:
                st.warning(
                    f"{domain}: prediction file contains "
                    f"{result['rows']:,} valid rows, while the Phase 9 "
                    f"scorecard reports {result['expected_rows']:,}. "
                    "The dashboard displays the prediction-file count."
                )

        if "IEEE-CIS" in evaluation_results:
            st.info(
                "IEEE-CIS metrics are from the labelled validation split. "
                "The official test set is not represented as labelled test "
                "performance."
            )

        st.info(
            "ROC and precision–recall curves are computed from the saved "
            "continuous prediction scores. Confusion matrices use the "
            "domain-specific thresholds. These results describe the "
            "evaluated datasets and do not certify real-world performance."
        )

        with st.expander("Show detailed evaluation data"):
            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.warning(
            "No evaluation results could be loaded. Check the evaluation "
            "root path and prediction CSV files."
        )

    if models:
        with st.expander("Deployment model registry"):
            st.json(models_data)
    else:
        st.warning(
            f"Model registry unavailable: {models_error}"
        )

    help_box(
        "Model Performance",
        [
            "Compare model metrics only with their displayed evaluation splits.",
            "ROC-AUC measures ranking performance across thresholds.",
            "PR-AUC is especially useful when fraud cases are rare.",
            "Confusion matrices show the classification outcomes at the configured threshold.",
            "A decision threshold is not an accuracy score.",
        ],
        "IEEE-CIS uses validation results. Its official test labels are unavailable."
    )

# ============================================================
# 6. EXPLAINABILITY
# ============================================================
elif page == "Explainability":
    st.markdown("### Model explainability")
    st.caption("TreeSHAP feature contribution analysis for the available fraud detection models.")

    last = st.session_state.get("last_prediction")
    last_features = st.session_state.get("last_features")
    explanation = st.session_state.get("last_explanation")

    if last and last.get("domain") in DOMAINS and last_features:
        domain = last["domain"]
        st.markdown(f"**Selected model:** {DOMAINS[domain]['name']}")
        st.write(f"Request ID: `{safe_text(last.get('request_id'))}`")

        if st.button("✳  Generate SHAP explanation", type="primary"):
            try:
                with st.spinner("Calculating TreeSHAP contributions..."):
                    explanation = api_request(
                        "POST", "/v1/explain",
                        {"domain": domain, "features": last_features}
                    )
                st.session_state["last_explanation"] = explanation
            except Exception as exc:
                st.error(f"SHAP request failed: {exc}")
                explanation = None

        if explanation and explanation.get("domain") == domain:
            st.markdown("---")
            render_shap_explanation(explanation)
        elif explanation:
            st.info("The saved explanation belongs to a different model. Generate a new explanation.")

    else:
        st.info(
            "No prediction is available in this session. "
            "Go to Predict Transaction, select a model, and run a prediction first."
        )

    st.markdown("#### Domain support")
    a, b, c = st.columns(3)
    with a:
        st.markdown(
            '<div class="domain-card"><b style="color:#35B8FF">ULB</b><br>'
            '<span class="muted">Random Forest TreeSHAP + analyst interpretation</span></div>',
            unsafe_allow_html=True
        )
    with b:
        st.markdown(
            '<div class="domain-card"><b style="color:#B66BFF">IEEE-CIS</b><br>'
            '<span class="muted">LightGBM TreeSHAP</span></div>',
            unsafe_allow_html=True
        )
    with c:
        st.markdown(
            '<div class="domain-card"><b style="color:#19D6D0">Elliptic</b><br>'
            '<span class="muted">XGBoost TreeSHAP</span></div>',
            unsafe_allow_html=True
        )

    help_box("Explainability", [
        "Run a prediction before requesting its explanation.",
        "Review positive and negative feature contributions.",
        "For IEEE-CIS and Elliptic, SHAP contributions are in raw model-margin units, not probabilities.",
        "Feature contributions describe model behaviour; they do not establish causation."
    ], "Model scores and SHAP contributions are not proof that a transaction is fraudulent.")

elif page == "Alerts & Monitoring":
    st.markdown("### Operational monitoring")
    st.caption("Live worker and durable queue information from the monitoring endpoints.")
    m1, m2 = st.columns(2, gap="medium")
    with m1:
        panel_title("Worker & queue status")
        if stream_data:
            status_rows = {
                "Worker running": metrics_data.get("worker_running") if metrics_data else None,
                "Worker ID": metrics_data.get("worker_id") if metrics_data else None,
                "Queue durability": stream_data.get("queue_durability"),
                "Queue depth": stream_data.get("queue_depth"),
                "Queue capacity": stream_data.get("queue_capacity"),
                "Database connected": stream_data.get("database_connected"),
                "Elliptic mode": stream_data.get("elliptic_status"),
                "Supported domains": stream_data.get("supported_domains"),
            }
            for label, value in status_rows.items():
                st.markdown(f"**{label}:** {safe_text(value)}")
        else:
            st.error(f"Stream status unavailable: {stream_error}")
    with m2:
        panel_title("Queue event counters")
        if metrics_data:
            vals = {
                "Total": metrics_data.get("total_events"),
                "Queued": metrics_data.get("queued_events"),
                "Processing": metrics_data.get("processing_events"),
                "Completed": metrics_data.get("completed_events"),
                "Failed": metrics_data.get("failed_events"),
            }
            for label, value in vals.items():
                st.markdown(f"**{label}:** {fmt_num(value)}")
            st.caption(safe_text(metrics_data.get("metrics_scope")))
        else:
            st.error(f"Queue metrics unavailable: {metrics_error}")
    st.markdown("---")
    if metrics_data:
        state_names = ["Completed", "Queued", "Processing", "Failed"]
        state_values = [metrics_data.get("completed_events", 0) or 0, metrics_data.get("queued_events", 0) or 0,
                        metrics_data.get("processing_events", 0) or 0, metrics_data.get("failed_events", 0) or 0]
        fig = go.Figure(go.Pie(labels=state_names, values=state_values, hole=.68,
                               marker=dict(colors=["#16D69A", "#35B8FF", "#FFC857", "#FF5D72"]),
                               textinfo="label+value", hovertemplate="%{label}: %{value}<extra></extra>"))
        fig.update_layout(showlegend=False, height=330, annotations=[dict(text="QUEUE<br>STATE", x=.5, y=.5, showarrow=False, font=dict(size=14, color="#DCE8F8"))])
        st.plotly_chart(plot_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
    st.warning("The current application exposes monitoring counters, not automated alert delivery. Email, SMS, Slack notifications and automatic blocking are not implemented.")
    help_box("Alerts & Monitoring", [
        "Check Worker running and Database connected before investigating queue delays.",
        "Review queued, processing, completed and failed event counters.",
        "Use the event ID lookup in Transaction History to inspect an individual known event.",
        "If the worker is stopped or the database is disconnected, inspect the backend logs and readiness endpoint.",
    ], "This is operational monitoring, not a notification system. No alert is sent automatically from this page.")

# ============================================================
# 8. SETTINGS
# ============================================================
elif page == "Settings":
    st.markdown("### Application settings & system information")
    st.caption("Read-only configuration view. Secrets are never displayed.")
    s1, s2 = st.columns(2, gap="medium")
    with s1:
        panel_title("Connection")
        st.markdown(f"**API base URL**  \n`{API_URL}`")
        st.markdown(f"**API key configured**  \n{'🟢 Yes' if API_KEY else '🔴 No'}")
        st.markdown(f"**API health**  \n{'🟢 Online' if api_online else '🔴 Offline'}")
        st.markdown(f"**Database**  \n{'🟢 Connected' if db_online else '🔴 Unavailable'}")
    with s2:
        panel_title("Decision & safety controls")
        st.markdown("**Automatic blocking:** Disabled")
        st.markdown("**Probability calibration:** Not independently validated")
        st.markdown("**Event storage:** PostgreSQL durable queue")
        st.markdown("**API authentication:** X-API-Key on hardened /v1 routes")
    st.markdown("---")
    if st.button("↻ Refresh backend status", type="primary"):
        st.rerun()
    with st.expander("Raw backend configuration responses"):
        if models_data: st.json(models_data)
        if ready: st.json(ready)
    help_box("Settings", [
        "Confirm the API base URL points to the running FastAPI backend.",
        "Confirm the API key is configured. The actual secret is intentionally hidden.",
        "Use Refresh backend status to rerun health, readiness and model checks.",
        "Treat automatic blocking as disabled and model scores as uncalibrated unless the backend's validated configuration changes.",
    ], "This page is read-only. Change secrets in Colab Secrets and restart the relevant backend/Streamlit process; do not paste API keys into dashboard fields.")

# --------------------------- FOOTER ---------------------------
st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#7188A8;font-size:10px">'
    '<span>🛡️ FRAUDSHIELD AI · PHASE 9</span>'
    '<span>Model scores are not independently calibrated fraud probabilities · Automatic blocking disabled</span>'
    '</div>', unsafe_allow_html=True
)
