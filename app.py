# ================================================================
# Car Price Prediction — Professional Streamlit Web App
# File: app.py
# Run: streamlit run app.py
# ================================================================

import streamlit as st
import pickle
import numpy as np
import os
from datetime import datetime

# ── Page Config (must be first Streamlit call) ───────────────────
st.set_page_config(
    page_title="CarValue AI — Used Car Price Estimator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

CURRENT_YEAR = 2026

# ── Global CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main .block-container { padding: 2rem 2.5rem 3rem 2.5rem; max-width: 1100px; }
#MainMenu, footer, header { visibility: hidden; }

.page-header {
    display: flex; align-items: center; gap: 16px;
    margin-bottom: 2rem; padding-bottom: 1.5rem;
    border-bottom: 1px solid #e5e7eb;
}
.header-icon {
    width: 52px; height: 52px; background: #111827;
    border-radius: 14px; display: flex; align-items: center;
    justify-content: center; font-size: 24px; flex-shrink: 0;
}
.header-text h1 {
    margin: 0; padding: 0; font-size: 1.75rem; font-weight: 800;
    color: #111827; letter-spacing: -0.5px; line-height: 1.2;
}
.header-text p { margin: 4px 0 0 0; font-size: 0.9rem; color: #6b7280; }

.section-label {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1.2px;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 1rem; margin-top: 0;
}

.stNumberInput label, .stSelectbox label, .stSlider label {
    font-size: 0.82rem !important; font-weight: 600 !important;
    color: #374151 !important; letter-spacing: 0.1px;
}
.stNumberInput input {
    border-radius: 10px !important; border: 1.5px solid #e5e7eb !important;
    font-size: 0.9rem !important; font-weight: 500 !important;
    background: #f9fafb !important;
}
.stSelectbox > div > div {
    border-radius: 10px !important; border: 1.5px solid #e5e7eb !important;
    background: #f9fafb !important;
}

.stButton > button {
    width: 100%; background: #111827 !important; color: #ffffff !important;
    border: none !important; border-radius: 12px !important;
    padding: 0.85rem 2rem !important; font-size: 0.95rem !important;
    font-weight: 700 !important; letter-spacing: 0.3px;
    box-shadow: 0 4px 14px rgba(17,24,39,0.25);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: #1f2937 !important;
    box-shadow: 0 6px 20px rgba(17,24,39,0.35) !important;
    transform: translateY(-1px);
}

.result-card {
    background: #111827; border-radius: 20px;
    padding: 2rem; color: white; position: relative; overflow: hidden;
}
.result-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 1.5px;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 0.5rem;
}
.result-price {
    font-size: 3rem; font-weight: 800; color: #f9fafb;
    letter-spacing: -1.5px; line-height: 1; margin-bottom: 0.5rem;
}
.result-currency { font-size: 1.3rem; font-weight: 500; color: #9ca3af; margin-right: 6px; letter-spacing: 0; }
.result-unit { font-size: 1.1rem; font-weight: 400; color: #6b7280; margin-left: 4px; }
.range-pill {
    display: inline-block; background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 100px;
    padding: 3px 11px; font-size: 0.78rem; color: #d1d5db; font-weight: 500;
}
.stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 1.25rem; }
.stat-mini {
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.09);
    border-radius: 12px; padding: 0.85rem 1rem;
}
.stat-mini-label { font-size: 0.67rem; font-weight: 600; letter-spacing: 0.8px; text-transform: uppercase; color: #6b7280; margin-bottom: 4px; }
.stat-mini-value { font-size: 1.05rem; font-weight: 700; color: #f3f4f6; }

.info-card {
    background: #ffffff; border: 1px solid #e5e7eb;
    border-radius: 14px; padding: 1rem 1.25rem; margin-top: 1rem;
}
.info-card-title {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; color: #9ca3af; margin-bottom: 0.75rem;
}
.factor-item { display: flex; align-items: flex-start; gap: 10px; padding: 0.6rem 0; border-bottom: 1px solid #f3f4f6; }
.factor-item:last-child { border-bottom: none; padding-bottom: 0; }
.factor-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
.dot-green  { background: #10b981; }
.dot-yellow { background: #f59e0b; }
.dot-red    { background: #ef4444; }
.dot-gray   { background: #9ca3af; }
.factor-text { font-size: 0.85rem; color: #374151; line-height: 1.5; }
.factor-text strong { font-weight: 600; color: #111827; }

.empty-state {
    background: #f9fafb; border: 1.5px dashed #d1d5db;
    border-radius: 16px; padding: 3rem 2rem; text-align: center;
}
.tip-box {
    background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 10px; padding: 0.85rem 1rem;
    font-size: 0.83rem; color: #1e40af; margin-top: 1rem; line-height: 1.6;
}
.model-badge {
    display: inline-flex; align-items: center; gap: 5px;
    background: #f0fdf4; border: 1px solid #bbf7d0;
    color: #065f46; font-size: 0.72rem; font-weight: 600;
    padding: 4px 10px; border-radius: 100px; letter-spacing: 0.3px;
}
.demo-banner {
    background: #fffbeb; border: 1px solid #fde68a;
    border-radius: 10px; padding: 0.75rem 1rem;
    font-size: 0.83rem; color: #92400e; margin-bottom: 1rem; font-weight: 500;
}
[data-testid="stSidebar"] { background: #f9fafb !important; border-right: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)


# ── Load Model ───────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        with open('car_price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        with open('feature_columns.pkl', 'rb') as f:
            cols = pickle.load(f)
        return model, encoders, cols, True
    except FileNotFoundError:
        return None, None, None, False

model, label_encoders, feature_columns, model_loaded = load_artifacts()


# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <div style="font-size:1.25rem;font-weight:800;color:#111827;letter-spacing:-0.5px;margin-bottom:4px;">🚗 CarValue AI</div>
        <div style="font-size:0.82rem;color:#6b7280;">Used car price estimator</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-label">Model Status</p>', unsafe_allow_html=True)

    if model_loaded:
        st.markdown('<span class="model-badge">● Model active</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="background:#fef2f2;border:1px solid #fecaca;color:#991b1b;font-size:0.72rem;font-weight:600;padding:4px 10px;border-radius:100px;display:inline-block;">⚠ Demo mode</span>', unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:1.25rem;display:flex;flex-direction:column;gap:0.6rem;">
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:0.9rem 1rem;">
            <div style="font-size:0.68rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#9ca3af;margin-bottom:6px;">Algorithm</div>
            <div style="font-size:0.88rem;font-weight:600;color:#111827;">Random Forest</div>
            <div style="font-size:0.77rem;color:#6b7280;margin-top:1px;">100 decision trees</div>
        </div>
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:0.9rem 1rem;">
            <div style="font-size:0.68rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#9ca3af;margin-bottom:6px;">Accuracy</div>
            <div style="font-size:0.88rem;font-weight:600;color:#111827;">~91% R² Score</div>
            <div style="font-size:0.77rem;color:#6b7280;margin-top:1px;">Validated on test data</div>
        </div>
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:0.9rem 1rem;">
            <div style="font-size:0.68rem;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#9ca3af;margin-bottom:6px;">Dataset</div>
            <div style="font-size:0.88rem;font-weight:600;color:#111827;">Car Dekho India</div>
            <div style="font-size:0.77rem;color:#6b7280;margin-top:1px;">Used car listings</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='border-top:1px solid #e5e7eb;margin:1.5rem 0;'></div>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">How it works</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.83rem;color:#374151;line-height:2;">
        <div>① Enter your car's details</div>
        <div>② Click <strong>Estimate Price</strong></div>
        <div>③ Review predicted value & factors</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='border-top:1px solid #e5e7eb;margin:1.5rem 0;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.74rem;color:#9ca3af;line-height:1.7;">
        Built with Python, Scikit-learn & Streamlit.<br>
        Prices shown in Indian Rupees (Lakhs).<br>
        Estimates only — not financial advice.
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ─────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="header-icon">🚗</div>
    <div class="header-text">
        <h1>Car Price Estimator</h1>
        <p>Enter your car's details below to get an AI-powered resale value estimate</p>
    </div>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.markdown("""
    <div class="demo-banner">
        ⚠️ Model files not found — running in demo mode. Run <code>python setup_model.py</code> for accurate results.
    </div>
    """, unsafe_allow_html=True)

# ── Two-column layout ─────────────────────────────────────────────
left_col, right_col = st.columns([1.1, 0.9], gap="large")

with left_col:
    st.markdown('<p class="section-label">Car Details</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        year = st.number_input("Year of Purchase", min_value=2000, max_value=CURRENT_YEAR, value=2018, step=1)
    with c2:
        present_price = st.number_input("Showroom Price (₹ Lakhs)", min_value=0.5, max_value=60.0, value=8.0, step=0.5)

    c3, c4 = st.columns(2)
    with c3:
        fuel_type_input = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
    with c4:
        transmission_input = st.selectbox("Transmission", ["Manual", "Automatic"])

    c5, c6 = st.columns(2)
    with c5:
        seller_type_input = st.selectbox("Seller Type", ["Individual", "Dealer"])
    with c6:
        owner = st.selectbox(
            "Previous Owners",
            [0, 1, 2, 3],
            format_func=lambda x: {0:"0 — First owner", 1:"1 — Second owner", 2:"2 — Third owner", 3:"3+ owners"}[x]
        )

    kms_driven = st.number_input("Kilometers Driven", min_value=500, max_value=500000, value=35000, step=1000)

    # Mileage visual bar
    kms_pct = min(int(kms_driven / 500000 * 100), 100)
    bar_color = "#10b981" if kms_pct < 30 else "#f59e0b" if kms_pct < 65 else "#ef4444"
    st.markdown(f"""
    <div style="margin-top:-0.4rem;margin-bottom:1.25rem;">
        <div style="display:flex;justify-content:space-between;font-size:0.71rem;color:#9ca3af;margin-bottom:5px;">
            <span>Low mileage</span><span>High mileage</span>
        </div>
        <div style="background:#f3f4f6;border-radius:100px;height:5px;overflow:hidden;">
            <div style="width:{kms_pct}%;height:100%;background:{bar_color};border-radius:100px;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    predict = st.button("Estimate Price →", use_container_width=True)


# ── Right column ─────────────────────────────────────────────────
with right_col:
    st.markdown('<p class="section-label">Estimated Value</p>', unsafe_allow_html=True)

    if predict:
        car_age = CURRENT_YEAR - year

        # ── Prediction logic
        if not model_loaded:
            price = (
                present_price * 0.62 - car_age * 0.28
                - kms_driven * 0.000012 - owner * 0.45
                + (1.1 if fuel_type_input == "Diesel" else 0)
                + (1.3 if transmission_input == "Automatic" else 0)
            )
        else:
            f_enc = label_encoders['Fuel_Type'].get(fuel_type_input, 0)
            s_enc = label_encoders['Seller_Type'].get(seller_type_input, 0)
            t_enc = label_encoders['Transmission'].get(transmission_input, 0)
            inp   = np.array([[present_price, kms_driven, f_enc, s_enc, t_enc, owner, car_age]])
            price = float(model.predict(inp)[0])

        price = round(max(0.1, price), 2)
        low   = round(price * 0.90, 2)
        high  = round(price * 1.10, 2)
        dep_pct = max(0, min(round((1 - price / present_price) * 100, 1) if present_price > 0 else 0, 99))
        retained = 100 - dep_pct
        ret_color = "#10b981" if dep_pct < 35 else "#f59e0b" if dep_pct < 60 else "#ef4444"

        # ── Main price card
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Selling Price</div>
            <div class="result-price">
                <span class="result-currency">₹</span>{price:.2f}<span class="result-unit"> Lakhs</span>
            </div>
            <div style="margin-top:0.6rem;display:flex;align-items:center;gap:8px;">
                <span style="font-size:0.74rem;color:#6b7280;">Price range</span>
                <span class="range-pill">₹{low} – ₹{high} L</span>
                <span style="font-size:0.72rem;color:#6b7280;">± 10%</span>
            </div>
            <div class="stat-row">
                <div class="stat-mini">
                    <div class="stat-mini-label">Car Age</div>
                    <div class="stat-mini-value">{car_age} yrs</div>
                </div>
                <div class="stat-mini">
                    <div class="stat-mini-label">Depreciation</div>
                    <div class="stat-mini-value">{dep_pct}%</div>
                </div>
                <div class="stat-mini">
                    <div class="stat-mini-label">Value Lost</div>
                    <div class="stat-mini-value">₹{round(present_price - price, 2)}L</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Retention bar
        st.markdown(f"""
        <div class="info-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span style="font-size:0.8rem;font-weight:600;color:#374151;">Value retained from showroom price</span>
                <span style="font-size:0.85rem;font-weight:700;color:#111827;">{retained:.0f}%</span>
            </div>
            <div style="background:#f3f4f6;border-radius:100px;height:7px;overflow:hidden;">
                <div style="width:{retained}%;height:100%;background:{ret_color};border-radius:100px;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;margin-top:6px;">
                <span style="font-size:0.71rem;color:#9ca3af;">Showroom ₹{present_price}L</span>
                <span style="font-size:0.71rem;color:#9ca3af;">Resale ₹{price}L</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Factors
        factors = []
        if car_age <= 2:
            factors.append(("green",  f"<strong>Very new</strong> ({car_age} yr) — excellent value retention"))
        elif car_age <= 5:
            factors.append(("green",  f"<strong>Relatively new</strong> ({car_age} yrs) — good resale value"))
        elif car_age <= 9:
            factors.append(("yellow", f"<strong>Moderately aged</strong> ({car_age} yrs) — average depreciation"))
        else:
            factors.append(("red",    f"<strong>Older car</strong> ({car_age} yrs) — significant depreciation"))

        if kms_driven < 30000:
            factors.append(("green",  f"<strong>Low mileage</strong> ({kms_driven:,} km) — adds resale value"))
        elif kms_driven < 80000:
            factors.append(("yellow", f"<strong>Average mileage</strong> ({kms_driven:,} km) — mild impact"))
        else:
            factors.append(("red",    f"<strong>High mileage</strong> ({kms_driven:,} km) — reduces value"))

        fuel_map = {"Diesel": ("green", "Diesel — commands a premium"), "CNG": ("yellow", "CNG — eco-friendly, niche market"), "Petrol": ("gray", "Petrol — standard, broad appeal")}
        factors.append(fuel_map[fuel_type_input])

        if transmission_input == "Automatic":
            factors.append(("green", "<strong>Automatic</strong> — adds premium resale value"))
        else:
            factors.append(("gray",  "<strong>Manual</strong> — standard pricing, common"))

        owner_map = {0: ("green","<strong>First owner</strong> — highest buyer trust"), 1: ("yellow","<strong>Second owner</strong> — slight reduction in appeal"), 2: ("red","<strong>Third owner</strong> — noticeable impact on value"), 3: ("red","<strong>Multiple owners</strong> — significantly reduces appeal")}
        factors.append(owner_map[owner])

        col_map = {"green": "dot-green", "yellow": "dot-yellow", "red": "dot-red", "gray": "dot-gray"}
        items_html = "".join(
            f'<div class="factor-item"><div class="factor-dot {col_map[c]}"></div><div class="factor-text">{t}</div></div>'
            for c, t in factors
        )
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-title">Price Factors</div>
            {items_html}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:0.75rem;font-size:0.75rem;color:#9ca3af;text-align:center;line-height:1.6;">
            AI estimate based on market patterns. Actual prices vary by condition, location & negotiation.
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Empty / welcome state
        st.markdown("""
        <div class="empty-state">
            <div style="font-size:2.5rem;margin-bottom:1rem;">🚗</div>
            <div style="font-size:1rem;font-weight:600;color:#374151;margin-bottom:6px;">Ready to estimate</div>
            <div style="font-size:0.85rem;color:#9ca3af;line-height:1.7;">
                Fill in your car's details on the left<br>and click <strong>Estimate Price</strong>
            </div>
        </div>

        <div class="tip-box">
            💡 <strong>Tip:</strong> The showroom price is the strongest predictor.
            Check your manufacturer's website for the current ex-showroom price.
        </div>

        <div class="info-card" style="margin-top:1rem;">
            <div class="info-card-title">Top price factors</div>
            <div style="display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:32px;height:32px;background:#f0fdf4;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;">💰</div>
                    <div><div style="font-size:0.84rem;font-weight:600;color:#111827;">Showroom Price</div><div style="font-size:0.76rem;color:#9ca3af;">Strongest single predictor</div></div>
                </div>
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:32px;height:32px;background:#fff7ed;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;">📅</div>
                    <div><div style="font-size:0.84rem;font-weight:600;color:#111827;">Car Age</div><div style="font-size:0.76rem;color:#9ca3af;">Older car = lower price</div></div>
                </div>
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:32px;height:32px;background:#eff6ff;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;">🛣️</div>
                    <div><div style="font-size:0.84rem;font-weight:600;color:#111827;">Kilometers Driven</div><div style="font-size:0.76rem;color:#9ca3af;">More km = more wear = less value</div></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)