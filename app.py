import streamlit as st
import joblib
import pandas as pd
import numpy as np
import base64

# --- CUSTOM SVG LOGO (Base64 Encoded for perfect rendering) ---
SVG_LOGO_RAW = """
<svg width="100" height="100" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <!-- Ethiopian Flag Circle -->
  <clipPath id="circleClip"><circle cx="50" cy="50" r="48"/></clipPath>
  <g clip-path="url(#circleClip)">
    <rect x="0" y="0" width="100" height="33" fill="#009B3A"/> <!-- Green -->
    <rect x="0" y="33" width="100" height="34" fill="#FCDD09"/> <!-- Yellow -->
    <rect x="0" y="67" width="100" height="33" fill="#EF2118"/> <!-- Red -->
  </g>
  <!-- Border -->
  <circle cx="50" cy="50" r="48" fill="none" stroke="#1a1a1a" stroke-width="3"/>
  <!-- Mother and Child Silhouette -->
  <g fill="#1a1a1a" opacity="0.85">
    <circle cx="40" cy="35" r="8" />
    <path d="M40,43 C30,45 25,65 35,80 L45,80 C55,65 50,45 40,43 Z" />
    <path d="M42,50 C50,53 55,50 58,45" stroke="#1a1a1a" stroke-width="3" fill="none" stroke-linecap="round"/>
    <circle cx="60" cy="46" r="6" />
    <path d="M60,52 C66,55 69,65 64,73 L55,73 C52,65 55,55 60,52 Z" />
  </g>
</svg>
"""

# Encode SVG to Base64
LOGO_B64 = base64.b64encode(SVG_LOGO_RAW.encode("utf-8")).decode("utf-8")
LOGO_HTML = f'<img src="data:image/svg+xml;base64,{LOGO_B64}" width="90" style="display: block; margin: auto;">'

# --- COMPACT LAYOUT CSS ---
st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 1rem;}
    h1, h2, h3 {margin-top: 0.5rem; margin-bottom: 0.5rem;}
    .element-container {margin-bottom: 0.2rem;}
    div.row-widget.stRadio > div{flex-direction:row;align-items: center;}
</style>
""", unsafe_allow_html=True)

# --- LANGUAGE DICTIONARY ---
LANG = {
    'en': {
        'title': "Maternal Health Triage",
        'subtitle': "AI-Powered Risk Screening for African Clinics",
        'info': "⚠️ **Triage Tool:** Ensemble Model (RF+XGB) + SMOTE. Optimized for **High Recall** to ensure high-risk mothers are not missed.",
        'input_header': "### Patient Vitals",
        'age': "Age (years)",
        'systolic': "Systolic BP (mmHg)",
        'diastolic': "Diastolic BP (mmHg)",
        'bs': "Blood Sugar (mmol/L)",
        'temp': "Body Temp (°F)",
        'hr': "Heart Rate (bpm)",
        'slider_header': "### Sensitivity",
        'slider_label': "Decision Threshold (Lower = Higher Recall)",
        'slider_help': "Standard models use 0.50. By lowering to 0.20, we catch more high-risk mothers (Higher Recall) at the cost of a few extra false alarms (Lower Precision).",
        'button': "Screen Patient Risk",
        'high_risk_title': "⚠️ HIGH RISK DETECTED",
        'high_risk_text': "Probability: {prob}% | Immediate clinical attention required.",
        'low_risk_title': "✅ ROUTINE CARE",
        'low_risk_text': "Probability: {prob}% | Standard monitoring sufficient.",
        'caption': "Triage Threshold set to {th}.",
        'footer': "AI in Healthcare Bootcamp 2026 | Model: Ensemble + SMOTE",
        'lang_label': "Language / ቋንቋ",
        'dev_credit': "Developed by **Tewodros Setargew Birle** | Digital Health Africa AI In Healthcare Certification"
    },
    'am': {
        'title': "የእናት ጤና ምርመራ",
        'subtitle': "ለአፍሪካ ክሊኒኮች AI የአደጋ መገምገሚያ",
        'info': "⚠️ **የህክምና መሳሪያ:** የተቀናጀ ሞዴል (RF+XGB) + SMOTE። ከፍተኛ አደጋ ላይ ያሉ እናቶች እንዳይዘነጉ በተለይ **ከፍተኛ መልስ ሰጭነት (Recall)** ላይ ተመራመሯል።",
        'input_header': "### የታካሚው ምልክቶች",
        'age': "እድሜ (በዓመት)",
        'systolic': "ሲስቶሊክ የደም ግፊት",
        'diastolic': "ዳያስቶሊክ የደም ግፊት",
        'bs': "የደም ስኳር (mmol/L)",
        'temp': "የሰውነት ሙቀት (°F)",
        'hr': "የልብ ምት (bpm)",
        'slider_header': "### ስሜታዊነት",
        'slider_label': "ውሳኔ መግቢያ (ዝቅ ያለ = ከፍተኛ Recall)",
        'slider_help': "መደበኛ ሞዴሎች 0.50 ይጠቀማሉ። ወደ 0.20 በመቀነስ በአደጋ ላይ ያሉ ተጨማሪ እናቶችን እናገኛለን።",
        'button': "የታካሚውን አደጋ ያጣሩ",
        'high_risk_title': "⚠️ ከፍተኛ አደጋ ተገኝቷል",
        'high_risk_text': "ዕድል: {prob}% | አፋጣኝ የህክምና ጥንቅር ያስፈልጋል።",
        'low_risk_title': "✅ መደበኛ እንክብካቤ",
        'low_risk_text': "ዕድል: {prob}% | መደበኛ ክትትል በቂ ነው።",
        'caption': "የስርዓተ ቅኝት መግቢያ ወደ {th} ተዘጋጅ።",
        'footer': "AI in Healthcare Bootcamp 2026 | ሞዴል: Ensemble + SMOTE",
        'lang_label': "Language / ቋንቋ",
        'dev_credit': "ገንቢ: **ቴዎድሮስ ሰታርግው ብርሌ** | Digital Health Africa AI In Healthcare Certification"
    }
}

# --- PAGE CONFIG ---
st.set_page_config(page_title="Maternal Risk Triage", page_icon="🩺", layout="centered")

# --- LANGUAGE SELECTOR & CREDITS IN SIDEBAR ---
lang_choice = st.sidebar.selectbox(
    LANG['en']['lang_label'], 
    ['English', 'አማርኛ (Amharic)'], 
    index=0
)
L = 'am' if lang_choice == 'አማርኛ (Amharic)' else 'en'

st.sidebar.markdown("---")
st.sidebar.markdown(LANG[L]['dev_credit'])

# --- LOAD MODEL (THIS WAS MISSING!) ---
@st.cache_resource
def load_model():
    model = joblib.load('maternal_risk_model.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

model, expected_features = load_model()

# --- DISPLAY LOGO & HEADER (Side-by-Side for compactness) ---
col_logo, col_title = st.columns([1, 3])

with col_logo:
    st.markdown(LOGO_HTML, unsafe_allow_html=True)

with col_title:
    st.markdown(f"""
        <h1 style='color: #FF4B4B; margin-bottom: 0;'>🩺 {LANG[L]['title']}</h1>
        <p style='color: gray; margin-top: 0;'>{LANG[L]['subtitle']}</p>
    """, unsafe_allow_html=True)

# --- AFRICAN CONTEXT NOTE ---
st.info(LANG[L]['info'])

# --- USER INPUT FORM (Compact grid) ---
st.markdown(LANG[L]['input_header'])

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(LANG[L]['age'], min_value=10, max_value=70, value=25)
with col2:
    systolic_bp = st.number_input(LANG[L]['systolic'], min_value=80, max_value=200, value=120)
with col3:
    diastolic_bp = st.number_input(LANG[L]['diastolic'], min_value=50, max_value=150, value=80)

with col1:
    blood_sugar = st.number_input(LANG[L]['bs'], min_value=2.0, max_value=20.0, value=7.0, step=0.1)
with col2:
    body_temp = st.number_input(LANG[L]['temp'], min_value=95.0, max_value=110.0, value=98.0, step=0.1)
with col3:
    heart_rate = st.number_input(LANG[L]['hr'], min_value=40, max_value=200, value=80)

# --- THRESHOLD SLIDER ---
st.markdown(LANG[L]['slider_header'])
threshold = st.slider(
    LANG[L]['slider_label'],
    min_value=0.10, max_value=0.50, value=0.20, step=0.05,
    help=LANG[L]['slider_help']
)

# --- PREDICTION LOGIC ---
if st.button(LANG[L]['button'], use_container_width=True):
    
    # Create DataFrame
    input_data = pd.DataFrame({
        'Age': [age],
        'SystolicBP': [systolic_bp],
        'DiastolicBP': [diastolic_bp],
        'BS': [blood_sugar],
        'BodyTemp': [body_temp],
        'HeartRate': [heart_rate]
    })
    
    # Ensure column order matches training
    input_data = input_data[expected_features]
    
    # Get probability
    high_risk_prob = model.predict_proba(input_data)[0][1]
    
    # Apply chosen threshold
    is_high_risk = high_risk_prob >= threshold

    st.markdown("---")
    
    # Display Result
    prob_formatted = f"{high_risk_prob*100:.1f}"
    
    if is_high_risk:
        st.markdown(f"<div style='background-color:#ff4b4b; padding:15px; border-radius:10px'><h2 style='color:white; text-align:center; margin:0;'>{LANG[L]['high_risk_title']}</h2><p style='color:white; text-align:center; margin:0;'>{LANG[L]['high_risk_text'].format(prob=prob_formatted)}</p></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='background-color:#00cc96; padding:15px; border-radius:10px'><h2 style='color:white; text-align:center; margin:0;'>{LANG[L]['low_risk_title']}</h2><p style='color:white; text-align:center; margin:0;'>{LANG[L]['low_risk_text'].format(prob=prob_formatted)}</p></div>", unsafe_allow_html=True)

    st.caption(LANG[L]['caption'].format(th=threshold))

st.markdown("---")
st.caption(LANG[L]['footer'])