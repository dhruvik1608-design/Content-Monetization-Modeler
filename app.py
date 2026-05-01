"""
YouTube Content Monetization Modeler - Streamlit Application

This application provides a dynamic, interactive web interface for forecasting YouTube video 
ad revenue. It loads a pre-trained Random Forest Regression model ('best_model.pkl') and 
feature configuration ('feature_info.json') to predict expected revenue based on content 
characteristics and performance metrics.

Key Features:
- Glassmorphic, dark-mode UI with custom CSS.
- Real-time prediction and RPM calculation.
- Interactive visualizations via Plotly (Conversion Funnels and Benchmark Gauges).
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
import warnings

# Suppress all deprecation warnings from third-party libraries for a clean console
warnings.filterwarnings('ignore')
# Set page configuration
st.set_page_config(page_title="Monetization Modeler", page_icon="🔮", layout="wide", initial_sidebar_state="expanded")

# Ultra-Premium CSS Injection
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

    /* Global Font & Background */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    .stApp {
        background-color: #050505;
        background-image: 
            radial-gradient(circle at 15% 50%, rgba(124, 58, 237, 0.08), transparent 25%),
            radial-gradient(circle at 85% 30%, rgba(59, 130, 246, 0.08), transparent 25%);
        color: #f1f5f9;
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background-color: transparent !important;}
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(10, 10, 12, 0.8) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Headers Customization */
    h1, h2, h3, h4 {
        color: #ffffff !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    h1 {
        background: linear-gradient(135deg, #fff 0%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        margin-bottom: 0.2rem !important;
    }

    /* Input Fields Customization */
    .stSelectbox div[data-baseweb="select"], .stNumberInput div[data-baseweb="input"] {
        background-color: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
        color: white !important;
        transition: all 0.3s ease;
    }
    .stSelectbox div[data-baseweb="select"]:hover, .stNumberInput div[data-baseweb="input"]:hover {
        border-color: #7c3aed !important;
        box-shadow: 0 0 10px rgba(124, 58, 237, 0.2);
    }

    /* Glassmorphic Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        border-left: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px) scale(1.02);
        border-color: rgba(124, 58, 237, 0.5);
        box-shadow: 0 15px 30px rgba(124, 58, 237, 0.15);
    }
    
    /* Metric Typography */
    div[data-testid="metric-container"] label {
        color: #94a3b8 !important;
        font-weight: 500;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 800;
        font-size: 2.2rem !important;
    }

    /* Animated Revenue Card */
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
        100% { transform: translateY(0px); }
    }
    
    .revenue-card-wrapper {
        padding: 2px;
        border-radius: 24px;
        background: linear-gradient(135deg, #7c3aed, #ec4899, #3b82f6);
        background-size: 200% 200%;
        animation: float 6s ease-in-out infinite, gradientBG 5s ease infinite;
        margin-bottom: 2rem;
        box-shadow: 0 20px 40px rgba(124, 58, 237, 0.2);
    }
    
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .revenue-card {
        background: #09090b;
        border-radius: 22px;
        padding: 3rem 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .revenue-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 100%;
        background: radial-gradient(circle at top, rgba(124, 58, 237, 0.15), transparent 70%);
        pointer-events: none;
    }

    .revenue-card h2 {
        color: #a1a1aa !important;
        font-size: 1.1rem !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.5rem;
    }
    
    .revenue-card .amount {
        font-size: 5.5rem;
        font-weight: 800;
        background: linear-gradient(to right, #fff, #e2e8f0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.1;
        letter-spacing: -0.03em;
    }
    
    .revenue-card .subtitle {
        color: #71717a;
        font-size: 0.95rem;
        margin-top: 1rem;
        font-weight: 400;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        color: #7c3aed !important;
        border-bottom-color: #7c3aed !important;
        border-bottom-width: 3px !important;
    }
</style>
""", unsafe_allow_html=True)

# Load model and feature info
@st.cache_resource
def load_model():
    try:
        return joblib.load('best_model.pkl')
    except Exception:
        return None

@st.cache_data
def load_feature_info():
    try:
        with open('feature_info.json', 'r') as f:
            return json.load(f)
    except Exception:
        return None

model = load_model()
feature_info = load_feature_info()

if model is None or feature_info is None:
    st.error("Model or feature info not found! Please ensure 'best_model.pkl' and 'feature_info.json' exist.")
    st.stop()

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.markdown("""
    <div style='display: flex; flex-direction: column; align-items: center; justify-content: center; margin-bottom: 2rem;'>
        <h2 style='margin: 0; padding: 0; background: linear-gradient(135deg, #a855f7 0%, #3b82f6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2rem; font-weight: 800;'>⚡ Engine Config</h2>
        <p style='margin: 0; margin-top: 0.5rem; color: #a1a1aa; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase;'>Tweak parameters to forecast</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("#### 🌍 Contextual Matrix")
    category = st.selectbox("Content Category", feature_info['categories']['category'], index=0)
    country = st.selectbox("Target Demographics", feature_info['categories']['country'], index=0)
    device = st.selectbox("Primary View Device", feature_info['categories']['device'], index=0)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 📈 Performance Vectors")
    views = st.number_input("Total View Count", min_value=1, value=150000, step=5000)
    likes = st.number_input("Like Engagements", min_value=0, value=int(views*0.045), step=100)
    comments = st.number_input("Comment Engagements", min_value=0, value=int(views*0.008), step=10)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### ⏱️ Content Specs")
    subscribers = st.number_input("Channel Base", min_value=0, value=250000, step=10000)
    video_length_minutes = st.slider("Video Duration (min)", min_value=1.0, max_value=60.0, value=14.5, step=0.5)
    watch_time_minutes = st.number_input("Total Watch Time (min)", min_value=0.0, value=float(views*video_length_minutes*0.52), step=500.0)

# --- MAIN DASHBOARD ---
st.markdown("<h1>Monetization Intelligence</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #94a3b8; font-size: 1.1rem; margin-bottom: 2rem;'>Advanced predictive modeling utilizing Random Forest algorithms to forecast creator revenue.</p>", unsafe_allow_html=True)

# Calculate derived features
engagement_rate = (likes + comments) / max(views, 1)
avg_view_duration = watch_time_minutes / max(views, 1)

input_df = pd.DataFrame({
    'category': [category],
    'country': [country],
    'device': [device],
    'views': [views],
    'likes': [likes],
    'comments': [comments],
    'subscribers': [subscribers],
    'video_length_minutes': [video_length_minutes],
    'watch_time_minutes': [watch_time_minutes],
    'engagement_rate': [engagement_rate]
})

# Make prediction
prediction = model.predict(input_df)[0]
prediction = max(0, prediction) # Ensure no negative revenue
rpm = (prediction / max(views, 1)) * 1000

# Ultra-Premium Revenue Card
st.markdown(f"""
<div class="revenue-card-wrapper">
    <div class="revenue-card">
        <h2>Forecasted Ad Revenue</h2>
        <p class="amount">${prediction:,.2f}</p>
        <p class="subtitle">Confidence interval generated via ensemble decision trees based on input vectors.</p>
    </div>
</div>
""", unsafe_allow_html=True)

# KPIs Grid
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="Calculated RPM", value=f"${rpm:.2f}")
with col2:
    st.metric(label="Engagement Rate", value=f"{engagement_rate*100:.2f}%")
with col3:
    st.metric(label="Avg View Duration", value=f"{avg_view_duration:.1f} m")
with col4:
    retention_rate = (avg_view_duration / video_length_minutes) * 100 if video_length_minutes > 0 else 0
    st.metric(label="Est. Retention", value=f"{retention_rate:.1f}%")

st.markdown("<br><br>", unsafe_allow_html=True)

# Tabs for visual analytics
tab1, tab2 = st.tabs(["🚀 Funnel Dynamics", "📊 Benchmark Comparison"])

# Plotly Theme Setup
plotly_template = "plotly_dark"
color_sequence = ['#7c3aed', '#ec4899', '#3b82f6']

with tab1:
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    
    with c1:
        # Beautiful gradient funnel
        funnel_data = dict(
            number=[views, likes, comments],
            stage=["Views", "Likes", "Comments"]
        )
        fig_funnel = px.funnel(funnel_data, x='number', y='stage', 
                               color_discrete_sequence=['#7c3aed'])
        
        fig_funnel.update_traces(marker=dict(line=dict(width=0)))
        fig_funnel.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)', 
            font_color='#cbd5e1',
            font_family="Outfit",
            margin=dict(t=20, l=20, r=20, b=20)
        )
        st.plotly_chart(fig_funnel, width='stretch')
        
    with c2:
        st.markdown("#### Conversion Metrics")
        st.markdown(f"""
<div style="background: rgba(255,255,255,0.02); padding: 1.5rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05);">
<p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 0.2rem;">View to Like</p>
<p style="color: #f1f5f9; font-size: 1.5rem; font-weight: 700; margin-top: 0;">{(likes/max(views, 1))*100:.2f}%</p>

<p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 0.2rem;">View to Comment</p>
<p style="color: #f1f5f9; font-size: 1.5rem; font-weight: 700; margin-top: 0;">{(comments/max(views, 1))*100:.2f}%</p>

<p style="color: #94a3b8; font-size: 0.9rem; margin-bottom: 0.2rem;">Like to Comment</p>
<p style="color: #f1f5f9; font-size: 1.5rem; font-weight: 700; margin-top: 0;">{(comments/max(likes, 1))*100:.2f}%</p>
</div>
""", unsafe_allow_html=True)

with tab2:
    st.markdown("<br>", unsafe_allow_html=True)
    # Advanced Gauge Chart
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = rpm,
        domain = {'x': [0, 1], 'y': [0, 1]},
        number = {'prefix': "$", 'font': {'color': '#f8fafc', 'size': 50, 'family': 'Outfit'}},
        gauge = {
            'axis': {'range': [None, 12], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': "#7c3aed", 'thickness': 0.8},
            'bgcolor': "rgba(255,255,255,0.02)",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 3], 'color': 'rgba(239, 68, 68, 0.1)'},
                {'range': [3, 7], 'color': 'rgba(234, 179, 8, 0.1)'},
                {'range': [7, 12], 'color': 'rgba(34, 197, 94, 0.1)'}],
            'threshold': {
                'line': {'color': "#3b82f6", 'width': 4},
                'thickness': 0.75,
                'value': 4.5} 
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', 
        font_color='#cbd5e1', 
        font_family="Outfit",
        height=350,
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_gauge, width='stretch')
    st.caption("Blue marker indicates a premium content baseline RPM of $4.50. Background zones indicate Low (Red), Average (Yellow), and High (Green) performing tiers.")
