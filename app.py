import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import google.generativeai as genai
import json
import time
import io
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score
)

# ─────────────────────────── CSV normalizer ─────────────────────────
def normalize_columns(df):
    """Rename common column variants so the rest of the app sees one consistent schema."""
    rename_map = {
        'Predicted_Machine_failure': 'Machine failure',
        'machine failure':           'Machine failure',
        'Machine_failure':           'Machine failure',
        'failure':                   'Machine failure',
    }
    df = df.rename(columns=rename_map)
    # Drop sub-failure flag columns that confuse the model
    sub_cols = [c for c in df.columns if c in ['TWF','HDF','PWF','OSF','RNF']]
    if sub_cols:
        df = df.drop(columns=sub_cols)
    # If still no Machine failure column, try to find any binary 0/1 column
    if 'Machine failure' not in df.columns:
        for col in df.columns:
            if df[col].dropna().isin([0,1]).all() and col not in ['id']:
                df = df.rename(columns={col: 'Machine failure'})
                break
    return df


# ─────────────────────────── Page Config ────────────────────────────
st.set_page_config(
    page_title="TataSense | Machine Failure Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────── CSS ────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    /* Header banner */
    .hero-banner {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1b2a 50%, #162032 100%);
        border: 1px solid #2d4a6e;
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(0,162,255,0.06) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #e8f4fd;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-title span { color: #00a2ff; }
    .hero-sub {
        font-size: 0.95rem;
        color: #8aabb8;
        margin-top: 6px;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0,162,255,0.12);
        border: 1px solid rgba(0,162,255,0.3);
        color: #00a2ff;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 20px;
        margin-top: 12px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a2540, #0f1a2d);
        border: 1px solid #243b55;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        transition: all 0.2s;
    }
    .metric-card:hover { border-color: #00a2ff; transform: translateY(-2px); }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00a2ff; }
    .metric-label { font-size: 0.8rem; color: #8aabb8; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #c8dff0;
        border-left: 3px solid #00a2ff;
        padding-left: 12px;
        margin: 24px 0 16px 0;
    }

    /* Prediction result box */
    .pred-safe {
        background: linear-gradient(135deg, #0a2818, #0d3322);
        border: 1px solid #1a6640;
        border-radius: 12px;
        padding: 20px 28px;
        color: #4ade80;
        font-size: 1.2rem;
        font-weight: 600;
        text-align: center;
    }
    .pred-fail {
        background: linear-gradient(135deg, #2a0a0a, #3a1010);
        border: 1px solid #8b2020;
        border-radius: 12px;
        padding: 20px 28px;
        color: #f87171;
        font-size: 1.2rem;
        font-weight: 600;
        text-align: center;
    }

    /* Gemini chat */
    .chat-bubble-ai {
        background: linear-gradient(135deg, #1a2540, #0f1a2d);
        border: 1px solid #243b55;
        border-radius: 12px 12px 12px 0;
        padding: 14px 18px;
        color: #d4e8f5;
        font-size: 0.9rem;
        line-height: 1.6;
        margin-bottom: 12px;
    }
    .chat-bubble-user {
        background: rgba(0,162,255,0.1);
        border: 1px solid rgba(0,162,255,0.25);
        border-radius: 12px 12px 0 12px;
        padding: 14px 18px;
        color: #c8dff0;
        font-size: 0.9rem;
        margin-bottom: 12px;
        text-align: right;
    }
    .ai-label {
        font-size: 0.72rem;
        color: #00a2ff;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
    }
    .user-label {
        font-size: 0.72rem;
        color: #8aabb8;
        text-align: right;
        margin-bottom: 6px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0d1520 !important;
        border-right: 1px solid #1e3050;
    }
    .stSidebar .stMarkdown { color: #8aabb8; }

    /* Status tags */
    .tag-safe { background: #0a3320; border: 1px solid #1a6640; color: #4ade80; padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }
    .tag-fail { background: #3a0a0a; border: 1px solid #8b2020; color: #f87171; padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }

    /* Stbutton override */
    .stButton > button {
        background: linear-gradient(135deg, #0060b0, #0080cc);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: all 0.2s;
        width: 100%;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #0070cc, #00a0e0); }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stNumberInput"] label { color: #c8dff0 !important; font-size: 0.85rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── Session state ──────────────────────────
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "metrics" not in st.session_state:
    st.session_state.metrics = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "df" not in st.session_state:
    st.session_state.df = None
if "feature_importance" not in st.session_state:
    st.session_state.feature_importance = None
if "predictions_log" not in st.session_state:
    st.session_state.predictions_log = []


# ─────────────────────────── Data generation ────────────────────────
@st.cache_data
def generate_synthetic_data(n=10000, seed=42):
    np.random.seed(seed)
    product_types = np.random.choice(['L', 'M', 'H'], size=n, p=[0.6, 0.3, 0.1])
    air_temp   = np.random.normal(300, 2, n)
    proc_temp  = air_temp + np.random.normal(10, 1, n)
    rpm        = np.random.normal(1500, 150, n)
    torque     = np.random.normal(40, 10, n)
    tool_wear  = np.random.randint(0, 250, n)

    failure_prob = (
        0.02
        + 0.40 * (tool_wear > 200)
        + 0.30 * (torque > 60)
        + 0.25 * ((proc_temp - air_temp) > 12)
        + 0.20 * (rpm < 1200)
        + np.random.normal(0, 0.02, n)
    )
    failure = (np.random.rand(n) < failure_prob.clip(0, 1)).astype(int)

    df = pd.DataFrame({
        'id': range(n),
        'Product ID': [f"{t}{np.random.randint(10000,99999)}" for t in product_types],
        'Type': product_types,
        'Air temperature [K]': air_temp,
        'Process temperature [K]': proc_temp,
        'Rotational speed [rpm]': rpm.clip(500, 3000),
        'Torque [Nm]': torque.clip(5, 80),
        'Tool wear [min]': tool_wear,
        'Machine failure': failure
    })
    return df


# ─────────────────────────── Model training ─────────────────────────
def train_model(df):
    drop_cols = [c for c in ['id', 'Product ID'] if c in df.columns]
    data = df.drop(columns=drop_cols).copy()
    data['Temp_Diff'] = data['Process temperature [K]'] - data['Air temperature [K]']
    data['Power']     = data['Rotational speed [rpm]'] * data['Torque [Nm]']
    data = data.drop(columns=['Process temperature [K]'])

    X = data.drop(columns=['Machine failure'])
    y = data['Machine failure']

    cat_cols = ['Type']
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
    ])

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=100, random_state=42,
            n_jobs=-1, class_weight='balanced'
        ))
    ])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)

    y_pred      = pipeline.predict(X_val)
    y_pred_prob = pipeline.predict_proba(X_val)[:, 1]
    roc_auc     = roc_auc_score(y_val, y_pred_prob)
    report      = classification_report(y_val, y_pred, output_dict=True)
    cm          = confusion_matrix(y_val, y_pred)
    fpr, tpr, _ = roc_curve(y_val, y_pred_prob)
    prec, rec, _= precision_recall_curve(y_val, y_pred_prob)

    # Feature importance
    cat_feats     = pipeline.named_steps['preprocessor'].transformers_[1][1].get_feature_names_out(cat_cols)
    all_feat_names = np.concatenate([num_cols, cat_feats])
    importances   = pipeline.named_steps['classifier'].feature_importances_

    metrics = {
        'roc_auc': roc_auc,
        'report': report,
        'cm': cm,
        'fpr': fpr,
        'tpr': tpr,
        'prec': prec,
        'rec': rec,
        'X_val': X_val,
        'y_val': y_val,
        'y_pred': y_pred,
        'y_pred_prob': y_pred_prob,
        'num_cols': num_cols,
        'feature_names': all_feat_names,
        'importances': importances,
        'n_train': len(X_train),
        'n_val': len(X_val),
        'failure_rate': y.mean() * 100
    }
    return pipeline, metrics


# ─────────────────────────── Predict single ─────────────────────────
def predict_single(pipeline, metrics, inputs: dict):
    df_in = pd.DataFrame([inputs])
    df_in['Temp_Diff'] = df_in['Process temperature [K]'] - df_in['Air temperature [K]']
    df_in['Power']     = df_in['Rotational speed [rpm]'] * df_in['Torque [Nm]']
    df_in = df_in.drop(columns=['Process temperature [K]'])
    proba = pipeline.predict_proba(df_in)[0][1]
    pred  = int(proba >= 0.5)
    return pred, proba


# ─────────────────────────── Gemini ─────────────────────────────────
def get_gemini_response(api_key: str, user_msg: str, context: str, history: list):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    system_context = f"""You are TataSense AI, an expert industrial ML advisor for Tata Steel's 
predictive maintenance system. You help engineers understand machine failure predictions, 
model metrics, and operational insights.

CURRENT MODEL CONTEXT:
{context}

Guidelines:
- Be concise, technical yet accessible
- Use data from the context when answering
- Suggest actionable maintenance steps when relevant
- If asked about failure causes, reference sensor data (tool wear, torque, temperature diff, power)
- Keep responses under 250 words unless specifically asked for detail
"""

    full_history = []
    for turn in history[-6:]:  # keep last 6 turns for context
        full_history.append({"role": turn["role"], "parts": [turn["content"]]})

    chat = model.start_chat(history=full_history)
    response = chat.send_message(f"{system_context}\n\nUser question: {user_msg}")
    return response.text


# ─────────────────────────── Sidebar ────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-size:2rem;'>⚙️</div>
        <div style='color:#00a2ff; font-weight:700; font-size:1.1rem;'>TataSense</div>
        <div style='color:#5a8aa8; font-size:0.75rem;'>Predictive Maintenance AI</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='color:#8aabb8; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:8px;'>Navigation</div>", unsafe_allow_html=True)

    page = st.radio("", [
        "🏠 Dashboard",
        "📊 Model Analytics",
        "🔍 Live Prediction",
        "🤖 Gemini AI Chat",
        "📋 Prediction Log"
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("<div style='color:#8aabb8; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:8px;'>Data Source</div>", unsafe_allow_html=True)

    data_source = st.radio("", ["Use synthetic demo data", "Upload CSV"], label_visibility="collapsed")

    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload train.csv", type=["csv"])
        if uploaded:
            raw = pd.read_csv(uploaded)
            st.session_state.df = normalize_columns(raw)
            if 'Machine failure' not in st.session_state.df.columns:
                st.error("❌ Could not find a failure column. Make sure your CSV has a 'Machine failure' or 'Predicted_Machine_failure' column.")
            else:
                st.success(f"✅ Loaded {len(st.session_state.df):,} rows")

    st.markdown("---")
    gemini_key = st.text_input("🔑 Gemini API Key", type="password", placeholder="AIza...")
    if gemini_key:
        st.markdown("<div style='color:#4ade80; font-size:0.8rem;'>✓ Gemini key set</div>", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("⚡ Train / Retrain Model"):
        if st.session_state.df is None or data_source == "Use synthetic demo data":
            with st.spinner("Generating synthetic Tata Steel data..."):
                st.session_state.df = generate_synthetic_data()
        with st.spinner("Training Random Forest pipeline..."):
            pip, met = train_model(st.session_state.df)
            st.session_state.pipeline = pip
            st.session_state.metrics  = met
            st.session_state.model_trained = True
        st.success("✅ Model trained!")

    st.markdown("""
    <div style='margin-top:20px; padding:12px; background:#0a1520; border-radius:8px; border:1px solid #1e3050;'>
        <div style='color:#5a8aa8; font-size:0.72rem; line-height:1.6;'>
        📌 <b style='color:#8aabb8;'>Model:</b> Random Forest<br>
        📌 <b style='color:#8aabb8;'>Imbalance:</b> class_weight balanced<br>
        📌 <b style='color:#8aabb8;'>Features:</b> Power, Temp_Diff<br>
        📌 <b style='color:#8aabb8;'>Split:</b> Stratified 80/20
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────── Hero banner ────────────────────────────
if st.session_state.model_trained:
    _status_html = f'''<div style="color:#4ade80; font-size:0.85rem; font-weight:600;">&#x1F7E2; Model Active</div>
            <div style="color:#5a8aa8; font-size:0.75rem;">ROC-AUC: {st.session_state.metrics.get("roc_auc", 0):.4f}</div>'''
else:
    _status_html = '''<div style="color:#f59e0b; font-size:0.85rem; font-weight:600;">&#x26A0;&#xFE0F; Model Not Trained</div>
            <div style="color:#5a8aa8; font-size:0.75rem;">Click &quot;Train Model&quot; in sidebar</div>'''

st.markdown(f"""
<div class="hero-banner">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap;">
        <div>
            <div class="hero-title">Tata<span>Sense</span> &mdash; Machine Failure Intelligence</div>
            <div class="hero-sub">AI-powered predictive maintenance for industrial equipment · Powered by Random Forest + Gemini</div>
            <div class="hero-badge">&#x1F3ED; Tata Steel · Production ML System</div>
        </div>
        <div style="text-align:right; margin-top:8px;">
            {_status_html}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    if not st.session_state.model_trained:
        st.info("👈 Click **Train / Retrain Model** in the sidebar to get started.")
        st.markdown("""
        <div style='background:#0d1520; border:1px solid #1e3050; border-radius:12px; padding:24px; margin-top:16px;'>
            <div style='color:#c8dff0; font-size:1rem; font-weight:600; margin-bottom:12px;'>About This System</div>
            <div style='color:#8aabb8; font-size:0.88rem; line-height:1.8;'>
            This app implements the <b style='color:#c8dff0;'>Tata Steel Machine Failure Prediction</b> ML pipeline. 
            It uses a <b style='color:#00a2ff;'>Random Forest Classifier</b> with engineered features 
            (<code>Power</code>, <code>Temp_Diff</code>) to predict equipment failures from sensor telemetry.<br><br>
            Key capabilities:<br>
            • <b>EDA insights</b> with interactive Plotly charts<br>
            • <b>Imbalance-aware</b> training (stratified split + cost-sensitive learning)<br>
            • <b>Live predictions</b> from manual sensor inputs<br>
            • <b>Gemini AI chat</b> for natural-language analysis and advice
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        m = st.session_state.metrics
        df = st.session_state.df

        # KPI Row
        col1, col2, col3, col4, col5 = st.columns(5)
        kpis = [
            ("ROC-AUC", f"{m['roc_auc']:.4f}"),
            ("Failure Recall", f"{m['report']['1']['recall']:.2%}"),
            ("Failure Precision", f"{m['report']['1']['precision']:.2%}"),
            ("F1 Score", f"{m['report']['1']['f1-score']:.2%}"),
            ("Failure Rate", f"{m['failure_rate']:.1f}%"),
        ]
        for col, (label, val) in zip([col1, col2, col3, col4, col5], kpis):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-header'>📡 Sensor Data Overview</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            _fail_col = 'Machine failure' if 'Machine failure' in df.columns else df.columns[-1]
            fig = px.histogram(df, x='Torque [Nm]', color=_fail_col,
                               color_discrete_map={0: '#00a2ff', 1: '#f87171'},
                               nbins=40, barmode='overlay', opacity=0.75,
                               title="Torque Distribution by Failure Status",
                               labels={_fail_col: 'Failure'})
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0',
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            df_plot = df.copy()
            df_plot['Temp_Diff'] = df_plot['Process temperature [K]'] - df_plot['Air temperature [K]']
            _sample = df_plot.sample(min(2000,len(df_plot)), random_state=42)
            fig2 = px.scatter(_sample,
                              x='Temp_Diff', y='Torque [Nm]',
                              color=_sample[_fail_col].astype(str),
                              color_discrete_map={'0': '#00a2ff', '1': '#f87171'},
                              title="Temperature Diff vs Torque (sampled 2k)",
                              opacity=0.6,
                              labels={'color': 'Failure'})
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0',
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
            )
            st.plotly_chart(fig2, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig3 = px.histogram(df, x='Tool wear [min]', color=_fail_col,
                                color_discrete_map={0: '#00a2ff', 1: '#f87171'},
                                nbins=40, barmode='overlay', opacity=0.75,
                                title="Tool Wear Distribution",
                                labels={_fail_col: 'Failure'})
            fig3.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0',
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
            )
            st.plotly_chart(fig3, use_container_width=True)

        with c4:
            fail_by_type = df.groupby('Type')[_fail_col].agg(['mean', 'count']).reset_index()
            fail_by_type.columns = ['Type', 'Failure Rate', 'Count']
            fail_by_type['Failure Rate'] = fail_by_type['Failure Rate'] * 100
            fig4 = px.bar(fail_by_type, x='Type', y='Failure Rate',
                          color='Type', text='Failure Rate',
                          color_discrete_sequence=['#00a2ff', '#a855f7', '#f59e0b'],
                          title="Failure Rate by Product Type (%)")
            fig4.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig4.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0', showlegend=False,
                xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
            )
            st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# PAGE: MODEL ANALYTICS
# ════════════════════════════════════════════════════════════════════
elif page == "📊 Model Analytics":
    if not st.session_state.model_trained:
        st.info("👈 Train the model first from the sidebar.")
    else:
        m = st.session_state.metrics
        st.markdown("<div class='section-header'>Model Performance Metrics</div>", unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["ROC & PR Curves", "Confusion Matrix", "Feature Importance"])

        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=m['fpr'], y=m['tpr'], mode='lines',
                    line=dict(color='#00a2ff', width=2.5),
                    name=f"ROC (AUC={m['roc_auc']:.4f})"
                ))
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode='lines',
                    line=dict(color='#4a5568', dash='dash', width=1),
                    name='Random Classifier'
                ))
                fig_roc.update_layout(
                    title="ROC Curve", xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                    font_color='#8aabb8', title_font_color='#c8dff0',
                    legend=dict(bgcolor='rgba(0,0,0,0)'),
                    xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
                )
                st.plotly_chart(fig_roc, use_container_width=True)

            with c2:
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(
                    x=m['rec'], y=m['prec'], mode='lines',
                    line=dict(color='#a855f7', width=2.5),
                    name="Precision-Recall"
                ))
                fig_pr.update_layout(
                    title="Precision-Recall Curve", xaxis_title="Recall",
                    yaxis_title="Precision",
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                    font_color='#8aabb8', title_font_color='#c8dff0',
                    legend=dict(bgcolor='rgba(0,0,0,0)'),
                    xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
                )
                st.plotly_chart(fig_pr, use_container_width=True)

            st.markdown("<div class='section-header'>Classification Report</div>", unsafe_allow_html=True)
            report = m['report']
            rows = []
            for cls in ['0', '1']:
                label = "No Failure" if cls == '0' else "⚠️ Failure"
                rows.append({
                    "Class": label,
                    "Precision": f"{report[cls]['precision']:.3f}",
                    "Recall":    f"{report[cls]['recall']:.3f}",
                    "F1-Score":  f"{report[cls]['f1-score']:.3f}",
                    "Support":   int(report[cls]['support'])
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with tab2:
            cm = m['cm']
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm[::-1],
                x=['Predicted: No Failure', 'Predicted: Failure'],
                y=['Actual: Failure', 'Actual: No Failure'],
                colorscale=[[0, '#0a1a2a'], [0.5, '#0050a0'], [1, '#00a2ff']],
                text=cm[::-1], texttemplate="%{text}",
                showscale=False
            ))
            fig_cm.update_layout(
                title="Confusion Matrix", height=380,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0'
            )
            col_cm, _ = st.columns([2, 1])
            with col_cm:
                st.plotly_chart(fig_cm, use_container_width=True)

            tn, fp, fn, tp = cm.ravel()
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("True Positives (Caught Failures)", tp)
            col_b.metric("False Negatives (Missed Failures)", fn, delta=f"-{fn}", delta_color="inverse")
            col_c.metric("False Positives (False Alarms)", fp)

        with tab3:
            feat_df = pd.DataFrame({
                'Feature': m['feature_names'],
                'Importance': m['importances']
            }).sort_values('Importance', ascending=True).tail(10)

            fig_fi = go.Figure(go.Bar(
                x=feat_df['Importance'], y=feat_df['Feature'],
                orientation='h',
                marker=dict(
                    color=feat_df['Importance'],
                    colorscale=[[0, '#1a3a6a'], [0.5, '#0070c0'], [1, '#00c4ff']],
                    showscale=False
                )
            ))
            fig_fi.update_layout(
                title="Top 10 Feature Importances (Random Forest)",
                xaxis_title="Relative Importance",
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,26,45,0.8)',
                font_color='#8aabb8', title_font_color='#c8dff0', height=400,
                xaxis=dict(gridcolor='#1e3050'), yaxis=dict(gridcolor='#1e3050')
            )
            st.plotly_chart(fig_fi, use_container_width=True)
            st.markdown("""
            <div style='background:#0a1520; border:1px solid #1e3050; border-radius:8px; padding:16px; font-size:0.83rem; color:#8aabb8; line-height:1.7;'>
            🔑 <b style='color:#c8dff0;'>Power</b> (Speed × Torque) and <b style='color:#c8dff0;'>Temp_Diff</b> are engineered features that 
            capture physical strain and heat generation — key failure signatures.<br>
            🔑 <b style='color:#c8dff0;'>Tool Wear</b> is the strongest raw predictor, reflecting cumulative degradation.
            </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# PAGE: LIVE PREDICTION
# ════════════════════════════════════════════════════════════════════
elif page == "🔍 Live Prediction":
    if not st.session_state.model_trained:
        st.info("👈 Train the model first from the sidebar.")
    else:
        st.markdown("<div class='section-header'>🔍 Real-time Machine Health Prediction</div>", unsafe_allow_html=True)
        st.markdown("<div style='color:#8aabb8; font-size:0.85rem; margin-bottom:20px;'>Enter sensor readings below to get an instant failure risk assessment.</div>", unsafe_allow_html=True)

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                machine_type  = st.selectbox("Machine Type", ['L', 'M', 'H'],
                                             help="L=Light, M=Medium, H=Heavy")
                air_temp      = st.number_input("Air Temperature [K]", 295.0, 310.0, 300.0, step=0.1)
                proc_temp     = st.number_input("Process Temperature [K]", 305.0, 315.0, 310.0, step=0.1)

            with c2:
                rpm           = st.number_input("Rotational Speed [rpm]", 500, 3000, 1500, step=10)
                torque        = st.number_input("Torque [Nm]", 5.0, 80.0, 40.0, step=0.5)

            with c3:
                tool_wear     = st.number_input("Tool Wear [min]", 0, 250, 100, step=1)
                st.markdown("<br>", unsafe_allow_html=True)
                submitted = st.form_submit_button("⚡ Predict Failure Risk", use_container_width=True)

        if submitted:
            inputs = {
                'Type': machine_type,
                'Air temperature [K]': air_temp,
                'Process temperature [K]': proc_temp,
                'Rotational speed [rpm]': rpm,
                'Torque [Nm]': torque,
                'Tool wear [min]': tool_wear
            }
            pred, proba = predict_single(st.session_state.pipeline, st.session_state.metrics, inputs)

            # Log prediction
            st.session_state.predictions_log.append({
                **inputs, 'Failure Risk': f"{proba:.2%}", 'Prediction': 'FAILURE' if pred else 'SAFE'
            })

            c_res, c_gauge = st.columns([1, 1])
            with c_res:
                if pred == 0:
                    st.markdown(f"""
                    <div class="pred-safe">
                        ✅ MACHINE OPERATING NORMALLY<br>
                        <span style='font-size:0.85rem; color:#86efac;'>Failure Risk: {proba:.2%}</span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="pred-fail">
                        ⚠️ FAILURE RISK DETECTED — INSPECT NOW<br>
                        <span style='font-size:0.85rem; color:#fca5a5;'>Failure Risk: {proba:.2%}</span>
                    </div>""", unsafe_allow_html=True)

                temp_diff = proc_temp - air_temp
                power     = rpm * torque
                st.markdown(f"""
                <div style='background:#0a1520; border:1px solid #1e3050; border-radius:8px; padding:16px; margin-top:14px; font-size:0.83rem; color:#8aabb8;'>
                <b style='color:#c8dff0;'>Engineered Features:</b><br>
                • Temp_Diff = {temp_diff:.2f} K &nbsp;|&nbsp; Power = {power:,.0f} W
                </div>""", unsafe_allow_html=True)

            with c_gauge:
                gauge_color = '#f87171' if pred else '#4ade80'
                fig_g = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={'suffix': '%', 'font': {'color': gauge_color, 'size': 28}},
                    title={'text': "Failure Probability", 'font': {'color': '#8aabb8', 'size': 13}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': '#4a5568'},
                        'bar': {'color': gauge_color},
                        'steps': [
                            {'range': [0, 30],  'color': '#0a2818'},
                            {'range': [30, 60], 'color': '#2a1f0a'},
                            {'range': [60, 100],'color': '#2a0a0a'},
                        ],
                        'threshold': {
                            'line': {'color': '#fbbf24', 'width': 3},
                            'thickness': 0.75, 'value': 50
                        }
                    }
                ))
                fig_g.update_layout(
                    height=240, margin=dict(t=30, b=10, l=20, r=20),
                    paper_bgcolor='rgba(0,0,0,0)', font_color='#8aabb8'
                )
                st.plotly_chart(fig_g, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# PAGE: GEMINI AI CHAT
# ════════════════════════════════════════════════════════════════════
elif page == "🤖 Gemini AI Chat":
    st.markdown("<div class='section-header'>🤖 TataSense AI — Powered by Gemini</div>", unsafe_allow_html=True)

    if not gemini_key:
        st.warning("⚠️ Please enter your **Gemini API Key** in the sidebar to activate AI chat.")
        st.markdown("""
        <div style='background:#0a1520; border:1px solid #1e3050; border-radius:10px; padding:20px; font-size:0.85rem; color:#8aabb8; line-height:1.8;'>
        <b style='color:#c8dff0;'>What you can ask TataSense AI:</b><br>
        • "Why is my machine likely to fail?"<br>
        • "What does high tool wear mean for failure risk?"<br>
        • "Explain the ROC-AUC score to me"<br>
        • "What maintenance actions should I take when Power is high?"<br>
        • "How does the model handle class imbalance?"
        </div>""", unsafe_allow_html=True)
    else:
        # Build model context for Gemini
        m = st.session_state.metrics if st.session_state.model_trained else {}
        context = f"""
Model Status: {"Trained" if st.session_state.model_trained else "Not trained"}
ROC-AUC: {m.get('roc_auc', 'N/A')}
Failure Recall: {m.get('report', {}).get('1', {}).get('recall', 'N/A')}
Failure Precision: {m.get('report', {}).get('1', {}).get('precision', 'N/A')}
Failure F1: {m.get('report', {}).get('1', {}).get('f1-score', 'N/A')}
Dataset Failure Rate: {m.get('failure_rate', 'N/A')}%
Training samples: {m.get('n_train', 'N/A')} | Validation: {m.get('n_val', 'N/A')}
Recent predictions: {st.session_state.predictions_log[-3:] if st.session_state.predictions_log else 'None'}
"""

        # Suggested prompts
        st.markdown("<div style='color:#8aabb8; font-size:0.8rem; margin-bottom:10px;'>💡 Suggested questions:</div>", unsafe_allow_html=True)
        suggestions = [
            "Explain the model metrics",
            "What causes machine failures?",
            "How to reduce false alarms?",
            "What is Temp_Diff feature?"
        ]
        cols = st.columns(4)
        for col, sug in zip(cols, suggestions):
            with col:
                if st.button(sug, key=f"sug_{sug}"):
                    st.session_state.chat_history.append({"role": "user", "content": sug})
                    with st.spinner("TataSense AI thinking..."):
                        try:
                            reply = get_gemini_response(gemini_key, sug, context, st.session_state.chat_history[:-1])
                            st.session_state.chat_history.append({"role": "model", "content": reply})
                        except Exception as e:
                            st.session_state.chat_history.append({"role": "model", "content": f"❌ Error: {str(e)}"})
                    st.rerun()

        st.markdown("<hr style='border-color:#1e3050; margin:16px 0;'>", unsafe_allow_html=True)

        # Chat history display
        chat_container = st.container()
        with chat_container:
            if not st.session_state.chat_history:
                st.markdown("""
                <div style='text-align:center; padding:30px; color:#4a5568;'>
                    <div style='font-size:2rem;'>🤖</div>
                    <div style='margin-top:8px;'>Ask TataSense AI anything about the model or machine health</div>
                </div>""", unsafe_allow_html=True)
            else:
                for turn in st.session_state.chat_history:
                    if turn["role"] == "user":
                        st.markdown(f"""
                        <div class="user-label">You</div>
                        <div class="chat-bubble-user">{turn['content']}</div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="ai-label">⚙️ TataSense AI</div>
                        <div class="chat-bubble-ai">{turn['content']}</div>
                        """, unsafe_allow_html=True)

        # Input
        with st.form("chat_form", clear_on_submit=True):
            c1, c2 = st.columns([5, 1])
            with c1:
                user_input = st.text_input("", placeholder="Ask about machine health, model performance, or maintenance...",
                                           label_visibility="collapsed")
            with c2:
                send = st.form_submit_button("Send ➤", use_container_width=True)

        if send and user_input.strip():
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.spinner("TataSense AI is analyzing..."):
                try:
                    reply = get_gemini_response(gemini_key, user_input, context, st.session_state.chat_history[:-1])
                    st.session_state.chat_history.append({"role": "model", "content": reply})
                except Exception as e:
                    st.session_state.chat_history.append({"role": "model", "content": f"❌ Gemini error: {str(e)}"})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()


# ════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION LOG
# ════════════════════════════════════════════════════════════════════
elif page == "📋 Prediction Log":
    st.markdown("<div class='section-header'>📋 Prediction Session Log</div>", unsafe_allow_html=True)
    if not st.session_state.predictions_log:
        st.info("No predictions made yet. Go to **Live Prediction** to make predictions.")
    else:
        log_df = pd.DataFrame(st.session_state.predictions_log)
        st.markdown(f"<div style='color:#8aabb8; font-size:0.85rem; margin-bottom:12px;'>Total predictions this session: <b style='color:#00a2ff;'>{len(log_df)}</b></div>", unsafe_allow_html=True)
        st.dataframe(log_df, use_container_width=True, hide_index=True)

        fail_count = (log_df['Prediction'] == 'FAILURE').sum()
        safe_count = (log_df['Prediction'] == 'SAFE').sum()
        col1, col2 = st.columns(2)
        with col1:
            fig_log = go.Figure(go.Pie(
                labels=['Safe', 'Failure'],
                values=[safe_count, fail_count],
                hole=0.5,
                marker_colors=['#00a2ff', '#f87171']
            ))
            fig_log.update_layout(
                title="Prediction Breakdown",
                paper_bgcolor='rgba(0,0,0,0)', font_color='#8aabb8',
                title_font_color='#c8dff0', height=280
            )
            st.plotly_chart(fig_log, use_container_width=True)

        buf = io.StringIO()
        log_df.to_csv(buf, index=False)
        st.download_button("⬇️ Download Log as CSV", buf.getvalue(), "tatasense_prediction_log.csv", "text/csv")
