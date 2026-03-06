import streamlit as st
import cv2
import numpy as np
from PIL import Image
from utils import detect_anomalies
import json
import os
import time
import pandas as pd

# cache dataset load to avoid repeated IO
@st.cache_data
def load_asteroid_dataset(nrows=5000):
    path = "dataset.csv"
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, usecols=["full_name","class","diameter","albedo","H"], nrows=nrows)
            return df
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def show_profit_simulator(report):
    st.markdown("### 🛠️ Mission Profit Simulator")
    price = st.slider("Price per unit", 0.0, 1000.0, 100.0)
    cost = st.slider("Extraction cost", 0.0, 1000.0, 50.0)
    qty = report.get('image_metrics', {}).get('variance', 1)
    profit = price * qty - cost
    st.bar_chart(pd.DataFrame({'profit':[profit]}))
    st.metric("Estimated profit", f"${profit:,.2f}")


def show_dataset_insights():
    df = load_asteroid_dataset()
    if df.empty:
        st.warning("Dataset not available or failed to load.")
        return
    # layout columns for charts and tables
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Asteroid Class Distribution")
        st.bar_chart(df['class'].value_counts())

        st.subheader("Diameter distribution")
        bins = pd.cut(df['diameter'].dropna(), bins=5)
        dist = bins.value_counts()
        dist = dist[dist > 0]
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        dist.plot.pie(ax=ax, autopct='%1.1f%%')
        st.pyplot(fig)
    with col2:
        st.subheader("Top mining candidates (by diameter)")
        top5 = df.sort_values('diameter', ascending=False).head(5)
        st.table(top5[['full_name','class','diameter','albedo']])

        st.subheader("Top 5 mineral rich (high albedo)")
        richest = df.sort_values('albedo', ascending=False).head(5)
        st.table(richest[['full_name','class','diameter','albedo']])

st.set_page_config(page_title="Asteroid Mining Analyzer", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for animations
st.markdown("""
<style>
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    @keyframes slideIn {
        from {opacity: 0; transform: translateX(-20px);}
        to {opacity: 1; transform: translateX(0);}
    }
    @keyframes pulse {
        0%, 100% {box-shadow: 0 0 0 0 rgba(102, 126, 234, 0.7);}
        50% {box-shadow: 0 0 0 10px rgba(102, 126, 234, 0);}
    }
    .report-container {
        animation: fadeIn 0.8s ease-in;
    }
    .mineral-card {
        animation: slideIn 0.5s ease-in forwards;
    }
    .high-value {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 25px;
        border-radius: 15px;
        font-weight: bold;
        text-align: center;
        font-size: 1.3em;
        animation: pulse 2s ease-in-out infinite;
    }
    .low-value {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 1.2em;
    }
</style>
""", unsafe_allow_html=True)

# Initialize users DB
USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {"admin": "password123", "user": "streamlit"}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f)

USERS = load_users()

# Initialize session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None

def display_formatted_report(report):
    """Display analysis report with animations"""
    
    st.markdown("<div class='report-container'>", unsafe_allow_html=True)
    
    st.markdown("### 📊 Analysis Report")
    st.markdown("---")
    
    # Compulsory accuracy display at the top
    if 'model_accuracies' in report:
        st.markdown("**📊 Model Test Accuracies:**")
        accs = report['model_accuracies']
        cols = st.columns(len(accs))
        for i, (model, acc) in enumerate(accs.items()):
            with cols[i]:
                st.metric(label=f"{model.upper()} Accuracy", value=f"{acc*100:.2f}%")
    
    if 'classified_as_high_value' in report:
        is_high = report['classified_as_high_value']
        confidence = report.get('confidence', 0.5)
        
        if is_high:
            st.balloons()
            st.markdown(f"<div class='high-value'>✅ HIGH VALUE ASTEROID<br/>🎯 Confidence: {confidence*100:.1f}%</div>", unsafe_allow_html=True)
            with st.spinner("🚀 Running advanced analysis..."):
                time.sleep(0.3)
            st.success("🏆 PRIME MINING TARGET DETECTED - This asteroid is highly valuable!")
        else:
            st.markdown(f"<div class='low-value'>⚪ LOW VALUE ASTEROID<br/>Confidence: {confidence*100:.1f}%</div>", unsafe_allow_html=True)
    
    # Minerals
    if 'minerals' in report and report['minerals']:
        st.markdown("#### 🪨 **Mineral Composition**")
        mineral_cols = st.columns(min(len(report['minerals']), 3))
        for idx, mineral in enumerate(report['minerals']):
            with mineral_cols[idx % 3]:
                st.markdown(f"""<div class='mineral-card' style='background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%); padding: 12px; border-radius: 8px; color: white; margin-bottom: 10px; font-weight: bold;'>✓ {mineral}</div>""", unsafe_allow_html=True)
    
    # Anomalies
    if 'anomalies' in report and report['anomalies']:
        st.markdown("#### 🔍 **Surface Features Detected**")
        for anomaly in report['anomalies']:
            st.markdown(f"✓ {anomaly}")
    
    # Toxins
    if 'toxins' in report and report['toxins']:
        st.markdown("#### ⚠️ **Hazard Analysis**")
        for toxin in report['toxins']:
            if "No toxic" in toxin:
                st.success(f"✓ {toxin}")
            else:
                st.warning(f"⚠️ {toxin}")
    
    # ML Predictions
    if 'ml_predictions' in report and any(v is not None for v in report['ml_predictions'].values()):
        st.markdown("#### 🤖 **AI Model Consensus**")
        # display model accuracies if provided (compulsory)
        if 'model_accuracies' in report:
            st.markdown("**📊 Model Test Accuracies (Compulsory Display):**")
            accs = report['model_accuracies']
            for model, acc in accs.items():
                st.metric(label=f"{model.upper()} Accuracy", value=f"{acc*100:.2f}%")
        else:
            st.warning("⚠️ Model accuracies not available. Train models first.")
        col1, col2, col3 = st.columns(3)
        
        model_configs = [
            ('rf', '🌲 RandomForest', '#4CAF50'),
            ('xgb', '⚡ XGBoost', '#2196F3'),
            ('lgb', '💡 LightGBM', '#FF9800')
        ]
        
        cols = [col1, col2, col3]
        for idx, (model_name, label, color) in enumerate(model_configs):
            if model_name in report['ml_predictions']:
                pred = report['ml_predictions'][model_name]
                if pred is not None:
                    pred_text = "🔴 HIGH" if pred == 1 else "🔵 LOW"
                    with cols[idx]:
                        st.markdown(f"<div style='background: {color}; color: white; padding: 15px; border-radius: 10px; text-align: center; font-weight: bold;'>{label}<br/><h3>{pred_text}</h3></div>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("#### 💡 **Final Recommendation**")
    if report.get('classified_as_high_value'):
        st.markdown("""<div style='background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); color: white; padding: 20px; border-radius: 10px; text-align: center;'>
            <h3>🏆 MINING APPROVED</h3>
            <p><strong>This asteroid shows EXCELLENT resource potential.</strong> Initiate geological survey and immediate mining operation deployment.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); color: #333; padding: 20px; border-radius: 10px; text-align: center;'>
            <h3>📝 ANALYSIS COMPLETE</h3>
            <p><strong>Lower mining indicators detected.</strong> Consider alternative targets or deeper geological investigation.</p>
        </div>""", unsafe_allow_html=True)
    
    # Technical details
    with st.expander("📈 Technical Metrics (Advanced)"):
        if 'image_metrics' in report:
            metrics = report['image_metrics']
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Image Analysis:**")
                progress = min((metrics.get('edge_count', 0) / 100000), 1.0)
                st.progress(progress, "Edge Complexity")
                st.metric("Edge Count", f"{metrics.get('edge_count', 0):,}")
                st.metric("Bright Pixels (Metal)", f"{metrics.get('bright_pixels', 0):,}")
                st.metric("Dark Pixels (Carbon)", f"{metrics.get('dark_pixels', 0):,}")
                st.metric("Surface Variance", f"{metrics.get('variance', 0):.2f}")
            
            with col2:
                st.write("**Spectral Analysis:**")
                st.metric("🔴 Red Spectrum", f"{metrics.get('r_channel_mean', 0):.1f}")
                st.metric("🟢 Green Spectrum", f"{metrics.get('g_channel_mean', 0):.1f}")
                st.metric("🔵 Blue Spectrum", f"{metrics.get('b_channel_mean', 0):.1f}")
                st.metric("⚪ Mean Intensity", f"{metrics.get('img_mean', 0):.1f}")
    
    if 'warning' in report:
        st.info(f"ℹ️ {report['warning']}")
    
    st.markdown("</div>", unsafe_allow_html=True)
    # allow user to download JSON report
    try:
        report_json = json.dumps(report, indent=2)
        st.download_button("📥 Download Report", data=report_json, file_name="analysis_report.json", mime="application/json")
    except Exception:
        pass

    # ---------- additional analytics & simulator (on demand) ----------
    if st.button("📊 Show dataset analytics"):
        show_dataset_insights()
    if st.button("💰 Open profit simulator"):
        show_profit_simulator(report)

def auth_screen():
    """Display login/signup with animations"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("<h1 style='text-align: center; animation: fadeIn 1s ease-in;'>🚀 Asteroid Mining Analyzer</h1>", unsafe_allow_html=True)
        st.markdown("---")
        
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])
        
        with tab1:
            st.markdown("<h3 style='text-align: center'>Welcome Back</h3>", unsafe_allow_html=True)
            login_username = st.text_input("Username", key="login_user", placeholder="Enter username")
            login_password = st.text_input("Password", type="password", key="login_pass", placeholder="Enter password")
            
            if st.button("🚀 Login", use_container_width=True, key="login_btn"):
                if login_username in USERS and USERS[login_username] == login_password:
                    st.session_state.logged_in = True
                    st.session_state.username = login_username
                    with st.spinner("Authenticating..."):
                        time.sleep(0.8)
                    st.success(f"✅ Welcome, {login_username}!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")
        
        with tab2:
            st.markdown("<h3 style='text-align: center'>Create Account</h3>", unsafe_allow_html=True)
            signup_username = st.text_input("Choose Username", key="signup_user", placeholder="New username")
            signup_password = st.text_input("Password (6+ chars)", type="password", key="signup_pass", placeholder="Choose password")
            signup_confirm = st.text_input("Confirm Password", type="password", key="signup_confirm", placeholder="Re-enter password")
            
            if st.button("✍️ Create Account", use_container_width=True, key="signup_btn"):
                if not signup_username or not signup_password:
                    st.error("❌ All fields required")
                elif len(signup_password) < 6:
                    st.error("❌ Password must be 6+ characters")
                elif signup_password != signup_confirm:
                    st.error("❌ Passwords don't match")
                elif signup_username in USERS:
                    st.error("❌ Username exists")
                else:
                    USERS[signup_username] = signup_password
                    save_users(USERS)
                    st.balloons()
                    st.success("✅ Account created! Please log in.")
    st.stop()

# Auth check
if not st.session_state.logged_in:
    auth_screen()

# Main app
st.title("🪐 Asteroid Mining Potential Analyzer")
st.write(f"👤 Logged in as: **{st.session_state.username}**")

# Sidebar
with st.sidebar:
    st.markdown("---")
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.rerun()

menu = st.sidebar.selectbox("🗺️ Navigation", ["📊 Home", "📤 Upload Image", "📹 Live Camera", "📁 Batch Predict"])

if menu == "📊 Home":
    st.markdown("""
    <div style='text-align: center; animation: fadeIn 1s ease-in;'>
        <h2>🎯 Welcome to Asteroid Mining Analysis</h2>
        <p>Advanced AI-powered system for asteroid resource evaluation</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**📤 Upload Mode**\n\nAnalyze static asteroid images with detailed spectral data")
    with col2:
        st.info("**📹 Live Mode**\n\nReal-time detection using your camera feed")
    with col3:
        st.info("**🤖 AI Powered**\n\n3 ML models (RF, XGBoost, LightGBM)")
    
    st.markdown("---")
    st.markdown("### 📦 Dataset Resources")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("dataset.csv", "958K rows")
    with col2:
        st.metric("MPCORB.DAT", "100K+ objects")
    with col3:
        st.metric("hermesref9/", "4 spectra files")

elif menu == "📤 Upload Image":
    st.header("📤 Upload Asteroid Image")
    uploaded_file = st.file_uploader("Choose image (jpg/png)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📸 Input")
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_column_width=True)
        
        with col2:
            with st.spinner("🔬 Analyzing..."):
                time.sleep(0.5)
                img_array = np.array(image)
                report = detect_anomalies(img_array)
            display_formatted_report(report)

elif menu == "📹 Live Camera":
    st.header("📹 Real-Time Detection")
    cam_image = st.camera_input("📷 Capture frame")
    
    if cam_image:
        try:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📸 Frame Captured")
                image = Image.open(cam_image).convert("RGB")
                st.image(image, use_column_width=True)
            
            with col2:
                with st.spinner("🔬 Real-time analysis..."):
                    time.sleep(0.5)
                    img_array = np.array(image)
                    report = detect_anomalies(img_array)
                display_formatted_report(report)
        except Exception as e:
            st.error(f"❌ Error: {e}")

elif menu == "📁 Batch Predict":
    st.header("📁 Batch Dataset Prediction")
    st.markdown("Upload a CSV containing pre-computed feature columns (same names as the image metrics). The app will run the trained model(s) on each row.")
    
    # Show model accuracies if available
    stats_path = os.path.join(os.getcwd(), 'model_stats.json')
    if os.path.exists(stats_path):
        try:
            with open(stats_path, 'r') as sf:
                stats = json.load(sf)
            st.markdown("**📊 Model Test Accuracies:**")
            for model, acc in stats.items():
                st.metric(label=f"{model.upper()} Accuracy", value=f"{acc*100:.2f}%")
        except Exception:
            pass
    
    data_file = st.file_uploader("Choose CSV file", type=["csv"])
    if data_file:
        try:
            import pandas as pd
            df = pd.read_csv(data_file)
            st.write("Dataset preview:")
            st.dataframe(df.head())
            required = ['edge_count','bright_pixels','dark_pixels','variance','contour_count','hist_mean','hist_std',
                        'r_channel_mean','g_channel_mean','b_channel_mean','morph_diff','img_mean','img_std']
            missing = [c for c in required if c not in df.columns]
            if missing:
                st.error(f"Missing required feature columns: {', '.join(missing)}")
            else:
                if st.button("🔮 Predict values", use_container_width=True):
                    with st.spinner("Running predictions..."):
                        from utils import predict_dataset
                        result = predict_dataset(df[required])
                    st.success("Predictions complete")
                    st.dataframe(result)
                    csv = result.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download results as CSV", data=csv, file_name="predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error reading file: {e}")

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>🛰️ v1.0 | AI-Powered Asteroid Mining Analysis</p>", unsafe_allow_html=True)
