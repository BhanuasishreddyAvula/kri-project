import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
import hashlib
import secrets
import time
import warnings
import base64
import json
import os
from prophet import Prophet
import google.generativeai as genai
import smtplib
from email.mime.text import MIMEText

# --- INITIAL SETUP ---
st.set_page_config(
    page_title="KRI Risk Analysis Application",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="auto"
)

warnings.filterwarnings('ignore')
pio.templates.default = "plotly_white"

# --- API KEY SETUP ---
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
except KeyError:
    st.error("Gemini API key not found. Please add it to your secrets.toml file.", icon="🚨")


# --- FILE PATHS ---
USERS_FILE = 'users.json'
KRI_DATA_FILE = 'kri_data.parquet'
THRESHOLDS_FILE = 'thresholds.json'

# --- DATA AND USER MANAGEMENT ---
def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            try: return json.load(f)
            except json.JSONDecodeError: return {}
    return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=4)

def load_kri_data():
    if os.path.exists(KRI_DATA_FILE):
        df = pd.read_parquet(KRI_DATA_FILE)
        # Force a proper datetime conversion
        df['Submission Date'] = pd.to_datetime(df['Submission Date'], errors='coerce')
        return df
    return pd.DataFrame()

def load_thresholds():
    if os.path.exists(THRESHOLDS_FILE):
        with open(THRESHOLDS_FILE, 'r') as f:
            try: return json.load(f)
            except json.JSONDecodeError: return {}
    return {}

def save_thresholds(thresholds):
    with open(THRESHOLDS_FILE, 'w') as f:
        json.dump(thresholds, f, indent=4)

# --- STYLING (UNCHANGED) ---
def load_css():
    st.markdown("""<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">""", unsafe_allow_html=True)
    st.markdown(f"""<style>
        html, body, .stApp {{ font-family: 'Inter', sans-serif; background-color: #0c101d; }}
        .stApp {{ background: linear-gradient(-45deg, #0c101d, #141c32, #0c101d, #2a3a5f); background-size: 400% 400%; animation: gradientAnimation 15s ease infinite; color: #E5E7EB; }}
        @keyframes gradientAnimation {{ 0% {{ background-position: 0% 50%; }} 50% {{ background-position: 100% 50%; }} 100% {{ background-position: 0% 50%; }} }}
        [data-testid="stHeader"], footer, [data-testid="stSidebar"] {{ display: none !important; visibility: hidden !important; }}
        .main-title {{ font-size: 3rem; color: #FFFFFF; font-weight: 700; text-align: center; margin-bottom: 2rem; text-shadow: 0px 4px 15px rgba(0, 0, 0, 0.4); animation: fadeInUp 0.8s ease-out forwards; }}
        div[data-testid="stForm"] {{ background: rgba(17, 24, 39, 0.85); backdrop-filter: blur(20px); border-radius: 25px; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37); padding: 2.5rem 3rem; max-width: 480px; margin: 0 auto; transition: box-shadow 0.3s ease-in-out; }}
        div[data-testid="stForm"]:hover {{ box-shadow: 0 8px 40px 0 rgba(99, 102, 241, 0.2); }}
        div[data-testid="stForm"] > div {{ opacity: 0; animation: fadeInUp 0.8s ease-out forwards; }}
        div[data-testid="stForm"] > div:nth-of-type(1) {{ animation-delay: 0.4s; }}
        div[data-testid="stForm"] > div:nth-of-type(2) {{ animation-delay: 0.6s; }}
        div[data-testid="stForm"] > div:nth-of-type(3) {{ animation-delay: 0.8s; }}
        div[data-testid="stForm"] > div:nth-of-type(4) {{ animation-delay: 1.0s; }}
        label, h1, small {{ color: #E5E7EB !important; }}
        div[data-testid="stForm"] h1 {{ text-align: center; }}
        div[data-testid="stTextInput"] input, div[data-testid="stSelectbox"] > div > div {{ background-color: rgba(255, 255, 255, 0.05) !important; border: 1px solid rgba(255, 255, 255, 0.2) !important; border-radius: 25px !important; color: #FFFFFF !important; transition: border-color 0.3s, box-shadow 0.3s; }}
        div[data-testid="stTextInput"] input:focus {{ border-color: #6366F1 !important; box-shadow: 0 0 0 2px #6366F1 !important; outline: none !important; }}
        div[data-testid="stFormSubmitButton"] > button {{ border-radius: 25px !important; font-weight: 700; padding: 0.75rem 0; width: 30% !important; margin: 0 auto; display: block; cursor: pointer; color: #FFFFFF; border: none; background: linear-gradient(90deg, #4F46E5 0%, #818CF8 100%); background-size: 200% auto; transition: all 0.4s ease-in-out !important; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2); }}
        div[data-testid="stFormSubmitButton"] > button:hover {{ background-position: right center; box-shadow: 0 7px 20px rgba(79, 70, 229, 0.4); transform: translateY(-3px); }}
        .stButton > button[type="secondary"] {{ border-radius: 25px !important; font-weight: 600; background-color: transparent; color: #C7D2FE; border: 1px solid #4F46E5; transition: all 0.3s ease-in-out; }}
        .stButton > button[type="secondary"]:hover {{ background-color: #4F46E5; color: #FFFFFF; transform: translateY(-3px); box-shadow: 0 7px 14px rgba(79, 70, 229, 0.2); }}
        @keyframes fadeInUp {{ from {{ opacity: 0; transform: translateY(20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
        .navbar-container > div[data-testid="stHorizontalBlock"] {{ background-color: rgba(17, 24, 39, 0.8); backdrop-filter: blur(15px); border-bottom: 1px solid rgba(255, 255, 255, 0.1); padding: 0.5rem 2rem; position: sticky; top: 0; z-index: 999; }}
        .navbar-container .stButton button {{ background-color: transparent; color: #D1D5DB; border: none; border-radius: 8px !important; font-weight: 600; padding: 0.5rem 1rem; }}
        .navbar-container .stButton button:hover {{ background-color: rgba(255, 255, 255, 0.1); color: #FFFFFF; }}
        .navbar-container div[data-testid="stHorizontalBlock"] > div:last-child .stButton button {{ background-color: #4B5563; }}
        .navbar-container div[data-testid="stHorizontalBlock"] > div:last-child .stButton button:hover {{ background-color: #EF4444; }}
        .dashboard-content {{ padding: 2rem; }}
        div[data-testid="stMetric"] {{ background-color: #1F2937; border-radius: 12px; padding: 20px; border: 1px solid rgba(255, 255, 255, 0.1); transition: all 0.3s ease-in-out; }}
        div[data-testid="stMetric"]:hover {{ transform: translateY(-5px); box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2); }}
        div[data-testid="stMetric"] label {{ color: #9CA3AF !important; }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{ color: #FFFFFF !important; font-size: 2.25rem; }}
    </style>""", unsafe_allow_html=True)

# --- AUTH & SESSION MANAGEMENT (UNCHANGED) ---
def hash_password(password, salt): return hashlib.sha256((salt + password).encode()).hexdigest()
def generate_salt(): return secrets.token_hex(16)
def initialize_session_state():
    defaults = {
        'authenticated': False, 'current_user': '', 'user_role': 'viewer',
        'page': 'Login', 'users': load_users(), 'kri_data': load_kri_data(),
        'token_generated': False, 'dashboard_page': 'Home', 'thresholds': load_thresholds()
    }
    for key, value in defaults.items():
        if key not in st.session_state: st.session_state[key] = value
def set_page(page):
    st.session_state.page = page
    if page != "Forgot": st.session_state.token_generated = False 
def set_dashboard_page(page):
    st.session_state.dashboard_page = page
    st.rerun()
def handle_logout():
    st.session_state.authenticated = False; st.session_state.current_user = ""
    st.session_state.user_role = ""; st.session_state.dashboard_page = 'Home'
def handle_login(username, password):
    users = st.session_state.users
    if username in users:
        user_data = users[username]
        if isinstance(user_data, dict) and 'password_data' in user_data:
            salt, hashed_pw = user_data['password_data']
            if hash_password(password, salt) == hashed_pw:
                st.session_state.authenticated = True; st.session_state.current_user = username
                st.session_state.user_role = user_data.get('role', 'viewer'); st.rerun() 
            else: st.error("Incorrect password.")
        else: st.error("User account format is outdated.")
    else: st.error("User not found.")
def handle_register(username, email, password, confirm, role):
    if not all([username, email, password, confirm, role]):
        st.warning("Please fill in all fields."); return
    if password != confirm:
        st.error("Passwords do not match."); return
    if len(password) < 8:
        st.error("Password must be at least 8 characters."); return
    if username in st.session_state.users:
        st.error("Username (email) already exists."); return
    
    # Corrected lines: Generate salt first, then hash the password
    salt = generate_salt()
    hashed_pw = hash_password(password, salt)
    
    st.session_state.users[username] = {
        'email': email, 'role': role, 'password_data': [salt, hashed_pw]
    }
    save_users(st.session_state.users)
    st.success("Registration successful! Please log in."); set_page("Login"); time.sleep(1); st.rerun()
def handle_forgot_password(email):
    users = st.session_state.users
    if email in users:
        token = secrets.token_urlsafe(20)
        users[email]['reset_token'] = token; users[email]['reset_token_expiry'] = time.time() + 3600
        save_users(users); st.success("Password reset token generated!")
        st.info(f"Your password reset token is: **{token}**")
        st.warning("Copy this token now. You will need it on the next page.")
        st.session_state.token_generated = True; return True
    else: st.error("No account found with that email address."); return False
def handle_password_reset(email, token, new_password, confirm_password):
    if not all([email, token, new_password, confirm_password]): st.warning("Please fill in all fields."); return
    users = st.session_state.users
    if email not in users: st.error("Invalid email address."); return
    user_data = users[email]
    if 'reset_token' not in user_data or user_data['reset_token'] != token: st.error("Invalid or incorrect reset token."); return
    if time.time() > user_data.get('reset_token_expiry', 0): st.error("Reset token has expired. Please request a new one."); return
    if new_password != confirm_password: st.error("New passwords do not match."); return
    if len(new_password) < 8: st.error("New password must be at least 8 characters."); return
    new_salt, new_hashed_pw = generate_salt(), hash_password(new_password, new_salt)
    users[email]['password_data'] = [new_salt, new_hashed_pw]
    del users[email]['reset_token']; del users[email]['reset_token_expiry']
    save_users(users); st.success("Your password has been reset successfully! You can now log in.")
    set_page("Login"); time.sleep(2); st.rerun()

# --- FUTURISTIC FEATURE HELPERS ---
@st.cache_data
def generate_insights(df):
    """Generates automated insights from the KRI data."""
    insights = []
    highest_risk = df.sort_values(by="Current Value", ascending=False).iloc[0]
    insights.append(f"The KRI with the highest current value is **'{highest_risk['KRI Name']}'** in the **{highest_risk['Department']}** department ({highest_risk['Current Value']}).")
    high_risk_df = df[df['Risk Severity (AI)'] == 'High']
    if not high_risk_df.empty:
        dept_risk_counts = high_risk_df['Department'].value_counts()
        most_at_risk_dept = dept_risk_counts.index[0]
        insights.append(f"The **{most_at_risk_dept}** department currently has the most high-risk KRIs.")
    latest_update_kri = df.sort_values(by="Submission Date", ascending=False).iloc[0]
    insights.append(f"The most recently submitted KRI is **'{latest_update_kri['KRI Name']}'** on {latest_update_kri['Submission Date'].strftime('%Y-%m-%d')}.")
    return insights

@st.cache_data
def get_forecast(df, kri_name, periods=30):
    """Generates a forecast for a specific KRI using Prophet."""
    kri_df = df[df['KRI Name'] == kri_name][['Submission Date', 'Current Value']].rename(columns={'Submission Date': 'ds', 'Current Value': 'y'})
    if len(kri_df) < 2: return None
    model = Prophet()
    model.fit(kri_df)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return model, forecast

@st.cache_data
def ask_ai_analyst(_df_head, question):
    """Uses Gemini to answer questions about the data."""
    # Updated to use the latest model for enhanced performance
    model = genai.GenerativeModel('gemini-1.5-pro-latest')
    prompt = f"You are a helpful risk analyst. Analyze the following data and answer the user's question. Be concise. Data (first 5 rows):\n{_df_head.to_string()}\n\nQuestion: {question}"
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred with the Gemini AI Analyst: {e}"

def send_kri_report_email(recipient_email, subject, body):
    try:
        sender_email = st.secrets["email"]["SENDER_EMAIL"]
        sender_password = st.secrets["email"]["SENDER_PASSWORD"]
        smtp_server = "smtp.gmail.com"
        smtp_port = 587
        
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = recipient_email

        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
        return True, "Email sent successfully!"
    except Exception as e:
        return False, f"Failed to send email: {e}"

# --- UI RENDERING (LOGIN PAGES) ---
def render_login_page():
    with st.form("login_form"):
        st.title("Login"); username = st.text_input("Email", placeholder="your.email@example.com", label_visibility="collapsed")
        password = st.text_input("Password", type="password", placeholder="Password", label_visibility="collapsed")
        submitted = st.form_submit_button("Login")
    if submitted: handle_login(username, password)
    st.write(""); _, col1, col2, _ = st.columns([2.2, 1.5, 1.5, 2.2])
    with col1: st.button("Don't have an account? Register", on_click=set_page, args=['Register'], use_container_width=True, type="secondary")
    with col2: st.button("Forgot password?", on_click=set_page, args=['Forgot'], use_container_width=True, type="secondary")

def render_register_page():
    with st.form("register_form"):
        st.title("Create Account"); email = st.text_input("Email", placeholder="your.email@example.com", label_visibility="collapsed")
        password = st.text_input("Password", type="password", placeholder="Create a strong password", label_visibility="collapsed")
        confirm = st.text_input("Confirm Password", type="password", placeholder="Confirm your password", label_visibility="collapsed")
        role = st.selectbox("Role", ["viewer", "editor", "admin"], label_visibility="collapsed")
        submitted = st.form_submit_button("Create Account")
    if submitted: handle_register(email, email, password, confirm, role)
    st.write(""); _, col, _ = st.columns([2.7, 1.5, 2.7])
    with col: st.button("Back to Login", on_click=set_page, args=['Login'], use_container_width=True, type="secondary")

def render_forgot_password_page():
    with st.form("forgot_password_form"):
        st.title("Forgot Password"); st.write("Enter your email to receive a password reset token.")
        email = st.text_input("Email", placeholder="Enter your registered email", label_visibility="collapsed")
        submitted = st.form_submit_button("Get Reset Token")
    if submitted:
        if handle_forgot_password(email): pass
    st.write("")
    if st.session_state.token_generated:
        _, nav_col, _ = st.columns([2.7, 1.5, 2.7]);
        with nav_col: st.button("Go to Reset Page", on_click=set_page, args=['Reset Password'], use_container_width=True, type="secondary")
    else:
        _, col, _ = st.columns([2.7, 1.5, 2.7]);
        with col: st.button("Back to Login", on_click=set_page, args=['Login'], use_container_width=True, type="secondary")

def render_reset_password_page():
    with st.form("reset_password_form"):
        st.title("Reset Password"); email = st.text_input("Email", placeholder="Enter your email", label_visibility="collapsed")
        token = st.text_input("Reset Token", placeholder="Paste the token you received", label_visibility="collapsed")
        new_password = st.text_input("New Password", type="password", placeholder="Create a new password", label_visibility="collapsed")
        confirm_password = st.text_input("Confirm New Password", type="password", placeholder="Confirm your new password", label_visibility="collapsed")
        submitted = st.form_submit_button("Reset Password")
    if submitted: handle_password_reset(email, token, new_password, confirm_password)
    st.write(""); _, col, _ = st.columns([2.7, 1.5, 2.7])
    with col: st.button("Back to Login", on_click=set_page, args=['Login'], use_container_width=True, type="secondary")

# --- UI RENDERING (DASHBOARD PAGES) ---
def render_dashboard_home():
    st.title("Dashboard Home"); st.markdown("Monitor your Key Risk Indicators at a glance.")
    df = st.session_state.kri_data;
    if df.empty:
        st.warning("No KRI data found. Please upload a file to the 'Upload' page to get started.")
        return
    st.subheader("💡 AI-Generated Insights")
    with st.spinner("Analyzing data..."):
        insights = generate_insights(df)
        for insight in insights:
            st.info(insight)
    st.divider()
    total_kris, high_risk_count, pending_updates = len(df), df[df['Risk Severity (AI)'] == 'High'].shape[0], df[df['Recent Email Update Status (Rollup)'] == 'Not Updated'].shape[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Total KRIs Monitored", f"{total_kris}")
    col2.metric("High-Risk KRIs", f"{high_risk_count}", delta=f"{high_risk_count}", delta_color="inverse")
    col3.metric("Pending Updates", f"{pending_updates}")

def render_data_grid_page():
    st.title("KRI Data Grid"); st.markdown("View, edit, and manage your KRI data directly.")
    df = st.session_state.kri_data;
    if df.empty: st.warning("No KRI data found."); return
    is_viewer = st.session_state.user_role == 'viewer'
    if is_viewer: st.info("You are in view-only mode.")
    edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True, height=500, disabled=is_viewer, key="kri_data_editor")
    _, save_col, _ = st.columns([4, 1, 4])
    with save_col:
        if st.button("Save Changes", disabled=is_viewer, type="primary", use_container_width=True):
            try:
                edited_df.to_parquet(KRI_DATA_FILE, index=False)
                st.session_state.kri_data = edited_df
                st.success("Data saved successfully!"); time.sleep(1); st.rerun()
            except Exception as e: st.error(f"Failed to save data: {e}")

def render_visual_analysis_page():
    st.title("Visual Analysis"); st.markdown("Analyze KRI trends and distributions through interactive charts.")
    df = st.session_state.kri_data;
    if df.empty: st.warning("No KRI data found."); return
    c1, c2 = st.columns(2)
    with c1:
        risk_counts = df['Risk Severity (AI)'].value_counts().reset_index()
        fig_pie = px.pie(risk_counts, names='Risk Severity (AI)', values='count', title='KRI Distribution by Risk Severity', color='Risk Severity (AI)', color_discrete_map={'High':'#EF5350', 'Medium':'#FFA726', 'Low':'#66BB6A'})
        st.plotly_chart(fig_pie, use_container_width=True)
    with c2:
        dept_risk = df.groupby('Department')['Risk Severity (AI)'].value_counts().unstack().fillna(0)
        fig_bar = px.bar(dept_risk, barmode='stack', title='Risk Severity by Department', color_discrete_map={'High':'#EF5350', 'Medium':'#FFA726', 'Low':'#66BB6A'})
        st.plotly_chart(fig_bar, use_container_width=True)
        
def render_forecasting_page():
    st.title("🔮 KRI Predictive Forecasting"); st.markdown("Select a KRI to forecast its future values and anticipate risks.")
    df = st.session_state.kri_data;
    if df.empty: st.warning("No KRI data found."); return
    kri_to_forecast = st.selectbox("Select KRI for Forecasting", df['KRI Name'].unique())
    periods = st.slider("Select forecast period (days):", 30, 365, 90)
    if st.button("Generate Forecast", type="primary"):
        with st.spinner(f"Generating {periods}-day forecast for {kri_to_forecast}..."):
            model, forecast = get_forecast(df, kri_to_forecast, periods)
            if forecast is not None:
                fig = model.plot(forecast)
                ax = fig.gca(); ax.set_title(f"Forecast for {kri_to_forecast}", size=20)
                ax.set_xlabel("Date", size=15); ax.set_ylabel("Value", size=15)
                st.pyplot(fig)
            else: st.error("Not enough data to generate a forecast for this KRI.")

def render_ai_chat_page():
    st.title("💬 AI Analyst Chatbot"); st.markdown("Ask questions about your KRI data in plain English.")
    df = st.session_state.kri_data;
    if df.empty: st.warning("No KRI data found."); return
    if "messages" not in st.session_state: st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]): st.markdown(message["content"])
    if prompt := st.chat_input("What would you like to know?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("AI Analyst is thinking..."):
                response = ask_ai_analyst(df.head(), prompt)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.markdown(response)

def render_heatmap_page():
    st.title("Risk Heatmap"); st.markdown("Visualize risk severity across different business units.")
    df = st.session_state.kri_data;
    if df.empty: st.warning("No KRI data found."); return
    risk_map = df.pivot_table(index='Department', columns='Risk Severity (AI)', aggfunc='size', fill_value=0)
    fig = go.Figure(data=go.Heatmap(z=risk_map.values, x=risk_map.columns, y=risk_map.index, colorscale='Reds'))
    fig.update_layout(title='KRI Count by Department and Risk Severity')
    st.plotly_chart(fig, use_container_width=True)

def render_settings_page():
    st.title("Settings & Configuration"); st.markdown("Define thresholds for KRI alerts.")
    if st.session_state.user_role != 'admin':
        st.warning("You do not have permission to access this page."); return
    thresholds = st.session_state.thresholds.copy()
    kri_names = st.session_state.kri_data['KRI Name'].unique()
    with st.form("threshold_form"):
        for kri in kri_names:
            st.subheader(kri)
            if kri not in thresholds: thresholds[kri] = {'low': 0.0, 'high': 100.0}
            c1, c2 = st.columns(2)
            thresholds[kri]['low'] = c1.number_input("Low Threshold", value=float(thresholds[kri]['low']), key=f"{kri}_low")
            thresholds[kri]['high'] = c2.number_input("High Threshold", value=float(thresholds[kri]['high']), key=f"{kri}_high")
        if st.form_submit_button("Save Thresholds"):
            st.session_state.thresholds = thresholds; save_thresholds(thresholds)
            st.success("Thresholds saved successfully!")

def render_file_uploader_page():
    st.title("📂 Upload KRI Data")
    st.markdown("Upload a new KRI data file to update the application's data source.")
    
    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'parquet'])
    
    if uploaded_file is not None:
        try:
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            
            if file_extension == '.csv':
                new_df = pd.read_csv(uploaded_file)
            elif file_extension == '.xlsx':
                new_df = pd.read_excel(uploaded_file)
            elif file_extension == '.parquet':
                new_df = pd.read_parquet(uploaded_file)
            else:
                st.error("Unsupported file type. Please upload a CSV, XLSX, or Parquet file.")
                return

            if 'Submission Date' in new_df.columns:
                new_df['Submission Date'] = pd.to_datetime(new_df['Submission Date'], errors='coerce')
            
            st.success("File uploaded and processed successfully! Previewing first 5 rows.")
            st.dataframe(new_df.head())

            if st.button("Save and Replace Current Data", type="primary"):
                # Save the new DataFrame to the parquet file
                new_df.to_parquet(KRI_DATA_FILE, index=False)
                # Update the session state and rerun to reflect new data
                st.session_state.kri_data = new_df
                st.success("Data successfully replaced! The dashboard will now use this new data.")
                time.sleep(2)
                st.rerun()

        except Exception as e:
            st.error(f"Error processing the file: {e}")
            st.info("Please ensure the uploaded file has the correct format and data for analysis.")
            
def render_send_email_page():
    st.title("📧 Send KRI Report")
    st.markdown("Send a summary report of your KRI data to a recipient via email.")
    
    if st.session_state.user_role != 'admin':
        st.warning("You must be an admin to send reports via email.")
        return
        
    # Get insights to send in the email
    df = st.session_state.kri_data
    if df.empty:
        st.warning("No KRI data found to generate a report.")
        return

    insights = generate_insights(df)
    email_body = "Here is a summary of the latest Key Risk Indicators:\n\n"
    for insight in insights:
        # Strip markdown for plain text email
        email_body += f"- {insight.replace('**', '')}\n"

    # Email form
    with st.form("email_form"):
        st.subheader("Report Details")
        recipient_email = st.text_input("Recipient Email", placeholder="recipient@example.com")
        email_subject = st.text_input("Email Subject", value="KRI Risk Report - AI Analyst Summary")
        email_content = st.text_area("Email Body", value=email_body, height=200)

        submitted = st.form_submit_button("Send Email")

    if submitted:
        if not recipient_email:
            st.error("Please enter a recipient email address.")
        else:
            with st.spinner("Sending email..."):
                success, message = send_kri_report_email(recipient_email, email_subject, email_content)
                if success:
                    st.success(message)
                else:
                    st.error(message)

# --- MAIN DASHBOARD WITH NAVIGATION ---
def render_main_dashboard():
    st.markdown('<div class="navbar-container">', unsafe_allow_html=True)
    nav_options = ["Home", "Data Grid", "Visual Analysis", "Forecasting", "Heatmap", "AI Chat", "Upload", "Send Email"]
    if st.session_state.user_role == 'admin': nav_options.append("Settings")
    num_nav_items = len(nav_options)
    nav_cols = st.columns(num_nav_items + 2)
    for i, option in enumerate(nav_options):
        with nav_cols[i]:
            if st.button(option, use_container_width=True): set_dashboard_page(option)
    with nav_cols[-1]:
        st.button(f"Logout ({st.session_state.current_user.split('@')[0]})", on_click=handle_logout, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    active_page = st.session_state.dashboard_page
    if active_page in nav_options:
        active_page_index = nav_options.index(active_page) + 1
        st.markdown(f"""<style>.navbar-container div[data-testid="stHorizontalBlock"] > div:nth-child({active_page_index}) .stButton button {{background-color: #4F46E5 !important; color: #FFFFFF !important;}}</style>""", unsafe_allow_html=True)
    st.markdown('<div class="dashboard-content">', unsafe_allow_html=True)
    page_map = {
        "Home": render_dashboard_home, "Data Grid": render_data_grid_page, "Visual Analysis": render_visual_analysis_page,
        "Forecasting": render_forecasting_page, "Heatmap": render_heatmap_page, "AI Chat": render_ai_chat_page, "Settings": render_settings_page, "Upload": render_file_uploader_page, "Send Email": render_send_email_page
    }
    if active_page in page_map: page_map[active_page]()
    st.markdown('</div>', unsafe_allow_html=True)

# --- MAIN APP LOGIC ---
def main():
    initialize_session_state()
    load_css()
    if not st.session_state.authenticated:
        st.markdown('<h2 class="main-title">KRI Risk Analysis Application</h2>', unsafe_allow_html=True)
        page = st.session_state.page
        if page == "Login": render_login_page()
        elif page == "Register": render_register_page()
        elif page == "Forgot": render_forgot_password_page()
        elif page == "Reset Password": render_reset_password_page()
        else: render_login_page()
    else: render_main_dashboard()

if __name__ == "__main__":
    main()