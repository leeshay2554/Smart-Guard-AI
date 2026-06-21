import streamlit as st
import joblib
import re
import pandas as pd
import datetime

# ------------------ LOAD MODEL ------------------
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ------------------ CUSTOM DATA ------------------
urdu_words = [
    "bewaqoof", "pagal", "jahil", "bakwas", "ullu", "kutta",
    "harami", "kanjar", "gadha", "kamina", "loser",
    "bakwas band karo", "shut up", "faltu", "faltu insan"
]

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="SmartGuard AI",
    page_icon="🛡",
    layout="wide"
)

# ------------------ SIDEBAR ------------------
st.sidebar.title("🛡 SmartGuard AI")
st.sidebar.markdown("AI-Based Content Moderation System")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Features")
st.sidebar.write("✔ Hate Speech Detection")
st.sidebar.write("✔ Offensive Language Filter")
st.sidebar.write("✔ Urdu Slang Detection")
st.sidebar.write("✔ Risk Analysis Dashboard")

st.sidebar.markdown("---")

if "history" not in st.session_state:
    st.session_state.history = []

# ------------------ FUNCTIONS ------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

def check_urdu(text):
    text = text.lower()
    return any(word in text for word in urdu_words)

def predict(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]

def get_proba(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    if hasattr(model, "predict_proba"):
        return model.predict_proba(vec).max()
    return None

def highlight_words(text):
    words = text.split()
    highlighted = []
    for w in words:
        if any(bad in w.lower() for bad in urdu_words):
            highlighted.append(f"**:red[{w}]**")
        else:
            highlighted.append(w)
    return " ".join(highlighted)

# ------------------ HEADER ------------------
st.markdown(
    "<h1 style='text-align:center; color:#4CAF50;'>🛡 SmartGuard AI Dashboard</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:gray;'>Real-Time Social Media Content Moderation System</p>",
    unsafe_allow_html=True
)

st.write("---")

# ------------------ INPUT ------------------
col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_area("✍ Enter your comment:", height=150)

with col2:
    st.markdown("### ⚡ Quick Info")
    st.info("System analyzes hate, offensive & slang content in real-time.")
    st.warning("Supports Urdu + English mixed text")

# ------------------ BUTTON ------------------
if st.button("🔍 Analyze Content"):

    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:

        category = predict(user_input)
        urdu_flag = check_urdu(user_input)
        confidence = get_proba(user_input)

        # ------------------ LOGIC ------------------
        if category == "Hate Speech" or urdu_flag:
            risk = "🔴 HIGH RISK"
            color = "red"
            recommendation = "🚨 Flag for Immediate Review"

        elif category == "Offensive Language":
            risk = "🟠 MEDIUM RISK"
            color = "orange"
            recommendation = "⚠ Needs Human Review"

        else:
            risk = "🟢 LOW RISK"
            color = "green"
            recommendation = "✅ Safe Content"

        # ------------------ SAVE HISTORY ------------------
        st.session_state.history.append({
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "text": user_input,
            "category": category,
            "risk": risk
        })

        # ------------------ RESULTS UI ------------------
        st.markdown("## 📊 Analysis Result")

        col1, col2, col3 = st.columns(3)

        col1.metric("Category", category)
        col2.metric("Risk Level", risk)
        col3.metric("Confidence", f"{confidence:.2f}" if confidence else "N/A")

        st.markdown(
            f"""
            <div style="
                padding:20px;
                border-radius:12px;
                background-color:#f9f9f9;
                border-left:10px solid {color};
            ">
                <h4>📝 Original Text</h4>
                <p>{highlight_words(user_input)}</p>
                <hr>
                <h4>💡 Recommendation</h4>
                <p>{recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ------------------ HISTORY ------------------
st.write("---")
st.subheader("📁 Session History")

if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Report", csv, "moderation_report.csv", "text/csv")

else:
    st.info("No history yet.")

# ------------------ SIMPLE STATS ------------------
if st.session_state.history:
    st.subheader("📈 Risk Distribution")

    chart_data = pd.DataFrame(st.session_state.history)
    st.bar_chart(chart_data["risk"].value_counts())