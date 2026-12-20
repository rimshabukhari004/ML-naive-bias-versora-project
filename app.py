
import streamlit as st
import joblib
from pathlib import Path
import html

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Versora AI",
    page_icon="🔮",
    layout="centered"
)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "versora_naive_bayes_model.pkl")
tfidf = joblib.load(BASE_DIR / "versora_tfidf_vectorizer.pkl")

# -----------------------------------
# CRYSTAL THEME - CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(ellipse at 10% 10%, #41336e 0%, transparent 40%),
        radial-gradient(ellipse at 90% 85%, #254e7c 0%, transparent 40%),
        linear-gradient(135deg, #17142d, #242044, #172d49);
    color: #edf0ff;
}

/* Main container */
.block-container {
    max-width: 800px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* General text */
p, label, .stMarkdown {
    color: #e0e4ff;
}

/* Headings */
h1, h2, h3 {
    color: #e7dcff !important;
}

/* Hero section */
.hero {
    text-align: center;
    padding: 35px 15px 25px 15px;
    animation: fadeIn 1.2s ease;
}

.crystal-icon {
    font-size: 58px;
    margin-bottom: 10px;
    filter: drop-shadow(0 0 15px #a995ff);
    animation: float 3s ease-in-out infinite;
}

.hero-title {
    font-size: 52px;
    font-weight: 800;
    letter-spacing: 2px;
    background: linear-gradient(90deg, #c5b7ff, #a8ddff, #e5d8ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #b8c8ee;
    font-size: 16px;
    letter-spacing: 1px;
    margin-top: 10px;
}

/* Glass panel */
.panel {
    background: rgba(255, 255, 255, 0.075);
    border: 1px solid rgba(190, 190, 255, 0.25);
    border-radius: 24px;
    padding: 30px;
    box-shadow: 0 10px 40px rgba(5, 8, 30, 0.35);
    backdrop-filter: blur(18px);
    margin-top: 20px;
}

/* Input area */
.stTextArea textarea {
    background: rgba(19, 25, 53, 0.85) !important;
    color: #f0edff !important;
    border: 1px solid #7771b9 !important;
    border-radius: 15px !important;
    font-size: 15px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #a9dfff !important;
    box-shadow: 0 0 12px rgba(142, 185, 255, 0.35) !important;
}

/* Button */
.stButton button {
    width: 100%;
    border: none;
    border-radius: 14px;
    padding: 13px 20px;
    color: #ffffff;
    font-weight: 700;
    font-size: 16px;
    background: linear-gradient(100deg, #7563c7, #548bc8);
    box-shadow: 0 5px 20px rgba(111, 119, 220, 0.3);
    transition: all 0.3s ease;
}

.stButton button:hover {
    background: linear-gradient(100deg, #9784e8, #70b6e9);
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(139, 159, 255, 0.45);
}

/* Result card */
.result {
    background: linear-gradient(
        135deg,
        rgba(126, 102, 194, 0.28),
        rgba(77, 146, 195, 0.25)
    );
    border: 1px solid rgba(180, 190, 255, 0.4);
    border-radius: 18px;
    padding: 25px;
    margin-top: 22px;
    text-align: center;
    box-shadow: 0 0 25px rgba(125, 143, 255, 0.15);
    animation: fadeIn 0.6s ease;
}

.result-label {
    color: #b9cafa;
    font-size: 13px;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.result-value {
    color: #e3d7ff;
    font-size: 30px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

/* Footer */
.footer {
    text-align: center;
    color: #9daed3;
    font-size: 12px;
    padding: 35px 0 15px 0;
    line-height: 1.8;
}

/* Animations */
@keyframes float {
    0%, 100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-9px);
    }
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# HEADER
# -----------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-title">VERSORA AI</div>
    <div class="hero-subtitle">
        intent classification model
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------
# MAIN INTERFACE
# -----------------------------------

st.markdown('<div class="panel">', unsafe_allow_html=True)

st.markdown("### ✧ Understand your message")
st.write(
    "Enter a message below and let Versora AI "
    "identify what you are trying to communicate."
)

message = st.text_area(
    "Your message",
    placeholder="Try asking: How much do your services cost?",
    height=130
)

if st.button("✧  Identify Intent"):

    if message.strip():

        message_tfidf = tfidf.transform([message])
        prediction = model.predict(message_tfidf)[0]

        safe_prediction = html.escape(str(prediction))

        st.markdown(f"""
        <div class="result">
            <div class="result-label">
                ✧ PREDICTED INTENT ✧
            </div>
            <div class="result-value">
                {safe_prediction}
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.warning("Please enter a message first.")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("""
<div class="footer">
    ✧ Powered by Multinomial Naive Bayes + TF-IDF ✧<br>
    Versora AI | Machine Learning Project | 2026
</div>
""", unsafe_allow_html=True)
