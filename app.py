import streamlit as st
import PyPDF2
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Download required nltk data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.corpus import stopwords

# ── Page Config ──
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🤖",
    layout="wide"
)

# ── Styling ──
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .score-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        margin: 20px 0;
    }
    .high  { background: #1a4a2e; color: #4cff91; border: 2px solid #4cff91; }
    .mid   { background: #4a3a1a; color: #ffc94c; border: 2px solid #ffc94c; }
    .low   { background: #4a1a1a; color: #ff4c4c; border: 2px solid #ff4c4c; }
</style>
""", unsafe_allow_html=True)

# ── Helper Functions ──
def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def get_match_score(resume_text, job_text):
    cleaned_resume = clean_text(resume_text)
    cleaned_job    = clean_text(job_text)
    vectorizer = TfidfVectorizer()
    vectors    = vectorizer.fit_transform([cleaned_resume, cleaned_job])
    score      = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

def get_missing_keywords(resume_text, job_text):
    stop_words    = set(stopwords.words('english'))
    job_words     = set(job_text.lower().split()) - stop_words
    resume_words  = set(resume_text.lower().split()) - stop_words
    missing       = job_words - resume_words
    important     = [w for w in missing if len(w) > 4]
    return sorted(important)[:20]

# ── UI ──
st.title("🤖 AI Resume Screener")
st.markdown("##### Match your resume to any job description instantly")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Your Resume")
    uploaded_file = st.file_uploader("Upload PDF resume", type=["pdf"])
    resume_text = ""
    if uploaded_file:
        resume_text = extract_text_from_pdf(uploaded_file)
        st.success("✅ Resume uploaded successfully!")
        with st.expander("Preview extracted text"):
            st.write(resume_text[:1000] + "...")

with col2:
    st.subheader("💼 Paste Job Description")
    job_description = st.text_area(
        "Paste the job description here",
        height=250,
        placeholder="e.g. We are looking for a Machine Learning Engineer with experience in Python, TensorFlow..."
    )

st.markdown("---")

if st.button("🚀 Analyze Match", use_container_width=True):
    if not resume_text:
        st.error("❌ Please upload your resume first!")
    elif not job_description:
        st.error("❌ Please paste a job description!")
    else:
        with st.spinner("Analyzing your resume..."):
            score   = get_match_score(resume_text, job_description)
            missing = get_missing_keywords(resume_text, job_description)

        st.markdown("---")
        st.subheader("📊 Results")

        r1, r2, r3 = st.columns(3)

        with r1:
            if score >= 60:
                st.markdown(f'<div class="score-box high">🟢 {score}%</div>', unsafe_allow_html=True)
                st.success("Strong Match! You are a great fit.")
            elif score >= 35:
                st.markdown(f'<div class="score-box mid">🟡 {score}%</div>', unsafe_allow_html=True)
                st.warning("Moderate Match. Improve your resume a bit.")
            else:
                st.markdown(f'<div class="score-box low">🔴 {score}%</div>', unsafe_allow_html=True)
                st.error("Low Match. Tailor your resume to this job.")

        with r2:
            st.metric("📝 Resume Words",  len(resume_text.split()))
            st.metric("💼 Job Description Words", len(job_description.split()))

        with r3:
            st.metric("🔍 Missing Keywords", len(missing))

        st.markdown("---")
        st.subheader("🔑 Keywords Missing from Your Resume")
        st.markdown("Add these words to your resume to improve your match score:")

        cols = st.columns(5)
        for i, word in enumerate(missing):
            cols[i % 5].markdown(f"`{word}`")

        st.markdown("---")
        st.info("💡 Tip: Add the missing keywords naturally into your resume skills, experience, or summary section.")