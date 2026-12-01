import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")

SKILLS = ["python", "java", "c++", "javascript", "typescript", "react", "node",
          "express", "sql", "mysql", "mongodb", "html", "css", "git", "github",
          "docker", "aws", "linux", "machine learning", "deep learning", "pandas",
          "numpy", "flask", "django", "streamlit", "tensorflow", "excel",
          "power bi", "tableau", "rest api", "data structures", "algorithms"]


def extract_text(file):
    reader = PdfReader(file)
    return " ".join(page.extract_text() or "" for page in reader.pages)


def clean(text):
    return re.sub(r"[^a-z0-9+#. ]", " ", text.lower())


def match_score(resume, jd):
    vec = TfidfVectorizer(stop_words="english")
    tfidf = vec.fit_transform([clean(resume), clean(jd)])
    return round(cosine_similarity(tfidf[0], tfidf[1])[0][0] * 100, 1)


def find_skills(text):
    text = clean(text)
    return {s for s in SKILLS
            if re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", text)}


def missing_keywords(resume, jd, top_n=15):
    vec = TfidfVectorizer(stop_words="english")
    weights = vec.fit_transform([clean(jd)]).toarray()[0]
    ranked = sorted(zip(vec.get_feature_names_out(), weights), key=lambda x: -x[1])
    resume_words = set(clean(resume).split())
    return [w for w, _ in ranked if w not in resume_words][:top_n]


# ---------- UI ----------
st.title("📄 AI Resume Analyzer")
st.caption("Check how well your resume matches an internship job description.")

left, right = st.columns(2)
with left:
    pdf = st.file_uploader("1. Upload your resume (PDF)", type="pdf")
with right:
    jd = st.text_area("2. Paste the job description", height=180)

if st.button("🔍 Analyze", type="primary"):
    if not pdf or not jd.strip():
        st.warning("Please upload a resume and paste a job description.")
        st.stop()

    resume_text = extract_text(pdf)
    if len(resume_text.strip()) < 50:
        st.error("Couldn't read text from this PDF. It may be a scanned image.")
        st.stop()

    score = match_score(resume_text, jd)
    resume_skills, jd_skills = find_skills(resume_text), find_skills(jd)
    matched, missing = resume_skills & jd_skills, jd_skills - resume_skills
    if jd_skills:
        skill_score = len(matched) / len(jd_skills) * 100
        score = round(0.7 * skill_score + 0.3 * score, 1)

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Match Score", f"{score}%")
    c2.metric("Skills Matched", len(matched))
    c3.metric("Skills Missing", len(missing))
    st.progress(min(int(score), 100))

    if score >= 60:
        st.success("Strong match! Apply with confidence.")
    elif score >= 35:
        st.info("Decent match. Add the missing skills to improve it.")
    else:
        st.warning("Low match. Tailor your resume to this job.")

    tab1, tab2, tab3 = st.tabs(["Skills", "Keywords", "Tips"])
    with tab1:
        st.success("✅ Matched: " + (", ".join(sorted(matched)) or "none"))
        st.error("❌ Missing: " + (", ".join(sorted(missing)) or "none"))
        st.bar_chart({"Count": {"Matched": len(matched), "Missing": len(missing)}})
    with tab2:
        st.write("Important words in the JD that your resume lacks:")
        st.write(", ".join(missing_keywords(resume_text, jd)) or "Nothing major missing!")
    with tab3:
        if missing:
            for s in sorted(missing):
                st.write(f"💡 Add a small project or course mention using **{s}**.")
        else:
            st.write("Great, your resume covers the skills this job asks for.")