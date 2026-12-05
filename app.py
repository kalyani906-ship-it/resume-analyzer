import io
import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

MODEL = "gemini-3.5-flash"

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {background: linear-gradient(135deg,#6C63FF,#8E7BFF); padding: 28px;
       border-radius: 16px; color: white; margin-bottom: 24px;}
.hero h1 {margin: 0; color: white;}
.hero p {margin: 6px 0 0 0; opacity: 0.9;}
.chip {display: inline-block; padding: 4px 12px; margin: 3px;
       border-radius: 999px; font-size: 0.85rem;}
.ok {background: #DCFCE7; color: #166534;}
.bad {background: #FEE2E2; color: #991B1B;}
</style>
""", unsafe_allow_html=True)

SKILLS = ["python", "java", "c++", "javascript", "typescript", "react", "node",
          "express", "sql", "mysql", "mongodb", "html", "css", "git", "github",
          "docker", "aws", "linux", "machine learning", "deep learning", "pandas",
          "numpy", "flask", "django", "streamlit", "tensorflow", "excel",
          "power bi", "tableau", "rest api", "data structures", "algorithms"]


@st.cache_data(show_spinner=False)
def extract_text(data: bytes):
    reader = PdfReader(io.BytesIO(data))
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


def chips(items, kind):
    return "".join(f'<span class="chip {kind}">{s}</span>' for s in sorted(items)) or "none"


@st.cache_data(ttl=3600, show_spinner=False)
def get_ai_feedback(resume, jd):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = f"""You are a career mentor for engineering students applying for internships.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

Rules:
- Use ONLY facts that appear in the resume. Never invent skills, tools, numbers or experience.
- When you rewrite a bullet point, keep its meaning true to the original.

Give feedback in these sections:
1. Top 3 strengths for this job
2. Top 3 gaps and how to fix them
3. Rewrite 2 weak resume bullet points (stronger action verbs, same facts)
4. Which project to highlight first, and why
Keep it short, practical and friendly."""
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text


# ---------- UI ----------
st.markdown(
    '<div class="hero"><h1>📄 AI Resume Analyzer</h1>'
    '<p>Match your resume to any internship in seconds.</p></div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)
with left:
    pdf = st.file_uploader("1. Upload your resume (PDF)", type="pdf")
with right:
    jd = st.text_area("2. Paste the job description", height=180)

if st.button("🔍 Analyze", type="primary"):
    if not pdf or not jd.strip():
        st.warning("Please upload a resume and paste a job description.")
    else:
        resume_text = extract_text(pdf.getvalue())
        if len(resume_text.strip()) < 50:
            st.error("Couldn't read text from this PDF. It may be a scanned image.")
            st.session_state.pop("result", None)
        else:
            text_score = match_score(resume_text, jd)
            resume_skills, jd_skills = find_skills(resume_text), find_skills(jd)
            matched, missing = resume_skills & jd_skills, jd_skills - resume_skills
            score = text_score
            if jd_skills:
                skill_score = len(matched) / len(jd_skills) * 100
                score = round(0.7 * skill_score + 0.3 * text_score, 1)
            st.session_state["result"] = {
                "resume_text": resume_text, "jd": jd, "score": score,
                "matched": matched, "missing": missing,
            }
            st.session_state.pop("ai", None)

res = st.session_state.get("result")
if res:
    score, matched, missing = res["score"], res["matched"], res["missing"]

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
        st.markdown("**✅ Matched**")
        st.markdown(chips(matched, "ok"), unsafe_allow_html=True)
        st.markdown("**❌ Missing**")
        st.markdown(chips(missing, "bad"), unsafe_allow_html=True)
    with tab2:
        st.write("Important words in the JD that your resume lacks:")
        st.write(", ".join(missing_keywords(res["resume_text"], res["jd"])) or "Nothing major missing!")
    with tab3:
        if missing:
            for s in sorted(missing):
                st.write(f"💡 Add a small project or course mention using **{s}**.")
        else:
            st.write("Great, your resume covers the skills this job asks for.")

    st.divider()
    st.subheader("🤖 AI Feedback")
    st.caption("Your resume text is sent to Google's Gemini API. Use a sample resume if it has personal details.")
    if st.button("✨ Get AI Feedback"):
        with st.spinner("Thinking..."):
            try:
                st.session_state["ai"] = get_ai_feedback(res["resume_text"], res["jd"])
            except Exception as e:
                st.session_state["ai"] = None
                st.error(f"AI request failed: {e}")
    if st.session_state.get("ai"):
        st.markdown(st.session_state["ai"])