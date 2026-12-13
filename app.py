import io
import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

MODEL = "gemini-3.5-flash"  # jo naam tere liye chal raha hai wahi rakh

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")

st.markdown("""
text; background-clip: text; -webkit-text-fill-color: transparent !important; color: transparent;}
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
.stApp {background: linear-gradient(180deg,#F5F3FF 0%,#FFFFFF 45%);}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {background: radial-gradient(circle at 12% 18%, rgba(215,190,255,0.25) 0%, transparent 38%), radial-gradient(circle at 88% 82%, rgba(255,140,220,0.38) 0%, transparent 42%), linear-gradient(135deg,#2E1A8F 0%,#6A3FD8 50%,#B06AE8 100%); padding: 32px; border-radius: 20px; color: white; margin-bottom: 28px; box-shadow: 0 12px 40px rgba(138,92,246,0.45), inset 0 0 60px rgba(255,255,255,0.10);}
.hero h1 {margin: 0; color: white; font-weight: 700;}
.hero p {margin: 8px 0 0 0; opacity: 0.92; font-size: 1.05rem;}
.chip {display: inline-block; padding: 5px 14px; margin: 3px; border-radius: 999px; font-size: 0.85rem; font-weight: 500;}
.ok {background: #DCFCE7; color: #166534;}
.bad {background: #FEE2E2; color: #991B1B;}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed #8E7BFF; border-radius: 16px; background: #FFFFFF;}
textarea {border-radius: 12px !important;}
.stButton > button {border-radius: 12px; font-weight: 600; padding: 0.5rem 1.4rem; transition: all 0.2s;}
.stButton > button:hover {transform: translateY(-1px); box-shadow: 0 6px 16px rgba(108,99,255,0.3);}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {background: linear-gradient(135deg,#6C63FF,#8E7BFF); border: none; color: white;}
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E9E5FF; border-radius: 14px; padding: 14px 18px; box-shadow: 0 4px 14px rgba(108,99,255,0.08);}
.steps {display: flex; gap: 16px; margin-top: 24px; flex-wrap: wrap;}
.step {flex: 1; min-width: 200px; background: #FFFFFF; border: 1px solid #E9E5FF; border-radius: 16px; padding: 20px; box-shadow: 0 4px 14px rgba(108,99,255,0.08);}
.step span {display: inline-block; margin-right: 8px; background: #6C63FF; color: white; width: 28px; height: 28px; line-height: 28px; text-align: center; border-radius: 50%; font-weight: 700;}
.step p {margin: 6px 0 0 0; color: #4B5563; font-size: 0.9rem;}
.hero h1 .glow {color: #FFFFFF; -webkit-text-fill-color: #FFFFFF !important; background: none; text-shadow: 0 0 18px rgba(255,255,255,0.55);}
</style>
""", unsafe_allow_html=True)

SKILLS = ["python", "java", "c++", "javascript", "typescript", "react", "node",
          "express", "sql", "mysql", "mongodb", "html", "css", "git", "github",
          "docker", "aws", "linux", "machine learning", "deep learning", "pandas",
          "numpy", "flask", "django", "streamlit", "tensorflow", "excel",
          "power bi", "tableau", "rest api", "data structures", "algorithms"]

DEMO_RESUME = """Priya Sharma
Nagpur, Maharashtra | priya.sharma@example.com | github.com/priyasharma
EDUCATION
B.Tech in Computer Science, 3rd Year - CGPA 8.2
SKILLS
Python, Java, C++, SQL, HTML, CSS, JavaScript, Git, GitHub, Pandas, NumPy, Data Structures, Algorithms
PROJECTS
Student Management System - Built a Java application with MySQL to store and manage student records with CRUD operations.
Sales Data Analysis - Cleaned and analysed a sales dataset using Python, Pandas and NumPy, and created charts to find monthly trends.
EXPERIENCE
Solved 150+ problems on LeetCode and practised data structures and algorithms regularly. Member of the college coding club."""

DEMO_JD = """Data Analyst Intern

We are looking for a curious intern to join our analytics team.

Responsibilities:
- Clean and analyse datasets using Python, Pandas and NumPy
- Write SQL queries to pull data from our databases
- Build dashboards using Power BI or Tableau
- Prepare reports in Excel for the business team
- Support the team in building simple machine learning models
- Use Git for version control

Requirements:
- Good knowledge of Python and SQL
- Familiarity with Pandas and NumPy
- Basic understanding of statistics
- Eagerness to learn and good communication skills"""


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

ACTION_VERBS = ["built", "developed", "designed", "implemented", "created",
                "analysed", "analyzed", "led", "optimized", "deployed",
                "engineered", "automated", "managed", "improved", "solved"]


def health_check(text):
    t = text.lower()
    compact = re.sub(r"[\s-]", "", text)
    words = len(text.split())
    verbs = sum(1 for v in ACTION_VERBS if re.search(r"\b" + v + r"\b", t))
    return [
        ("Email address", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text))),
        ("Phone number", bool(re.search(r"(\+91)?[6-9]\d{9}", compact))),
        ("LinkedIn link", "linkedin" in t),
        ("GitHub link", "github" in t),
        ("Education section", "education" in t),
        ("Skills section", "skills" in t),
        ("Projects section", "project" in t),
        ("Experience or internship section", "experience" in t or "internship" in t),
        ("Uses numbers (like 150+ or 30%)", bool(re.search(r"\d+\s*[+%]", text))),
        ("Uses action verbs (2 or more)", verbs >= 2),
        ("Length is reasonable (150 to 800 words)", 150 <= words <= 800),
    ]
def gauge(score):
    pct = max(0, min(score, 100))
    color = "#16A34A" if pct >= 60 else "#F59E0B" if pct >= 35 else "#EF4444"
    deg = pct * 3.6
    return (
        '<div style="display:flex;justify-content:center;">'
        f'<div style="width:170px;height:170px;border-radius:50%;'
        f'background:conic-gradient({color} 0deg {deg}deg,#E5E7EB {deg}deg 360deg);'
        'display:flex;align-items:center;justify-content:center;">'
        '<div style="width:130px;height:130px;border-radius:50%;background:white;'
        'display:flex;align-items:center;justify-content:center;'
        f'font-size:2rem;font-weight:700;color:#1F2937;">{pct}%</div></div></div>'
    )


def has_key():
    try:
        return bool(st.secrets["GEMINI_API_KEY"])
    except Exception:
        return False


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

@st.cache_data(ttl=3600, show_spinner=False)
def get_action_plan(resume, jd, missing_skills):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = f"""You are a practical career mentor for an engineering student applying for an internship.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}

SKILLS THE JOB WANTS THAT THE RESUME LACKS: {missing_skills}

Rules:
- Use ONLY facts that appear in the resume. Never invent skills, projects or numbers.
- Do not give links or invent course names. Name topics only.
- Assume the student has about 1-2 hours per day.

Write the plan with these sections:
1. **7-Day Plan**: one short line per day (Day 1 to Day 7), in a sensible learning order.
2. **Mini-Project**: one small project (2-3 days) that covers the most important missing skills. State the exact deliverable.
3. **What to Learn, in Order**: 4-6 topics, most important first.
4. **Resume Line**: a template bullet the student can add ONLY AFTER actually completing the mini-project.
Keep it short, concrete and encouraging."""
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text

def load_demo():
    st.session_state["jd_input"] = DEMO_JD
    st.session_state["use_demo"] = True
    for key in ("result", "ai", "plan"):
        st.session_state.pop(key, None)


def exit_demo():
    st.session_state["use_demo"] = False
    st.session_state["jd_input"] = ""
    for key in ("result", "ai", "plan"):
        st.session_state.pop(key, None)


# ---------- UI ----------
st.markdown(
    '<div class="hero"><h1>📄 <span class="glow">AI Resume Analyzer</span></h1>'
    '<p> Know your fit before you apply </p></div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)
with left:
    pdf = st.file_uploader("1. Upload your resume (PDF)", type="pdf")
    st.button("🎯 Try demo (sample resume + job)", on_click=load_demo)
    if st.session_state.get("use_demo") and not pdf:
        st.info("Demo mode: using a sample resume. Upload your own PDF to analyze yours.")
        st.button("Exit demo mode", on_click= exit_demo)
with right:
    jd = st.text_area("2. Paste the job description", height=200, key="jd_input")

if st.button("🔍 Analyze", type="primary"):
    if not jd.strip():
        st.warning("Please paste a job description.")
    elif not pdf and not st.session_state.get("use_demo"):
        st.warning("Please upload a resume PDF, or click 'Try demo'.")
    else:
        resume_text = extract_text(pdf.getvalue()) if pdf else DEMO_RESUME
        if len(resume_text.strip()) < 50:
            st.error("Couldn't read text from this PDF. It may be a scanned image.")
            st.session_state.pop("result", None)
            st.session_state.pop("plan", None)
        else:
            text_score = match_score(resume_text, jd)
            resume_skills, jd_skills = find_skills(resume_text), find_skills(jd)
            matched, missing = resume_skills & jd_skills, jd_skills - resume_skills
            score = text_score
            skill_score = None
            if jd_skills:
                skill_score = len(matched) / len(jd_skills) * 100
                score = round(0.7 * skill_score + 0.3 * text_score, 1)
            st.session_state["result"] = {
                "resume_text": resume_text, "jd": jd, "score": score,
                "matched": matched, "missing": missing,
                "text_score": text_score, "skill_score": skill_score,
            }
            st.session_state.pop("ai", None)
            st.session_state.pop("plan", None)
if not st.session_state.get("result"):
    st.markdown("""
<div class="steps">
<div class="step"><span>1</span><b>Upload</b><p>Add your resume PDF, or try the demo.</p></div>
<div class="step"><span>2</span><b>Paste</b><p>Paste the internship job description.</p></div>
<div class="step"><span>3</span><b>Improve</b><p>Get a match score, skill gaps and tips.</p></div>
</div>
""", unsafe_allow_html=True)
res = st.session_state.get("result")
if res:
    score, matched, missing = res["score"], res["matched"], res["missing"]

    st.divider()
    g1, g2 = st.columns([1, 2])
    with g1:
        st.markdown(gauge(score), unsafe_allow_html=True)
    with g2:
        m1, m2 = st.columns(2)
        m1.metric("Skills Matched", len(matched))
        m2.metric("Skills Missing", len(missing))
        if score >= 60:
            st.success("Strong match! Apply with confidence.")
        elif score >= 35:
            st.info("Decent match. Add the missing skills to improve it.")
        else:
            st.warning("Low match. Tailor your resume to this job.")
        if res.get("skill_score") is not None:
            st.caption(f"Score = 70% skills match ({round(res['skill_score'], 1)}%) + 30% text similarity ({res.get('text_score')}%)")
        else:
            st.caption(f"No known skills found in this job description, so the score is text similarity only ({res.get('text_score')}%).")

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    tab1, tab2, tab3, tab4 = st.tabs(["Skills", "Keywords", "Tips", "Resume Health"])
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
            elif matched:
                st.write("Great, your resume covers the skills this job asks for.")
            else:
                st.write("No skills from our list were found in this job description, so there are no skill tips here. Try the AI feedback below.")
        
    with tab4:
        checks = health_check(res["resume_text"])
        passed = sum(1 for _, ok in checks if ok)
        st.write(f"**{passed} of {len(checks)} checks passed**")
        for name, ok in checks:
            st.write(("✅ " if ok else "❌ ") + name)
        st.caption("These are simple rule-based checks, not a guarantee of how an ATS will score you.")

    st.divider()
    st.subheader("🤖 AI Feedback")
    if not has_key():
        st.info("AI feedback is turned off (no API key configured).")
    else:
        st.caption("Your resume text is sent to Google's Gemini API. Use a sample resume if it has personal details.")
        if st.button("✨ Get AI Feedback"):
            with st.spinner("Thinking..."):
                try:
                    st.session_state["ai"] = get_ai_feedback(res["resume_text"], res["jd"])
                except Exception as e:
                    st.session_state["ai"] = None
                    st.error("AI is temporarily unavailable. Please try again in a moment.")
        if st.session_state.get("ai"):
            with st.container(border=True):
                st.markdown(st.session_state["ai"])

    st.divider()
    st.subheader("🗺️ Action Plan")
    if not has_key():
        st.info("Action plan is turned off (no API key configured).")
    else:
        if st.button("🧭 Get My 7-Day Action Plan"):
            with st.spinner("Building your plan..."):
                try:
                    st.session_state["plan"] = get_action_plan(
                        res["resume_text"], res["jd"], ", ".join(sorted(missing)) or "none"
                    )
                except Exception as e:
                    st.session_state["plan"] = None
                    st.error("AI is temporarily unavailable. Please try again in a moment.")
        if st.session_state.get("plan"):
            with st.container(border=True):
                st.markdown(st.session_state["plan"])