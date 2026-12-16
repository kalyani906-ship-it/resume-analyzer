# AI Resume Analyzer

A web app that compares a resume with an internship job description and shows how well they match, which skills are missing, and what to improve next.

**Live demo:** https://skillgap-scout.streamlit.app

## Screenshots

![Home screen](screenshots/home.png)

![Result screen](screenshots/result.png)

## Features

| Feature | How it works |
|---|---|
| Resume upload | Reads text from a PDF resume (`pypdf`) |
| Match score | Weighted score: 70% skill match + 30% text similarity (TF-IDF + cosine similarity) |
| Skill detection | Checks 32 common tech skills and shows matched and missing ones |
| Keywords and tips | Shows important job-description words the resume lacks |
| Resume health check | 11 rule-based checks (email, phone, LinkedIn, GitHub, sections, numbers, action verbs, length) |
| Score breakdown | Shows how the final score was calculated |
| Demo mode | Try the app with a sample resume and job description |
| AI feedback (optional) | Gemini API gives strengths, gaps and rewritten bullet points |
| AI action plan (optional) | Gemini API suggests a 7-day plan and a mini-project |

The scoring, skill detection and health check do **not** use AI. Only the feedback and action plan use the Gemini API, and the AI prompts tell the model not to invent anything that is not in the resume.

## How the score works

```
Score = 0.7 x skill match + 0.3 x text similarity
```

- **Skill match** = matched skills / skills the job description asks for (from a fixed list of 32 skills)
- **Text similarity** = TF-IDF cosine similarity between resume text and job description

The 70/30 weights and the colour thresholds (35 and 60) are my own choices and have not been validated on real hiring data. The score is a rough guide, not a hiring prediction.

## Tech stack

Python, Streamlit, pypdf, scikit-learn, Google Gemini API, Git and GitHub

## Run locally

```bash
git clone https://github.com/kalyani906-ship-it/resume-analyzer.git
cd resume-analyzer
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To enable the AI features, create `.streamlit/secrets.toml` with:

```toml
GEMINI_API_KEY = "your-key-here"
```

Without a key, the app still works and the AI sections show as turned off. The secrets file is listed in `.gitignore` and is never committed.

## Limitations

- Skill detection uses a fixed list of 32 skills, so other skills are not detected
- TF-IDF compares words, not meaning (for example, "ML" and "machine learning" count as different)
- Scanned or image-only PDFs cannot be read (no OCR)
- The health check is a set of simple rules, not a real ATS simulation
- AI output can be wrong, so always review suggestions before using them
- No user accounts or saved history

## Privacy

Uploaded resumes are processed in memory and are not saved by this app. If you use the AI features, the resume text is sent to Google's Gemini API. Use a sample resume if yours has personal details.