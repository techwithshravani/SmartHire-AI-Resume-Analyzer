import io
import csv
import re
from html import escape

import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="SmartHire | AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# PROFESSIONAL UI STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #f6f8fc;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .hero {
        padding: 1.7rem 2rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #102a43 0%, #176b87 100%);
        color: white;
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        color: white;
        font-size: 2.35rem;
        margin: 0 0 .35rem 0;
        font-weight: 750;
    }
    .hero p {
        color: #e5f2f7;
        font-size: 1.02rem;
        margin: 0;
    }
    .section-note {
        color: #526477;
        margin-top: -0.4rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4eaf1;
        padding: 1rem 1.1rem;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(16, 42, 67, .04);
    }
    div[data-testid="stMetricLabel"] {
        color: #526477;
    }
    div[data-testid="stMetricValue"] {
        color: #12344d;
    }
    div.stButton > button[kind="primary"] {
        background: #176b87;
        border: 1px solid #176b87;
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.7rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #12556d;
        border-color: #12556d;
    }
    .info-card {
        background: white;
        border: 1px solid #e4eaf1;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin: .4rem 0 1rem 0;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SKILL DATABASE
# ---------------------------------------------------------
MULTI_DOMAIN_SKILLS = {
    "Data Science": [
        "python", "machine learning", "deep learning", "statistics",
        "pandas", "numpy", "tensorflow", "data analysis",
        "data visualization",
    ],
    "Software Development": [
        "java", "python", "c++", "javascript", "html", "css",
        "react", "sql", "git", "api development",
    ],
    "Data Analytics": [
        "sql", "excel", "power bi", "tableau", "python", "pandas",
        "statistics", "data cleaning", "data visualization",
    ],
    "Marketing": [
        "digital marketing", "seo", "sem", "social media marketing",
        "content writing", "google analytics", "email marketing",
    ],
    "Human Resources": [
        "recruitment", "talent acquisition", "employee engagement",
        "payroll", "hr analytics", "onboarding",
        "performance management",
    ],
    "Finance": [
        "financial analysis", "accounting", "financial modeling",
        "budgeting", "taxation", "auditing", "bookkeeping",
    ],
}

LEARNING_RESOURCES = {
    "tableau": (
        "High",
        "Learn Tableau dashboards, charts and data visualization.",
        "https://www.tableau.com/learn/training",
    ),
    "python": (
        "High",
        "Practice Python programming, Pandas and NumPy.",
        "https://www.w3schools.com/python/",
    ),
    "sql": (
        "High",
        "Learn SQL queries, joins, grouping and subqueries.",
        "https://www.w3schools.com/sql/",
    ),
    "power bi": (
        "High",
        "Learn Power BI dashboards, data modelling and DAX.",
        "https://learn.microsoft.com/en-us/training/powerplatform/power-bi/",
    ),
    "excel": (
        "Medium",
        "Practise Excel formulas, Pivot Tables and data analysis.",
        "https://support.microsoft.com/en-us/excel",
    ),
}

ALL_SKILLS = sorted({
    skill
    for skill_list in MULTI_DOMAIN_SKILLS.values()
    for skill in skill_list
})


# ---------------------------------------------------------
# CORE FUNCTIONS
# ---------------------------------------------------------
def extract_pdf_text(uploaded_file):
    """Extract selectable text from an uploaded PDF."""
    try:
        uploaded_file.seek(0)
        reader = PyPDF2.PdfReader(uploaded_file)
        pages_text = []

        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text)

        return " ".join(pages_text)
    except Exception as error:
        raise ValueError(f"Could not read {uploaded_file.name}: {error}") from error


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s+#.]", "", text)
    return text.strip()


def extract_skills(text, skills):
    found = []
    normalized_text = text.lower()

    for skill in skills:
        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"
        if re.search(pattern, normalized_text):
            found.append(skill)

    return found


def analyze_resume(resume_text, job_description):
    resume_cleaned = clean_text(resume_text)
    job_cleaned = clean_text(job_description)

    resume_skills = set(extract_skills(resume_cleaned, ALL_SKILLS))
    job_skills = set(extract_skills(job_cleaned, ALL_SKILLS))

    matched = sorted(resume_skills.intersection(job_skills))
    missing = sorted(job_skills.difference(resume_skills))

    skill_score = (
        len(matched) / len(job_skills) * 100
        if job_skills else 0
    )

    try:
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = tfidf.fit_transform([resume_cleaned, job_cleaned])
        similarity = cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100
    except ValueError:
        similarity = 0

    return {
        "skill_score": round(skill_score, 2),
        "similarity": round(similarity, 2),
        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matched": matched,
        "missing": missing,
    }


def create_ranking_pdf(ranking_results):
    """Build a downloadable PDF report for multi-resume ranking."""
    pdf_buffer = io.BytesIO()
    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=landscape(A4),
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35,
    )

    styles = getSampleStyleSheet()
    content = [
        Paragraph("SmartHire - Candidate Ranking Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(
            "Resume Analysis and Job Matching Results",
            styles["Heading2"],
        ),
        Spacer(1, 14),
    ]

    table_data = [[
        "Rank", "Candidate", "Skill Match (%)", "TF-IDF Similarity (%)"
    ]]

    for candidate in ranking_results:
        table_data.append([
            str(candidate["Rank"]),
            Paragraph(escape(candidate["Candidate"]), styles["BodyText"]),
            f'{candidate["Skill Match Score (%)"]:.2f}',
            f'{candidate["TF-IDF Similarity (%)"]:.2f}',
        ])

    table = Table(table_data, colWidths=[55, 340, 130, 150], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8D2DC")),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EEF3F8")]),
    ]))
    content.extend([table, Spacer(1, 18)])

    for candidate in ranking_results:
        content.append(Paragraph(
            f'Rank {candidate["Rank"]}: {escape(candidate["Candidate"])}',
            styles["Heading2"],
        ))
        content.append(Paragraph(
            f'Skill Match: {candidate["Skill Match Score (%)"]:.2f}%'
            f' | TF-IDF Similarity: {candidate["TF-IDF Similarity (%)"]:.2f}%',
            styles["BodyText"],
        ))
        content.append(Paragraph(
            f'Matched Skills: {escape(candidate["Matched Skills"] or "None")}',
            styles["BodyText"],
        ))
        content.append(Paragraph(
            f'Missing Skills: {escape(candidate["Missing Skills"] or "None")}',
            styles["BodyText"],
        ))
        content.append(Spacer(1, 10))

    content.append(Spacer(1, 8))
    content.append(Paragraph(
        "Note: Candidate ranking is based on detected keyword overlap. "
        "TF-IDF similarity is a text comparison indicator. These results "
        "are decision-support indicators, not hiring decisions or proof "
        "of candidate proficiency.",
        styles["Italic"],
    ))

    document.build(content)
    return pdf_buffer.getvalue()


def render_skill_list(title, skills, empty_message):
    st.markdown(f"**{title}**")
    if skills:
        st.write(" · ".join(skill.title() for skill in skills))
    else:
        st.caption(empty_message)


# ---------------------------------------------------------
# APP HEADER AND NAVIGATION
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>SmartHire</h1>
        <p>AI-Powered Resume Analyzer &amp; Job Matching System</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Evaluate resume-to-job-description alignment, identify skill gaps, "
    "and compare multiple resumes using transparent text-based indicators."
)

with st.sidebar:
    st.markdown("## SmartHire")
    st.caption("Resume intelligence prototype")
    page = st.radio(
        "Navigate",
        ["Single Resume Analysis", "Multi-Resume Ranking", "About SmartHire"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Supported files: text-based PDF resumes")
    st.caption("Scanned PDFs may require OCR and are not currently supported.")


# ---------------------------------------------------------
# SINGLE RESUME ANALYSIS
# ---------------------------------------------------------
if page == "Single Resume Analysis":
    st.header("Single Resume Analysis")
    st.markdown(
        '<p class="section-note">Upload one resume and compare it with a job description.</p>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.25], gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Upload resume (PDF)",
            type=["pdf"],
            key="single_resume_upload",
        )
        if uploaded_file:
            st.success(f"Uploaded: {uploaded_file.name}")

    with right:
        job_description = st.text_area(
            "Job description",
            height=230,
            placeholder="Paste the job title, responsibilities and required skills...",
            key="single_job_description",
        )

    if st.button("Analyze Resume", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please upload a PDF resume.")
        elif not job_description.strip():
            st.warning("Please enter a job description.")
        else:
            try:
                resume_text = extract_pdf_text(uploaded_file)

                if not resume_text.strip():
                    st.error(
                        "No readable text was extracted. This may be a scanned "
                        "PDF; OCR support is not included in this version."
                    )
                else:
                    results = analyze_resume(resume_text, job_description)

                    st.divider()
                    st.header("Analysis Results")

                    metric1, metric2 = st.columns(2)
                    metric1.metric("Skill Match Score", f'{results["skill_score"]}%')
                    metric2.metric("TF-IDF Similarity", f'{results["similarity"]}%')

                    st.progress(min(results["skill_score"] / 100, 1.0))
                    matched_col, missing_col = st.columns(2, gap="large")

                    with matched_col:
                        st.subheader("Matched Skills")
                        render_skill_list(
                            "Skills found in both texts",
                            results["matched"],
                            "No matching skills detected.",
                        )

                    with missing_col:
                        st.subheader("Skill Gaps")
                        render_skill_list(
                            "Skills in the job description but not detected in the resume",
                            results["missing"],
                            "No missing listed skills detected.",
                        )

                    st.subheader("Learning Recommendations")
                    if results["missing"]:
                        for skill in results["missing"]:
                            details = LEARNING_RESOURCES.get(skill.lower())
                            if details:
                                priority, recommendation, link = details
                                with st.expander(f"{skill.title()} · {priority} priority"):
                                    st.write(recommendation)
                                    st.markdown(f"[Start learning]({link})")
                            else:
                                st.write(
                                    f"Explore suitable learning resources for **{skill.title()}**."
                                )
                    else:
                        st.success("No skill gaps were detected from the current skill list.")

                    with st.expander("View all detected skills"):
                        st.write("**Skills detected in resume**")
                        st.write(", ".join(results["resume_skills"]) or "None")
                        st.write("**Skills identified in job description**")
                        st.write(", ".join(results["job_skills"]) or "None")

                    st.info(
                        "These are prototype keyword and text-similarity indicators. "
                        "They are not hiring probabilities or proof of candidate proficiency."
                    )

            except Exception as error:
                st.error(f"Unable to analyze this resume: {error}")


# ---------------------------------------------------------
# MULTI-RESUME RANKING
# ---------------------------------------------------------
elif page == "Multi-Resume Ranking":
    st.header("Multi-Resume Candidate Ranking")
    st.markdown(
        '<p class="section-note">Compare several PDF resumes against one shared job description.</p>',
        unsafe_allow_html=True,
    )

    multiple_resumes = st.file_uploader(
        "Upload candidate resumes (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        key="multiple_resume_uploader",
    )

    if multiple_resumes:
        st.success(f"{len(multiple_resumes)} resume(s) selected.")

    ranking_job_description = st.text_area(
        "Job description for candidate ranking",
        height=220,
        placeholder="Paste the same job description that should be used to evaluate all candidates...",
        key="ranking_job_description",
    )

    if st.button("Rank Candidates", type="primary", use_container_width=True):
        if not multiple_resumes:
            st.warning("Please upload at least one PDF resume.")
        elif not ranking_job_description.strip():
            st.warning("Please enter a job description.")
        else:
            ranking_results = []
            progress = st.progress(0, text="Analysing resumes...")

            for index, resume_file in enumerate(multiple_resumes):
                try:
                    resume_text = extract_pdf_text(resume_file)

                    if not resume_text.strip():
                        st.warning(
                            f"No readable text was found in {resume_file.name}. "
                            "This file may be scanned."
                        )
                    else:
                        candidate_result = analyze_resume(
                            resume_text,
                            ranking_job_description,
                        )
                        ranking_results.append({
                            "Candidate": resume_file.name,
                            "Skill Match Score (%)": candidate_result["skill_score"],
                            "TF-IDF Similarity (%)": candidate_result["similarity"],
                            "Matched Skills": ", ".join(candidate_result["matched"]),
                            "Missing Skills": ", ".join(candidate_result["missing"]),
                        })
                except Exception as error:
                    st.warning(f"Could not process {resume_file.name}: {error}")

                progress.progress(
                    (index + 1) / len(multiple_resumes),
                    text=f"Processed {index + 1} of {len(multiple_resumes)} resumes",
                )

            progress.empty()

            if ranking_results:
                ranking_results.sort(
                    key=lambda item: (
                        item["Skill Match Score (%)"],
                        item["TF-IDF Similarity (%)"],
                    ),
                    reverse=True,
                )

                for rank, candidate in enumerate(ranking_results, start=1):
                    candidate["Rank"] = rank

                st.subheader("Candidate Ranking Results")
                display_columns = [
                    "Rank",
                    "Candidate",
                    "Skill Match Score (%)",
                    "TF-IDF Similarity (%)",
                ]
                st.dataframe(
                    ranking_results,
                    column_order=display_columns,
                    hide_index=True,
                    use_container_width=True,
                )

                top_candidate = ranking_results[0]
                st.success(
                    f'Top keyword match: {top_candidate["Candidate"]} '
                    f'({top_candidate["Skill Match Score (%)"]:.2f}% skill match).'
                )

                with st.expander("View matched and missing skills for all candidates"):
                    for candidate in ranking_results:
                        st.markdown(f'**Rank {candidate["Rank"]}: {candidate["Candidate"]}**')
                        st.write(f'Matched: {candidate["Matched Skills"] or "None"}')
                        st.write(f'Missing: {candidate["Missing Skills"] or "None"}')

                csv_buffer = io.StringIO()
                fieldnames = [
                    "Rank",
                    "Candidate",
                    "Skill Match Score (%)",
                    "TF-IDF Similarity (%)",
                    "Matched Skills",
                    "Missing Skills",
                ]
                writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(ranking_results)

                csv_col, pdf_col = st.columns(2)
                with csv_col:
                    st.download_button(
                        "Download Candidate Ranking CSV",
                        data=csv_buffer.getvalue().encode("utf-8-sig"),
                        file_name="SmartHire_Candidate_Ranking.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with pdf_col:
                    pdf_data = create_ranking_pdf(ranking_results)
                    st.download_button(
                        "Download Professional PDF Report",
                        data=pdf_data,
                        file_name="SmartHire_Candidate_Ranking_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )

                st.info(
                    "Ranking is based primarily on detected skill overlap, with "
                    "TF-IDF similarity used as a secondary comparison indicator. "
                    "It is not a hiring recommendation or a measure of candidate ability."
                )
            else:
                st.error("No resumes could be analysed. Please check that the PDFs contain selectable text.")


# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------
else:
    st.header("About SmartHire")
    st.write(
        "SmartHire is a portfolio prototype that demonstrates resume text "
        "extraction, rule-based skill detection, TF-IDF text similarity, "
        "skill-gap identification and multi-resume comparison."
    )

    st.subheader("Core capabilities")
    st.markdown(
        """
        - PDF resume text extraction
        - Multi-domain skill detection
        - Job description skill identification
        - Skill match percentage and TF-IDF similarity
        - Missing-skill insights and learning links
        - Multi-resume comparison with CSV and PDF exports
        """
    )

    st.subheader("Technology stack")
    st.markdown(
        """
        **Python · Streamlit · PyPDF2 · scikit-learn · TF-IDF · cosine similarity · ReportLab**
        """
    )

    st.warning(
        "Responsible-use note: SmartHire is an experimental decision-support "
        "prototype. Its keyword-based scores can miss context, synonyms and "
        "skills that are present but phrased differently. It should not be used "
        "as an automated hiring decision system."
    )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.caption("SmartHire | Resume Analysis and Job Matching Prototype")
