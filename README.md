# SmartHire – AI-Powered Resume Analyzer and Job Matching System

## Project Overview
SmartHire is a Python-based application that analyzes PDF resumes against job descriptions. It identifies relevant skills, calculates skill matches, measures text similarity, highlights missing skills, and generates candidate ranking reports.

The application provides a simple interactive interface built with Streamlit.

## Key Features
- **Resume Text Extraction:** Extracts text from PDF resumes.
- **Skill Detection:** Identifies technical and professional skills across multiple domains.
- **Job Description Analysis:** Extracts required skills from job descriptions.
- **Skill Matching:** Compares resume skills with job requirements.
- **TF-IDF Similarity:** Uses TF-IDF vectorization and cosine similarity to measure text similarity.
- **Skill Gap Analysis:** Identifies missing skills.
- **Learning Recommendations:** Suggests areas for skill improvement.
- **Multiple Resume Ranking:** Compares and ranks multiple candidates.
- **Report Generation:** Exports candidate ranking results in CSV and PDF formats.

## Technology Stack
- Python
- Streamlit
- PyPDF2
- Scikit-learn
- TF-IDF
- Cosine Similarity
- ReportLab
- Pandas
- NumPy

## Project Structure
```text
SmartHire-AI-Resume-Analyzer/
│
├── App/
│   └── app.py
│
├── Dataset/
│
├── Notebooks/
│
├── Outputs/
│
├── Resume/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/techwithshravani/SmartHire-AI-Resume-Analyzer.git
```

### 2. Navigate to the project directory
```bash
cd SmartHire-AI-Resume-Analyzer
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run App/app.py
```

## How to Use
1. Launch the SmartHire application.
2. Select Single Resume Analysis or Multi-Resume Ranking.
3. Upload one or more PDF resumes.
4. Paste the relevant job description.
5. Run the analysis.
6. Review skill matches, missing skills, similarity scores and recommendations.
7. Download the candidate ranking report in CSV or PDF format.

## Responsible Use
SmartHire is an educational and decision-support prototype. Its matching scores are based on detected skills and text similarity. They do not measure actual candidate proficiency, predict hiring success, or replace human recruitment decisions.

## Project Objective
The objective of SmartHire is to demonstrate practical applications of Python, text processing, machine learning techniques and interactive application development in recruitment-related resume analysis.

**Developed as a Data Science portfolio project.**

---

## Application Screenshots

### 1. Resume Upload and Job Description
![Resume Upload Page](Screenshots/Resume_Upload_Page.png)

### 2. Resume Analysis Results
![Resume Analysis Results](Screenshots/Resume_Analysis_Results.png)
