import streamlit as st
import pdfplumber
import docx
from sentence_transformers import SentenceTransformer, util

# Load pre-trained BERT model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Function to extract text from PDF
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

# Function to extract text from DOCX
def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

# Streamlit UI
st.title("📄 AI Resume Screener (BERT-based)")
st.write("Upload a resume (PDF/DOCX) and a job description. The app will score how well the resume matches.")

# Upload Resume
resume_file = st.file_uploader("Upload Resume", type=["pdf", "docx"])

# Job Description Input
job_description = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if resume_file is not None and job_description.strip() != "":
        # Extract resume text
        if resume_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(resume_file)
        else:
            resume_text = extract_text_from_docx(resume_file)

        # Encode resume and job description
        resume_embedding = model.encode(resume_text, convert_to_tensor=True)
        jd_embedding = model.encode(job_description, convert_to_tensor=True)

        # Calculate similarity
        score = util.cos_sim(resume_embedding, jd_embedding).item()

        st.subheader("✅ Match Score")
        st.write(f"**{score * 100:.2f}% match** between Resume and Job Description")
    else:
        st.error("Please upload a resume and enter a job description.")
