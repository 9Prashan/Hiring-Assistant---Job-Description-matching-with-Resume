import streamlit as st
from dotenv import load_dotenv
import os

from utils.document_processors import process_uploaded_file
from utils.vector_store import create_vector_store
from utils.evaluator import evaluate_candidate

# Ensure environment parameters are actively mounted
load_dotenv()

st.set_page_config(
    page_title="AI Hiring Assistant",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Open-Source AI Hiring Assistant (RAG)")
st.caption("Evaluate candidate resume compatibility against target Job Descriptions using LangChain & Gemini 2.5 Flash")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Missing `GOOGLE_API_KEY`. Please configure it inside your `.env` file.")
    st.stop()

# Layout Structure
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Job Description")
    jd_file = st.file_uploader(
        "Upload Job Description (PDF or DOCX)", 
        type=["pdf", "docx"], 
        key="jd_uploader"
    )

with col2:
    st.subheader("2. Candidate Resume")
    resume_file = st.file_uploader(
        "Upload Candidate Resume (PDF or DOCX)", 
        type=["pdf", "docx"], 
        key="resume_uploader"
    )

# Execution Pipeline Action Trigger
st.markdown("---")
button_container = st.container()

if jd_file and resume_file:
    if button_container.button("🎯 Evaluate Candidate", type="primary", use_container_width=True):
        with st.spinner("Processing documents, constructing vector sub-stores, and synthesizing evaluation..."):
            try:
                # Step 1: Document Processing and Chunking
                jd_docs = process_uploaded_file(jd_file)
                resume_docs = process_uploaded_file(resume_file)
                
                # Step 2: Vector Space Hydration
                jd_store = create_vector_store(jd_docs, collection_name="job_description")
                resume_store = create_vector_store(resume_docs, collection_name="candidate_resume")
                
                # Step 3: RAG Orchestration & Verification Execution
                report_output = evaluate_candidate(jd_store, resume_store)
                
                st.success("Analysis Complete!")
                st.markdown("### 📊 Comprehensive Evaluation Report")
                st.markdown(report_output)
                
            except Exception as e:
                st.error(f"An error occurred during evaluation: {str(e)}")
else:
    button_container.button("🎯 Evaluate Candidate", type="primary", use_container_width=True, disabled=True)
    st.info("Please upload both a Job Description and a Candidate Resume to unlock evaluation pipelines.")