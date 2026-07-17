import sys
import subprocess

# 1. Handle third-party installation safety checks
try:
    from langchain_chroma import Chroma
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "langchain-chroma", "chromadb"])
    from langchain_chroma import Chroma

# 2. Explicitly import LangChain core and Google modules
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 3. Define the Prompt Structure
EVALUATION_PROMPT = """
You are an expert AI HR Specialist and Technical Recruiter. Your task is to evaluate the provided Resume context against the Job Description context and provide a highly detailed, objective synthesis.

### JOB DESCRIPTION CONTEXT:
{jd_context}

### CANDIDATE RESUME CONTEXT:
{resume_context}

---

Please provide your evaluation directly matching the markdown structural elements specified below. Do not add conversational intro/outro wrappers.

## Candidate Summary
[Provide a concise professional summary of the candidate's background and alignment with this role]

## Overall Compatibility Score
[Provide only a percentage percentage score, e.g., 85%]

## Matched Skills
* [Skill 1] - [Brief context of where it appears in resume]
* [Skill 2]

## Missing Skills
* [Skill/Requirement 1] - [Why it's critical or missing based on the JD]
* [Skill/Requirement 2]

## Strengths
* [Point 1]
* [Point 2]

## Weaknesses
* [Point 1]
* [Point 2]

## Hiring Recommendation
[Strong Hire / Hire / Consider / Reject] - [One sentence justification]

## Tailored Interview Questions
1. [Question targeting a specific core strength or deep diving a claimed skill]
2. [Question aiming to probe or verify a detected missing skill/weakness]
3. [Scenario-based question specific to the job responsibilities]
... (Provide between 5 to 10 highly targeted questions)
"""

# 4. Define Execution Logic
def evaluate_candidate(jd_store: Chroma, resume_store: Chroma) -> str:
    """Retrieves relevant chunks from both stores and evaluates compatibility via LCEL."""
    
    # Standard single curly brace structures for search execution configuration
    jd_retriever = jd_store.as_retriever(search_kwargs={"k": 4})
    resume_retriever = resume_store.as_retriever(search_kwargs={"k": 4})
    
    # Initialize the LLM instance
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.3
    )
    
    prompt = ChatPromptTemplate.from_template(EVALUATION_PROMPT)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Constructing the LCEL chain pipeline
    chain = (
        {
            "jd_context": jd_retriever | format_docs,
            "resume_context": resume_retriever | format_docs
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain.invoke("Evaluate resume alignment against core qualifications, technical stack, experience levels, and skills required in the job description.")