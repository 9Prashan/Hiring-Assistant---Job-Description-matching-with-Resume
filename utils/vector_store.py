import sys
import subprocess

try:
    from langchain_chroma import Chroma
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "langchain-chroma", "chromadb"])
    from langchain_chroma import Chroma

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

def create_vector_store(documents: list[Document], collection_name: str) -> Chroma:
    """Creates an in-memory Chroma vector store instance for a given collection name."""
    
    # Using the universally production-stable model signature to avoid 404 endpoint mismatches
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name
    )
    return vector_store