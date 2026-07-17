import os
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def parse_docx_natively(file_path: str) -> str:
    """Parses DOCX files directly using native Python XML libraries."""
    # A .docx file is fundamentally a structured zip file containing document.xml
    with zipfile.ZipFile(file_path) as docx:
        tree = ET.fromstring(docx.read('word/document.xml'))
        
    paragraphs = []
    # Search for all paragraph elements in the OpenXML namespace
    for paragraph in tree.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
        texts = [node.text for node in paragraph.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t') if node.text]
        if texts:
            paragraphs.append("".join(texts))
            
    return "\n".join(paragraphs)

def process_uploaded_file(uploaded_file) -> list[Document]:
    """Saves an uploaded file temporarily, loads it, and returns split documents."""
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        if file_extension == ".pdf":
            loader = PyMuPDFLoader(temp_path)
            docs = loader.load()
        elif file_extension in [".docx", ".doc"]:
            # Completely skips external docx2txt loaders to avoid dependency issues
            text_content = parse_docx_natively(temp_path)
            docs = [Document(page_content=text_content, metadata={"source": uploaded_file.name})]
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Split documents into clean semantic chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        return text_splitter.split_documents(docs)
        
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)