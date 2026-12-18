
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def load_codebase(repo_path : str) -> list:
    docs = []
    for path in Path(repo_path).rglob("*.py"):
        text = path.read_text(encoding="utf-8" , errors="ignore")
        docs.append(
            Document(page_content=text , metadata = str(path))
        )
    return docs

def chunk_docs(docs : list) -> list:
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunks_size = 300 , 
        chunk_overlap = 20 
    )
    return splitter.split_documents(docs)

def build_vector_store()
