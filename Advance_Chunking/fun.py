from torch._functorch._aot_autograd.logging_utils import model_name
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

loader = TextLoader("langchain_intro.txt")
docs = loader.load()
embedding = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)
chunker = SemanticChunker(embedding)
chunks = chunker.split_documents(docs)

for i,chunk in enumerate(chunks):
    print(f"\n chunk{i+1}: \n{chunk.page_content}") 