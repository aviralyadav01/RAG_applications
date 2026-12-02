from langchain_docling.loader import DoclingLoader

loader = DoclingLoader('speech.txt')
documents = loader.load()

for doc in documents:
    print(doc.page_content)
    print(doc.metadata)
