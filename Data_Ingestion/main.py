from langchain_docling.loader import DoclingLoader

FILE_PATH = "vouch_review_paper.pdf"

loader = DoclingLoader(file_path=FILE_PATH)
documents = loader.load()

print(type(documents))



