from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "dl-curriculum.pdf"
loader = PyPDFLoader(FILE_PATH)

docs = loader.load()
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)