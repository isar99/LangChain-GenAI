from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PDFS_DIR = BASE_DIR / "data" / "pdfs"

loader = DirectoryLoader(
    path=str(PDFS_DIR),
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

docs = loader.load()
print(len(docs))
print(docs[3].page_content)
print(docs[3].metadata)
