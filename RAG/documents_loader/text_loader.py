from langchain_community.document_loaders import TextLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "cricket.txt"
loader = TextLoader(str(FILE_PATH), encoding="utf-8")

docs = loader.load()

print(docs[0])