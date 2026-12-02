from langchain_community.document_loaders import CSVLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE_PATH = BASE_DIR / "data" / "Social_Network_Ads.csv"

loader = CSVLoader(CSV_FILE_PATH)
docs = loader.load()

print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)
