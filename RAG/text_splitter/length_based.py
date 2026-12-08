from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "dl-curriculum.pdf"

loader = PyPDFLoader(PDF_DIR)
docs = loader.load()

# text = """
# Cricket is a popular sport played between two teams.
# Each team has eleven players.
#
# A cricket match can have different formats:
# Test cricket, One Day International, and T20.
#
# The objective is to score more runs than the opponent.
# """

splitter = CharacterTextSplitter(
    chunk_size=25,
    chunk_overlap=0,
    separator=''
)

# result = splitter.split_text(text)

result = splitter.split_documents(docs)

print(result[0].page_content)
