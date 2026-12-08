from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)

text_splitter = SemanticChunker(
    embeddings, breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

sample = """
# Sample Text for Semantic Chunking

Cricket is one of the most popular sports in the world. 
It is played between two teams, with each team having eleven players. 
The main objective is to score more runs than the opposing team. 
Players use bats, balls, and protective equipment during the game. 
Professional cricket matches are played in different formats, including 
Test cricket, One Day Internationals, and T20. Cricket requires teamwork, 
strategy, concentration, and physical fitness.
Universe has many planets. And farthest one is Pluto

Python is a popular programming language used for software development, 
artificial intelligence, and data science. It has a simple syntax that 
makes it easy to learn. Developers use Python libraries such as Flask for 
web development, Pandas for data analysis, and LangChain for building AI 
applications. Python also supports machine learning, automation, 
and backend development.
"""

docs = text_splitter.create_documents([sample])

print(len(docs))
print(docs[0])
