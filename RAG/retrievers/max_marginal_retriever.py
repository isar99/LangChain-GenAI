from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

doc1 = Document(
    page_content="Virat Kohli is an Indian cricketer known for his batting. He plays as a top-order batter and is known for his consistency and aggressive batting style.",
    metadata={"team": "Royal Challengers Bengaluru"}
)

doc2 = Document(
    page_content="MS Dhoni is an Indian wicketkeeper-batter known for his leadership and finishing abilities. He has captained Chennai Super Kings in the IPL.",
    metadata={"team": "Chennai Super Kings"}
)

doc3 = Document(
    page_content="Rohit Sharma is an Indian opening batter known for his elegant batting and leadership. He has been associated with Mumbai Indians.",
    metadata={"team": "Mumbai Indians"}
)

doc4 = Document(
    page_content="Rishabh Pant is an Indian wicketkeeper-batter known for his aggressive batting and ability to change the course of a match.",
    metadata={"team": "Lucknow Super Giants"}
)

doc5 = Document(
        page_content="Ruturaj Gaikwad is an Indian top-order batter known for his elegant batting and consistency in the IPL.",
        metadata={"team": "Chennai Super Kings"}
)

doc6 = Document(
    page_content="Jasprit Bumrah is an Indian fast bowler known for his accurate yorkers, unusual bowling action, and ability to take wickets in death overs.",
    metadata={"team": "Mumbai Indians"}
)

doc7 = Document(
    page_content="Deepak Chahar is an Indian right-arm medium-fast bowler known for his swing bowling, especially during the powerplay overs.",
    metadata={"team": "Chennai Super Kings"}
)

doc8 = Document(
    page_content="Rashid Khan is an Afghan leg-spin bowler known for his quick deliveries, variations, and ability to take wickets in the middle overs.",
    metadata={"team": "Gujarat Titans"}
)

documents = [doc1, doc2, doc3, doc4, doc5, doc6, doc7, doc8]

vectorstore = FAISS.from_documents(
    documents=documents,
    embedding=embedding
)

retriever = vectorstore.as_retriever(
    searh_type="mmr",
    search_kwargs={"k":3, "lambda_mult":0.5}
)

query = "Who are the bowlers?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n --- Result {i+1} ---")
    print(f"\nContent:\n{doc.page_content}...\n\n")

