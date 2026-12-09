from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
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

docs = [doc1, doc2, doc3, doc4, doc5, doc6, doc7, doc8]

vector_store = Chroma(
    embedding_function=embedding,
    persist_directory="chroma_db",
    collection_name="sample"
)

# To add vector store
docs_vector = vector_store.add_documents(docs)
print(docs_vector)

# To get vector stores
get_vector_stores = vector_store.get(include=["embeddings", "documents", "metadatas"])
print(get_vector_stores)

# To do similarity search
similarity_search = vector_store.similarity_search(
    query="Which of these are a bowler?",
    k=2
)
print(similarity_search)

# To do similarity search with score
similarity_search_with_score = vector_store.similarity_search_with_score(
    query="Which of these are a bowler?",
    filter={"team":"Chennai Super Kings"}
)
print(similarity_search_with_score)

# To update
updated_doc7 = Document(
    page_content="Deepak Chahar is an Indian right-arm medium-fast bowler known for his swing bowling, especially during the powerplay overs. He is not playing for Indian cricket team righ now.",
    metadata={"team": "Chennai Super Kings"}
)
vector_store.update_document(document_id="4d7b05a1-2ae6-4fd3-bdda-5dd59b94b639", document=updated_doc7)

# To delete
vector_store.delete(ids=["4d7b05a1-2ae6-4fd3-bdda-5dd59b94b639", ""])

