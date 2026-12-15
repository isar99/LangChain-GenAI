from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

video_id = "irTuvFKMtnk"

def docs_format(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

# Creating chunks
ytt_api = YouTubeTranscriptApi()

transcript_list = ytt_api.fetch(video_id, languages=["en"])
transcript = "".join(chunk.text for chunk in transcript_list)

splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

chunks = splitter.create_documents([transcript])

# Creating vectors
embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

vector_stores = FAISS.from_documents(
    chunks,
    embedding
)

prompt = PromptTemplate(
    template="""
    Answer the question based only on the following context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """,
    input_variables=["context", "question"]
)

# Retriever
retriever = vector_stores.as_retriever(search_type="similarity",
                                       search_kwargs={"k":4})

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(docs_format),
    "question": RunnablePassthrough()
})

parser = StrOutputParser()

llm = GoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

main_chain = parallel_chain | prompt | llm | parser

result = main_chain.invoke("Summarize the video")

print(result)

