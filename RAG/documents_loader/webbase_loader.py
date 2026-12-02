from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

import os

load_dotenv()

url = ("https://www.flipkart.com/jaxon-merrick-retro-sneaker-shoes-men-white-"
       "casuals-unisex/p/itme6378d7a35cf5?pid=SHOHQCG7HEXDDY5M&lid="
       "LSTSHOHQCG7HEXDDY5M7NSVKZ&marketplace=FLIPKART&store=osp%2Fcil&srno="
       "b_1_1&otracker=browse&fm=organic&iid=en_cVTMMoWyQqEdmr8789fkuTiGUH8sE"
       "7wkA4t_8RWMCAfMfpOKphcM7LO3Tizsq6IZ7tcoyROhh8IkWAHqP4FoxPn85Ce4w7LOaC"
       "PJQubFV6dMx9AmHwZTkEsIdliCoYrm&ppt=browse&ppn=browse&ssid=bhz80j0lbd3"
       "o4t1c1796225857898&ov_redirect=true")

question = ("What is price of jaxon merrick RETRO SNEAKER SHOES FOR "
            "MEN Casuals For Unisex in this ?")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY")
)

prompt = PromptTemplate(
    template="Answer the following question \n {question} from this text \n {text}",
    input_variables= ["question", "text"]
)

parser = StrOutputParser()

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser

response = chain.invoke({"question": question, "text": docs[0].page_content})
print(response)
# print(docs[0].page_content)
