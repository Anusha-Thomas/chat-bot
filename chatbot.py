from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from  langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os




loader = WebBaseLoader("https://www.zeninstitute.in/")
docs = loader.load()

print(docs[0].page_content)

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 50,
    separators=["\n\n", "\n", " ", ""],
)
chunks = splitter.split_documents(docs)

embedding = HuggingFaceBgeEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

texts = [docs.page_content for docs in chunks]
vector = embedding.embed_documents(texts)



vecorstore = FAISS.from_texts(texts, embedding)



retriever = vecorstore.as_retriever(search_kwargs={"k": 3})    


custom_prompt = PromptTemplate(
    template="""
You are a helpful assistant for Zen Institute.
Answer the question strictly using the information in the provided context.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"],
)
 
load_dotenv() 

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash',google_api_key= os.getenv("GOOGLE_API_KEY"))

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type_kwargs={"prompt": custom_prompt})


