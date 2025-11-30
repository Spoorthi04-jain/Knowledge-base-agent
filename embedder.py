from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

def create_vector_db(chunks):
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma.from_documents(chunks, embeddings)
    return vectordb
