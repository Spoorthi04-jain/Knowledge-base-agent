import streamlit as st
from utils.loader import load_and_split
from utils.embedder import create_vector_db
from langchain_openai import ChatOpenAI

st.title("📚 Knowledge Base AI Agent")

pdf = st.file_uploader("Upload a company PDF", type="pdf")

if pdf:
    st.info("Processing document...")

    # Load + split PDF
    chunks = load_and_split(pdf)

    # Create vector DB
    vectordb = create_vector_db(chunks)

    st.success("Document processed successfully!")

    query = st.text_input("Ask your question:")

    if query:
        # Retrieve relevant chunks
        docs = vectordb.similarity_search(query, k=3)
        context = " ".join([d.page_content for d in docs])

        # LLM Response
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        answer = llm.predict(
            f"Use only this context to answer:\n\n{context}\n\nQuestion: {query}"
        )

        st.write("### Answer:")
        st.write(answer)
