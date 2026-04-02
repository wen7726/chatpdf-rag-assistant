import os
import tempfile
from dotenv import load_dotenv
import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

load_dotenv()

st.set_page_config(page_title="ChatPDF Demo", page_icon="📄")
st.title("📄 ChatPDF Demo")
st.write("Upload a PDF and ask questions about it.")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if uploaded_file is not None:
    if st.button("Process PDF"):
        with st.spinner("Reading and indexing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_pdf_path = tmp_file.name

            # Read PDF and keep page numbers
            reader = PdfReader(tmp_pdf_path)
            documents = []

            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    documents.append({
                        "text": page_text,
                        "page": i + 1
                    })

            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100
            )

            texts = []
            metadatas = []

            for doc in documents:
                splits = text_splitter.split_text(doc["text"])
                for split in splits:
                    texts.append(split)
                    metadatas.append({"page": doc["page"]})

            # Create embeddings and vector store
            embedding_model = OpenAIEmbeddings()

            vectorstore = Chroma.from_texts(
                texts=texts,
                embedding=embedding_model,
                metadatas=metadatas
            )

            st.session_state.vectorstore = vectorstore
            st.success("PDF processed successfully!")

if st.session_state.vectorstore is not None:
    if st.button("Summarize entire PDF"):
        with st.spinner("Summarizing document..."):
            docs = st.session_state.vectorstore.similarity_search(
                "summary of the whole document",
                k=8
            )
            context = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatOpenAI(model="gpt-4o-mini")

            prompt = f"""
You are summarizing a lecture document.

Instructions:
- Provide a high-level summary of the entire document
- Identify the main topics and key ideas
- Use bullet points
- Do not focus on just one section
- Only use the provided context

Context:
{context}

Summary:
"""

            response = llm.invoke(prompt)

            st.subheader("📌 Document Summary")
            st.write(response.content)

    question = st.text_input("Ask a question about the PDF")

    if question:
        with st.spinner("Thinking..."):
            docs = st.session_state.vectorstore.similarity_search(question, k=8)
            context = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatOpenAI(model="gpt-4o-mini")

            prompt = f"""
You are a helpful assistant answering questions based only on the provided context.

Rules:
- Only use the information from the context below.
- If the answer is not in the context, say: "I could not find the answer in the provided PDF."
- Do not make up information.
- Try to combine information from multiple relevant chunks when appropriate.
- Answer clearly and concisely.

Context:
{context}

Question:
{question}

Answer:
"""

            response = llm.invoke(prompt)

            st.subheader("Answer")
            st.write(response.content)

            st.subheader("📚 Source Pages")
            pages = sorted(set(doc.metadata.get("page", "Unknown") for doc in docs))
            st.write(", ".join([f"Page {p}" for p in pages]))

            with st.expander("Top retrieved chunks"):
                for i, doc in enumerate(docs, 1):
                    page = doc.metadata.get("page", "Unknown")
                    st.markdown(f"**Chunk {i} — Page {page}**")
                    st.write(doc.page_content[:500])
