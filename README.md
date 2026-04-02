# 📄 ChatPDF RAG Assistant

An interactive ChatPDF-style web application that allows users to upload PDF documents and ask questions using a Retrieval-Augmented Generation (RAG) pipeline.

---

## 🚀 Features

- 📤 Upload PDF documents
- 💬 Ask natural language questions
- 🔍 Retrieve relevant document chunks using embeddings
- 🤖 Generate context-grounded answers with LLMs
- 📚 Display source pages for transparency
- 📌 Generate full document summaries

---

## 🧠 How It Works

1. Extract text from uploaded PDF
2. Split text into chunks
3. Generate embeddings using OpenAI
4. Store embeddings in Chroma vector database
5. Retrieve top-k relevant chunks
6. Generate answers using LLM

---

## 🛠 Tech Stack

- Python
- Streamlit
- OpenAI API
- LangChain
- ChromaDB
- PyPDF

---

## ▶️ How to Run

```bash
git clone https://github.com/wen7726/chatpdf-rag-assistant.git
cd chatpdf-rag-assistant
pip install -r requirements.txt
python -m streamlit run app.py

## 📸 Demo

![Demo 1](RAG1.png)
![Demo 2](RAG2.png)
![Demo 3](RAG3.png)
